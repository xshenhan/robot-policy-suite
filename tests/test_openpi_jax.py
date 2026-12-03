"""openpi JAX training: XR1 array views, statistics rows, input transforms, launch plans and validation."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from prepared_records import manifest_record
from test_xr1_contract import trajectory

from robot_policy_suite.config import experiment
from robot_policy_suite.data import xr1
from robot_policy_suite.data.actions import sequence
from robot_policy_suite.data.openpi import Inputs, chunk_statistics, ee20, relative_actions
from robot_policy_suite.methods.pi.openpi_jax.launch import render
from robot_policy_suite.methods.pi.runtime import canonical_action

CAMERAS = ("ego", "wrist_left", "wrist_right")


def test_canonical_view_of_xr1_arrays_matches_the_shared_schema():
    ep = trajectory(40)
    array = xr1.snapshot(ep)
    np.testing.assert_allclose(ee20(array[:, 60:86]), sequence(ep["proprios"]), atol=1e-7)
    np.testing.assert_allclose(ee20(array[:, 86:112]), sequence(ep["actions"]), atol=1e-7)
    rows = list(chunk_statistics(array, "ee6d20_anchor", 50))
    state, targets = sequence(ep["proprios"]), sequence(ep["actions"])
    np.testing.assert_allclose(rows[0][0], state, atol=1e-7)
    # Offset 45 of anchor 10 clamps to the last frame of the 40-frame episode.
    np.testing.assert_allclose(rows[45][1][10], relative_actions(targets[39], state[10]), atol=1e-6)


def test_xr1_statistics_rows_match_xr1_chunks_and_live_state():
    """Statistics rows match XR1's complete chunks and, near the episode end, XR1's sampled tail windows."""
    array = xr1.snapshot(trajectory(40))
    rows = list(chunk_statistics(array, "xr1_arms_delta14", 30))
    chunks = xr1.complete_chunks(array, 30)
    for offset in (0, 7, 29):
        np.testing.assert_allclose(rows[offset][1][:len(chunks)], chunks[:, offset], atol=1e-6)
    _, tail, _ = xr1.sample(array, 35, 30)
    np.testing.assert_allclose(rows[20][1][35], tail[20], atol=1e-6)
    assert rows[0][0].shape == (40, 17)


def test_xr1_inputs_keep_local_deltas_and_drop_zero_state_padding():
    images = {f"observation.images.{c}": np.zeros((224, 224, 3), np.uint8) for c in CAMERAS}
    # Only the first 17 of the 60 state columns carry values; the rest is zero padding.
    state = np.zeros(60, np.float32)
    state[:17] = np.arange(17)
    action = np.random.default_rng(0).normal(size=(30, 14)).astype(np.float32)
    out = Inputs(CAMERAS, "xr1_arms_delta14")({**images, "observation.state": state, "action": action, "prompt": "pack"})
    np.testing.assert_array_equal(out["state"], np.arange(17))
    np.testing.assert_array_equal(out["actions"], action)
    assert set(out["image"]) == {"base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"}
    assert canonical_action(np.zeros((30, 32)), 30, 14).shape == (30, 14)


def site(tmp_path, nodes=1):
    """Return a site config whose openpi checkout fails if its train script is ever executed."""
    repo = tmp_path / "openpi"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts/train.py").write_text("raise RuntimeError('must not execute')")
    return dict(backends={k: dict(repo=str(repo), python="python", env=dict(JAX_PLATFORMS="cpu")) for k in ("pi0", "pi05")},
                training=dict(nodes=nodes, gpus_per_node=8))


@pytest.mark.parametrize("name,schema", [("pi0", "ee6d20_anchor"), ("pi05", "xr1_arms_delta14")])
def test_jax_plan_is_one_process_on_one_node(tmp_path, monkeypatch, name, schema):
    """JAX training is planned as one process on one node, and the per-device batch over the FSDP devices
    must equal the global batch."""
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *args: None)
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    base = tmp_path / "base"
    (base / "params").mkdir(parents=True)
    (base / "params/_METADATA").write_text("{}")
    cfg = dict(task="test", prompt="Test.", data=dict(action_schema=schema),
               policy=dict(name=name, engine="openpi_jax", pretrained=str(base), horizon=30),
               train=dict(batch_size=32, gradient_accumulation=1, global_batch_size=256, fsdp_devices=8),
               upstream={name: dict(manifest=str(prepared / "manifest.json"))})
    manifest = manifest_record(cfg, action_schema=xr1.SCHEMA)
    manifest["selection"].update(action_schema=xr1.SCHEMA, compile_arrays=True)
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    plan = render(cfg, site(tmp_path), "train", tmp_path / "output")
    assert "torch.distributed.run" not in plan["argv"] and "robot_policy_suite.methods.pi.openpi_jax.upstream_entry" in plan["argv"]
    assert "JAX_PLATFORMS" not in plan["env"] and "JAX_PLATFORMS=cpu" in plan["before"][0]
    with pytest.raises(ValueError, match="one node"):
        render(cfg, site(tmp_path / "multi", nodes=2), "train", tmp_path / "output")
    cfg["train"]["batch_size"] = 16  # 16 x 8 devices no longer makes the global batch of 256.
    with pytest.raises(ValueError, match="global batch"):
        render(cfg, site(tmp_path / "batch"), "train", tmp_path / "output")


def test_pi_engines_and_example_configs_validate(monkeypatch, tmp_path):
    """Both JAX policy configs load with a horizon of 50, and pi0 rejects the PyTorch engine."""
    fixtures = Path(__file__).resolve().parent / "fixtures"
    for name in ("pi0", "pi05"):
        monkeypatch.setenv(f"{name.upper()}_JAX_BASE", str(tmp_path))
        cfg = experiment(fixtures / "task.yaml", f"configs/policies/{name}_openpi_jax.yaml")
        assert cfg["policy"]["engine"] == "openpi_jax" and cfg["policy"]["horizon"] == 50
    cfg = yaml.safe_load(Path("configs/policies/pi0_openpi_jax.yaml").read_text())
    cfg["policy"]["engine"] = "openpi_pytorch"  # The PyTorch engine supports pi0.5 only.
    cfg.update(task="t", prompt="p", data=dict(action_schema="ee6d20_anchor", cameras=list(CAMERAS)))
    from robot_policy_suite.methods.pi import validate
    with pytest.raises(ValueError, match="rps, openpi_jax"):
        validate(cfg)


@pytest.mark.parametrize("schema, horizon", [("ee6d20_anchor", 50), ("xr1_arms_delta14", 30)])
def test_jax_validator_accepts_reference_for_aligned_arrays(schema, horizon, monkeypatch, tmp_path):
    from robot_policy_suite.methods.pi import validate

    fixtures = Path(__file__).resolve().parent / "fixtures"
    monkeypatch.setenv("PI05_JAX_BASE", str(tmp_path))
    cfg = experiment(fixtures / "task.yaml", "configs/policies/pi05_openpi_jax.yaml")
    cfg["data"].update(reference={}, action_schema=schema)
    cfg["policy"].update(horizon=horizon, execution_horizon=horizon)
    validate(cfg)
