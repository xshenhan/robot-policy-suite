"""Open-loop evaluation: target reconstruction, error metrics, sampled windows and progress output."""

import numpy as np
import pytest
from test_pi05_openpi_adapter import trajectory

from robot_policy_suite.data.actions import chunk, vector
from robot_policy_suite.data.manifest import create
from robot_policy_suite.evaluation.open_loop import absolute, errors, hold, manifest_samples

SCHEMA = "ee6d20_anchor"


def test_anchor_targets_errors_and_hold_baseline():
    """Anchor targets map back to absolute poses, a perfect prediction scores zero error, and holding
    the current pose drifts away from the recorded motion."""
    trajectory_ = trajectory(40)
    state = trajectory_[30]
    recorded = trajectory_[30:40].copy()
    for start in (0, 10):
        recorded[:, start:start + 3] -= state[start:start + 3]  # ee6d20_anchor stores positions relative to the state.
    valid = np.ones(10, bool)
    target = absolute(SCHEMA, state, recorded)
    np.testing.assert_allclose(target, trajectory_[30:40], atol=1e-6)
    exact = errors(SCHEMA, target, target, valid)
    assert all(np.allclose(v, 0, atol=1e-3) for v in exact.values()) and len(exact["left/position_mm"]) == 10
    baseline = errors(SCHEMA, hold(SCHEMA, state, None, 10), target, valid)
    assert baseline["left/position_mm"][0] < 1e-3 and baseline["left/position_mm"][-1] > 1


def test_manifest_samples_use_training_windows(episode, tmp_path):  # noqa: F811
    ep, _, cfg = episode
    manifest = tmp_path / "manifest.json"
    create(cfg, manifest, 4)
    cfg = {**cfg, "data": {**cfg["data"], "image_size": [16, 16]},
           "policy": dict(horizon=4, execution_horizon=3, n_obs_steps=1)}
    anchors = list(manifest_samples(manifest, cfg, (16, 16), 1, 4))
    assert [a.frame for a in anchors] == [0, 4, 8]  # 12 frames and horizon 4 leave windows 0..8; stride 4.
    for anchor in anchors:
        np.testing.assert_allclose(anchor.state, vector(ep["proprios"], anchor.frame))
        np.testing.assert_allclose(anchor.actions, chunk(ep, anchor.frame, 4), atol=1e-7)
        assert anchor.images["ego"].shape == (16, 16, 3) and anchor.prompt == cfg["prompt"] and anchor.valid.all()


def test_export_and_manifest_use_complete_windows(episode, tmp_path):
    """The manifest and the LeRobot export yield the same complete windows, even with tail padding on."""
    pytest.importorskip("pyarrow")
    from robot_policy_suite.data.export.lerobot import export
    from robot_policy_suite.evaluation.open_loop import export_samples

    _, _, cfg = episode
    cfg["policy"] = {"horizon": 4}
    cfg["data"].update(image_size=[16, 16], tail_policy="masked_repeat")
    manifest = tmp_path / "manifest.json"
    create(cfg, manifest, 4)
    dataset = tmp_path / "export"
    export(cfg, manifest, dataset)
    prepared = list(manifest_samples(manifest, cfg, (16, 16), 0, 1))
    exported = list(export_samples(dataset, cfg, (16, 16), 0, 1))
    assert [a.frame for a in prepared] == [a.frame for a in exported] == list(range(9))
    assert all(a.valid.all() for a in exported)


def test_progress_matches_summary_at_completion(tmp_path, monkeypatch):
    """When evaluation finishes, progress.json holds the same content as summary.json."""
    import json
    from types import SimpleNamespace

    from test_serving_transports import runtime

    from robot_policy_suite.evaluation import open_loop
    from robot_policy_suite.serve import runtime as runtime_module

    rt = runtime("joint_abs")
    rt.checkpoint = tmp_path / "checkpoint"
    progress = tmp_path / "progress.json"

    def load(*args):
        return rt

    def samples(*args):
        yield SimpleNamespace(episode="ep", frame=0)

    monkeypatch.setattr(runtime_module, "Runtime", load)
    monkeypatch.setattr(open_loop, "manifest_samples", samples)
    monkeypatch.setattr(open_loop, "score", lambda rt, anchor: dict(policy={}, hold={}, latency_s=.01))
    open_loop.main(["--checkpoint", str(rt.checkpoint), "--experiment-dir", str(tmp_path),
                    "--manifest", str(tmp_path / "manifest.json"), "--output", str(tmp_path)])
    assert json.loads(progress.read_text()) == json.loads((tmp_path / "summary.json").read_text())
    summary = json.loads(progress.read_text())
    assert summary["anchors"] == 1
