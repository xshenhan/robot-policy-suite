"""Checkpoint and configuration checks in the WALL, LeRobot VLA and XR1 runtimes."""

import json
import sys
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("marker", [None, "COMPLETED.json", "RPS_CHECKPOINT_COMPLETE.json"])
def test_wall_checks_completion_before_loading_model(tmp_path, marker):
    """A marked checkpoint without weights and an unmarked checkpoint with all files are both rejected
    before any model is built."""
    from robot_policy_suite.methods.wall.runtime import Wall

    if marker:
        (tmp_path / marker).write_text(json.dumps(dict(step=6, completed_steps=6)))
        with pytest.raises(FileNotFoundError, match="lacks.*model.safetensors"):
            Wall({}, tmp_path, {}, "cpu")
    else:
        from robot_policy_suite.methods.wall.runtime import CHECKPOINT_FILES

        for name in CHECKPOINT_FILES:
            (tmp_path / name).touch()
        with pytest.raises(ValueError, match="select a completed checkpoint"):
            Wall({}, tmp_path, {}, "cpu")


def test_lerobot_vla_checks_each_width_after_overrides(monkeypatch):
    """`policy.config` overrides of the padded state and action widths must still fit the task's widths."""
    from robot_policy_suite.methods._lerobot_vla import model

    # Stub LeRobot's config loading; the task has 14 action and 20 state dimensions.
    config = SimpleNamespace(type="pi0", max_state_dim=32, max_action_dim=10,
                             input_features=None, output_features=None, chunk_size=None,
                             n_action_steps=None, device=None)
    monkeypatch.setitem(sys.modules, "lerobot.configs.policies", SimpleNamespace(
        PreTrainedConfig=SimpleNamespace(from_pretrained=lambda *args, **kwargs: config)))
    monkeypatch.setitem(sys.modules, model.POLICIES["pi0"][0], SimpleNamespace())
    monkeypatch.setattr(model, "features", lambda *args: ({}, {}))
    monkeypatch.setattr(model, "widths", lambda schema: (14, 20))
    cfg = dict(policy=dict(name="pi0", pretrained="base", horizon=30, config=dict(max_action_dim=14)),
               data=dict(action_schema="test", cameras=[], image_size=[32, 32]))
    assert model.policy_config(cfg).max_action_dim == 14
    cfg["policy"]["config"]["max_state_dim"] = 19
    with pytest.raises(ValueError, match=r"Task width 20.*policy.config.max_state_dim"):
        model.policy_config(cfg)
    cfg["policy"]["config"].update(max_state_dim=20, max_action_dim=13)
    with pytest.raises(ValueError, match=r"Task width 14.*policy.config.max_action_dim"):
        model.policy_config(cfg)


def test_xr1_loads_copied_checkpoint_statistics(tmp_path):
    """Statistics fall back to the copy in the run folder when the training-time file is gone; with
    neither present, the error names both paths."""
    from robot_policy_suite.methods.xr1.runtime import checkpoint_statistics, xr1_native

    run = tmp_path / "run"
    run.mkdir()
    original = tmp_path / "training" / "normalize.json"
    local = run / original.name
    data = dict(normalize_path=str(original))
    with pytest.raises(FileNotFoundError) as error:
        checkpoint_statistics(run, {}, data)
    assert str(original) in str(error.value) and str(local) in str(error.value)

    local.write_text(json.dumps(dict.fromkeys(xr1_native.STATISTICS, [1])))
    assert checkpoint_statistics(run, {}, data) == ([1],) * 4
    assert checkpoint_statistics(run, dict(normalize_path=local.name), {}) == ([1],) * 4

    original.parent.mkdir()
    original.write_text(json.dumps(dict.fromkeys(xr1_native.STATISTICS, [2])))
    assert checkpoint_statistics(run, data, {}) == ([2],) * 4


def test_xr1_snapshot_uses_action_schema_for_joint_width(tmp_path, monkeypatch):
    """Arms with a seventh joint are accepted by end-effector schemas and rejected by joint schemas."""
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    from test_xr1_native import episode

    from robot_policy_suite.methods.xr1 import runtime

    path = episode(tmp_path, "sample", 2, 0)
    traj = json.loads(path.read_text())
    # Append a seventh joint to every arm.
    for group in ("proprios", "actions"):
        for side in ("left", "right"):
            key = f"{side}_arm_joint"
            traj[group][key] = [row + [0.0] for row in traj[group][key]]

    class JsonDataset:
        @staticmethod
        def _read_json(file):
            assert file == path
            return traj

    # Stub XR1's `mibot` modules and load datamodule.py directly, without the upstream trainer or model.
    monkeypatch.setitem(sys.modules, "mibot.data.datasets.json_dataset", SimpleNamespace(JsonDataset=JsonDataset))
    monkeypatch.setitem(sys.modules, "mibot.data.datamodule.base_datamodule", SimpleNamespace(BaseDataModule=object))
    monkeypatch.setitem(sys.modules, "mibot.utils.io", SimpleNamespace(ACTION_EPS=1e-6, get_value=None,
                                                                       normalize_quantile=None))
    spec = spec_from_file_location("xr1_datamodule_test", Path(runtime.__file__).with_name("datamodule.py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)

    snapshot = module.SpaceJsonDataset._snapshot
    assert snapshot(path, "ee_rel").shape == (2, 68)
    with pytest.raises(ValueError, match="must contain six arm joints"):
        snapshot(path, "joint_abs")
