"""q01/q99 (default) and mean_std normalization of states and actions, in training and serving."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml


def _normalizer(tmp_path, **stats):
    """Return a `Normalizer` for a joint_rel statistics file holding `stats`."""
    from robot_policy_suite.data.normalize import Normalizer
    path = tmp_path / "normalize.json"
    path.write_text(json.dumps(dict(action_schema="joint_rel", **stats)))
    return Normalizer(path)


def test_mean_std_state_is_held_inside_the_training_range(tmp_path):
    resting = dict(q01=[0.7547, 0.0], q99=[0.7555, 1.0], mean=[0.7548, 0.5], std=[0.0, 0.3])
    norm = _normalizer(tmp_path, normalization="mean_std", std_floor=1e-4, state=resting,
                       action=dict(mean=[0.0, 0.0], std=[0.0, 1.0]))
    # A resting joint about 5 mrad off its training pose stays within the range training saw, instead of
    # landing at -48 standard deviations of the floored std.
    state = norm.transform(np.array([0.75, 0.5], np.float32), "state")
    assert abs(state[0]) <= (0.7548 - 0.7547) / 1e-4 + 1e-3 and state[1] == 0
    assert norm.transform(np.array([0.5, 2.0], np.float32), "state")[1] == pytest.approx(0.5 / 0.3)
    # Actions are not clipped, so predicted targets outside the range stay invertible.
    action = norm.transform(np.array([3.0, 3.0], np.float32), "action")
    np.testing.assert_allclose(norm.transform(action, "action", inverse=True), [3.0, 3.0], rtol=1e-5)


def test_openpi_state_is_held_inside_the_checkpoint_range():
    """The openpi runtime clips the model's copy of the state to the checkpoint's range and leaves states
    of another width unchanged."""
    from robot_policy_suite.methods.pi.runtime import clip_state
    low, high = np.array([0.7547, 0.0], np.float32), np.array([0.7555, 1.0], np.float32)
    sample = {"state": np.array([0.75, 0.5], np.float32), "prompt": "p"}
    clipped = clip_state(sample, low, high)
    np.testing.assert_allclose(clipped["state"], [0.7547, 0.5])
    assert sample["state"][0] == np.float32(0.75)  # The measured state stays untouched for decoding.
    native = {"state": np.zeros(60, np.float32)}
    assert clip_state(native, low, high) is native


def test_q01_q99_default_clips_states_and_actions_and_zeroes_constant_dimensions(tmp_path):
    bounds = dict(q01=[0.0, 0.5], q99=[1.0, 0.5], mean=[0.5, 0.5], std=[0.3, 0.0])
    norm = _normalizer(tmp_path, normalization="q01_q99", clip_action=True, state=bounds, action=bounds)
    for field in ("state", "action"):
        np.testing.assert_allclose(norm.transform(np.array([2.0, 0.7], np.float32), field), [1.0, 0.0])
        np.testing.assert_allclose(norm.transform(np.array([0.25, 0.5], np.float32), field), [-0.5, 0.0])
    # Predictions beyond the training range come back at its edge; constant dimensions at their value.
    np.testing.assert_allclose(norm.transform(np.array([1.5, 0.9], np.float32), "action", inverse=True), [1.0, 0.5])


def test_statistics_without_clip_action_keep_unclipped_action_targets(tmp_path):
    bounds = dict(q01=[0.0], q99=[1.0], mean=[0.5], std=[0.3])
    norm = _normalizer(tmp_path, state=bounds, action=bounds)
    assert norm.transform(np.array([2.0], np.float32), "action")[0] == pytest.approx(3.0)
    assert norm.transform(np.array([2.0], np.float32), "state")[0] == pytest.approx(1.0)
    assert norm.transform(np.array([3.0], np.float32), "action", inverse=True)[0] == pytest.approx(2.0)


def test_space_statistics_follow_the_requested_mode():
    """Statistics default to q01/q99 with clipped actions, honor mean_std, and reject unknown modes."""
    from robot_policy_suite.data.normalize import requested_mode, space_statistics

    class Data:
        schema = "joint_rel"

        def __init__(self, mode):
            self.manifest = {"selection": {"normalization": mode} if mode else {}}

        def __len__(self):
            return 4

        def raw(self, index, images=False):
            return dict(state=np.full(14, index, np.float32), action=np.full((2, 14), index, np.float32),
                        action_mask=np.ones((2, 14), np.float32))

    default = space_statistics(Data(None), 2)
    assert default["normalization"] == "q01_q99" and default["clip_action"] is True
    legacy = space_statistics(Data("mean_std"), 2)
    assert legacy["normalization"] == "mean_std" and "clip_action" not in legacy
    with pytest.raises(ValueError, match="data.normalization"):
        requested_mode({"selection": {"normalization": "minmax"}})


def test_openvla_keeps_q01_q99_when_the_task_asks_for_mean_std(tmp_path, monkeypatch):
    from robot_policy_suite.config import experiment
    monkeypatch.setenv("OPENVLA_PRETRAINED", str(tmp_path))
    task = tmp_path / "task.yaml"
    task.write_text(yaml.safe_dump(dict(task="pick", prompt="pick up the object", data=dict(
        action_schema="joint_rel", normalization="mean_std", cameras=["ego"], image_size=[224, 224], fps=30,
        roots=[str(tmp_path)]))))
    cfg = experiment(task, Path(__file__).resolve().parents[1] / "configs/policies/openvla.yaml")
    assert cfg["data"]["normalization"] == "q01_q99" and cfg["data"]["action_schema"] == "joint_rel"


def test_long_matrix_configs_pin_openvla_to_q01_q99():
    """Every OpenVLA config in the experiment matrix uses q01/q99 normalization."""
    root = Path(__file__).resolve().parents[1] / "configs/experiments/pick_anything_20261118"
    for path in root.glob("openvla__*.yaml"):
        assert yaml.safe_load(path.read_text())["data"]["normalization"] == "q01_q99", path.name
