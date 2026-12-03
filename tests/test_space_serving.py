"""Client plans built from predicted actions in the end-effector action spaces."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("cv2")
pytest.importorskip("msgpack")

from robot_policy_suite.data import spaces  # noqa: E402
from robot_policy_suite.serve.layouts import space_plan  # noqa: E402


def ee_vector(rng, n):
    """Return `n` random two-arm rows of position, 6D rotation and gripper (20 columns)."""
    rows = []
    for _ in range(n):
        parts = []
        for _ in range(2):
            rot = Rotation.from_rotvec(rng.normal(0, .4, 3)).as_matrix()
            parts += [rng.normal(0, .1, 3), rot[:, 0], rot[:, 1], rng.uniform(-3, 0, 1)]
        rows.append(np.concatenate(parts))
    return np.asarray(rows, np.float32)


@pytest.mark.parametrize("schema", ["ee_abs", "ee_rel", "ee_delta"])
def test_end_effector_space_plans_reach_the_targets(schema):
    rng = np.random.default_rng(0)
    state, targets = ee_vector(rng, 1)[0], ee_vector(rng, 5)
    plan = space_plan(schema, state, spaces.encode(schema, state, targets))
    for side, start in (("left", 0), ("right", 10)):
        np.testing.assert_allclose(plan[f"{side}_ee_pos"], targets[:, start:start + 3], atol=1e-5)
        expected = Rotation.from_matrix(spaces._rotm(targets[:, start + 3:start + 9]))
        got = Rotation.from_rotvec(plan[f"{side}_ee_aa"])
        assert np.degrees((expected.inv() * got).magnitude()).max() < 1e-3
        np.testing.assert_allclose(plan[f"{side}_gripper_pos"], targets[:, start + 9:start + 10], atol=1e-6)


def test_joint_spaces_are_rejected_for_the_eef_client():
    with pytest.raises(ValueError):
        space_plan("joint_rel", np.zeros(14, np.float32), np.zeros((3, 14), np.float32))


def test_client_tool_rotation_round_trip(monkeypatch):
    """A fixed tool rotation maps client poses into the training frame and plans back to the client frame."""
    import json as _json

    from robot_policy_suite.serve.runtime import parse_tool_rotation, to_client_frame, to_training_frame
    tool = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], np.float64)
    rotation = parse_tool_rotation(_json.dumps(tool.tolist()))
    train = Rotation.from_rotvec([0.1, -0.4, 0.3]).as_matrix()
    proprio = {"left_ee_aa": Rotation.from_matrix(train @ tool).as_rotvec().astype(np.float32)}
    recovered = Rotation.from_rotvec(to_training_frame(proprio, rotation)["left_ee_aa"]).as_matrix()
    np.testing.assert_allclose(recovered, train, atol=1e-5)
    target = Rotation.from_rotvec([[0.2, 0.1, -0.5]]).as_matrix()
    plan = to_client_frame({"left_ee_aa": Rotation.from_matrix(target).as_rotvec()}, rotation)
    np.testing.assert_allclose(Rotation.from_rotvec(plan["left_ee_aa"]).as_matrix(), target @ tool, atol=1e-5)
