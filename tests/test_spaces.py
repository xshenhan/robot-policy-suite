"""Encoding and decoding of the joint and end-effector action spaces in `data.spaces`."""

import numpy as np
from scipy.spatial.transform import Rotation

from robot_policy_suite.data import spaces


def trajectory(n=12, seed=0):
    """Return an `n`-frame random-walk snapshot with independent state and action streams for both arms."""
    rng = np.random.default_rng(seed)
    frames = []
    for _ in range(2):  # First the state stream, then the action stream.
        container = {}
        for side in ("left", "right"):
            container[f"{side}_arm_joint"] = np.cumsum(rng.normal(0, .02, (n, 6)), 0)
            container[f"{side}_gripper_pos"] = rng.uniform(-3, 0, (n, 1))
            container[f"{side}_ee_pos"] = np.cumsum(rng.normal(0, .005, (n, 3)), 0)
            rot = Rotation.from_rotvec(np.cumsum(rng.normal(0, .05, (n, 3)), 0))
            container[f"{side}_ee_rotm"] = rot.as_matrix().reshape(n, 9)
        frames.append(container)
    return spaces.snapshot(dict(proprios=frames[0], actions=frames[1]))


def test_round_trip_every_space():
    """Every schema decodes its sampled actions back to the recorded targets."""
    array = trajectory()
    for schema in spaces.SCHEMAS:
        state, action, mask = spaces.sample(array, 3, 6, schema)
        kind, _ = spaces.parse(schema)
        columns = spaces.JOINT if kind == "joint" else spaces.EE
        expected = array[3:9, spaces.WIDTH:][:, columns]
        assert action.shape == (6, spaces.KINDS[kind]) and mask.all()
        np.testing.assert_allclose(spaces.decode(schema, state, action), expected, atol=1e-5)


def test_tail_is_masked_and_dims():
    """Steps past the end of the episode are masked, and each space reports its state and action widths."""
    array = trajectory(n=5)
    state, action, mask = spaces.sample(array, 3, 4, "ee_delta")
    assert mask[:2].all() and not mask[2:].any()
    assert spaces.dimensions("joint_rel") == (14, 14) and spaces.dimensions("ee_abs") == (20, 20)


def test_relative_and_delta_semantics():
    """Relative arm joints are offsets from the current state with an absolute gripper; delta arm joints
    are differences between consecutive targets."""
    array = trajectory()
    state, action, _ = spaces.sample(array, 0, 3, "joint_rel")
    targets = array[0:3, spaces.WIDTH:][:, spaces.JOINT]
    np.testing.assert_allclose(action[:, :6], targets[:, :6] - state[:6], atol=1e-6)
    np.testing.assert_allclose(action[:, 6], targets[:, 6], atol=1e-6)  # The gripper stays absolute.
    _, action, _ = spaces.sample(array, 0, 3, "joint_delta")
    np.testing.assert_allclose(action[1:, :6], np.diff(targets[:, :6], axis=0), atol=1e-6)
