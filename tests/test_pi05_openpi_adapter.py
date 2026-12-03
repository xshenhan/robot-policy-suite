"""Conversion between openpi pi0.5 inputs and outputs and the RPS anchor action schema."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robot_policy_suite.data.actions import absolute_plan, sequence
from robot_policy_suite.data.openpi import relative_actions
from robot_policy_suite.methods.pi.runtime import canonical_action, observation


def trajectory(n):
    """Return `n` frames of a smooth two-arm end-effector trajectory as absolute action rows."""
    container = {}
    for side, sign in (("left", 1), ("right", -1)):
        t = np.arange(n)[:, None]
        container[f"{side}_ee_pos"] = np.concatenate([.4 + t * .001, sign * .2 + t * .002, .6 - t * .001], 1)
        container[f"{side}_ee_rotm"] = Rotation.from_euler("xyz", np.concatenate(
            [.1 + t * .01, sign * .3 + 0 * t, .2 - t * .02], 1)).as_matrix().reshape(n, 9)
        container[f"{side}_gripper_pos"] = .3 + t * .01
    return sequence(container)


def test_openpi_training_target_is_the_rps_anchor_schema():
    absolute = trajectory(60)
    state, targets = absolute[5], absolute[5:55]
    # Training supervises relative_actions(target, state); its unnormalized prediction maps back exactly.
    # The 12 zero columns pad the 20-column action to openpi's 32-dimensional action space.
    predicted = np.concatenate([relative_actions(targets, state), np.zeros((50, 12), np.float32)], 1)
    actions = canonical_action(predicted, 30)
    assert actions.shape == (30, 20)
    plan = absolute_plan(actions, state)
    for side, start in (("left", 0), ("right", 10)):
        np.testing.assert_allclose(plan[f"{side}_ee_pos"], targets[:30, start:start + 3], atol=1e-6)
        # The 6D rotation stores the first two columns of the rotation matrix; the cross product is the third.
        expected = Rotation.from_matrix(np.stack([targets[:30, start + 3:start + 6], targets[:30, start + 6:start + 9],
                                                  np.cross(targets[:30, start + 3:start + 6], targets[:30, start + 6:start + 9])], -1))
        np.testing.assert_allclose(Rotation.from_rotvec(plan[f"{side}_ee_aa"]).as_matrix(), expected.as_matrix(), atol=1e-5)
        np.testing.assert_allclose(plan[f"{side}_gripper_pos"], targets[:30, start + 9:start + 10], atol=1e-6)


def test_openpi_observation_keys_and_invalid_outputs():
    """Observations use openpi's key names and float32 state; outputs too short or too narrow are rejected."""
    images = {c: np.zeros((1, 224, 308, 3), np.uint8) for c in ("ego", "wrist_left", "wrist_right")}
    obs = observation(dict(state=np.zeros(20), images=images, prompt="pick"), ("ego", "wrist_left", "wrist_right"))
    assert obs["observation.images.ego"].shape == (224, 308, 3) and obs["prompt"] == "pick"
    assert obs["observation.state"].dtype == np.float32
    with pytest.raises(ValueError, match="horizon"):
        canonical_action(np.zeros((10, 32)), 30)
    with pytest.raises(ValueError, match="shape"):
        canonical_action(np.zeros((50, 16)), 30)
