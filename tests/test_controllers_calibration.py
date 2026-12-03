"""Frame calibration in the Cartesian controller example."""

import numpy as np
from scipy.spatial.transform import Rotation

from examples.controllers.cartesian.rps_policy import SIDES, CartesianPolicy, pose


def test_cartesian_calibration_projects_tool_frames_and_round_trips():
    """Measured poses map into the policy frame, and a command of the same pose maps back unchanged."""
    transform = pose([.1, -.2, .3], Rotation.from_euler("x", 45, degrees=True).as_quat())
    world = pose([-.2, .4, .1], Rotation.from_euler("y", 20, degrees=True).as_quat())
    calibration = {side: dict(world_to_arm_base=world, policy_tool_to_controller_tool=transform,
                              gripper_scale=2, gripper_offset=.1) for side in SIDES}
    policy = CartesianPolicy("tcp://unused:1", "pick", "pick up the object", calibration, {})
    position = [.5, .1, -.2]
    quaternion = Rotation.from_euler("z", 60, degrees=True).as_quat()
    obs = {f"{side}_{key}": value for side in SIDES for key, value in
           dict(arm_pos=position, arm_quat=quaternion, gripper_pos=.4).items()}
    measured = policy.measured(obs)
    action = policy.command(measured)
    expected = world @ pose(position, quaternion) @ transform
    for side in SIDES:
        actual = pose(measured[f"{side}_ee_pos"], Rotation.from_rotvec(measured[f"{side}_ee_aa"]).as_quat())
        np.testing.assert_allclose(actual, expected, atol=1e-7)
        target = action[f"{side}_arm"]
        np.testing.assert_allclose(pose(target["arm_pos"], target["arm_quat"]), pose(position, quaternion), atol=1e-7)
        np.testing.assert_allclose(target["gripper_pos"], .4)
