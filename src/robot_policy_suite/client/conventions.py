"""Named physical conventions that the ZMQ policy service declares in `describe()`.

A convention fixes the names, widths, frames and units of the state a controller measures and
of the targets a checkpoint returns. The server picks it from the checkpoint's action space, and
a controller adapter checks it before sending observations. This module has no NumPy, model or
robot dependencies.

- `dual_arm_eef_rotvec_v1` (end-effector action spaces, `ee6d20_anchor`, `xr1_arms_delta14`):
  per arm `{side}_ee_pos` [3] (m) and `{side}_ee_aa` [3] (rotation vector, rad) in that arm's base
  frame, and `{side}_gripper_pos` [1] in the training data's gripper units.
- `dual_arm_joint_v1` (joint action spaces): per arm `{side}_arm_joint` [6] (rad) and
  `{side}_gripper_pos` [1].

Targets are absolute. `xr1_arms_delta14` additionally needs the measured `{side}_arm_joint` and
`waist_pos` (lift) for XR1's state.
"""

EEF = "dual_arm_eef_rotvec_v1"
JOINT = "dual_arm_joint_v1"
SIDES = ("left", "right")
ACTIVE_PARTS = ("left_arm", "right_arm")

# Component name -> width, per convention.
EEF_COMPONENTS = {f"{side}_{part}": width for side in SIDES
                  for part, width in (("ee_pos", 3), ("ee_aa", 3), ("gripper_pos", 1))}
JOINT_COMPONENTS = {f"{side}_{part}": width for side in SIDES
                    for part, width in (("arm_joint", 6), ("gripper_pos", 1))}

# Declared representation, frames and units per convention, reported in `describe()["action"]`.
UNITS = {
    EEF: dict(representation="absolute", frame="per_arm_base", tool_frame="policy_tool", position_unit="m",
              rotation_unit="rad", gripper_unit="as_recorded"),
    JOINT: dict(representation="absolute", joint_unit="rad", gripper_unit="as_recorded"),
}
