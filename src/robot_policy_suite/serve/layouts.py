"""Conversion between named physical state and targets and a checkpoint's model vectors.

Transports hand `Runtime.infer` the measured state as named components
(`robot_policy_suite.client.conventions`) and receive absolute targets with the same names. The
`Layout` of a checkpoint's action space (`data.action_schema`) does the conversion:

| Action space | Convention | Measured state used | Targets |
|---|---|---|---|
| `ee_abs`, `ee_delta`, `ee_rel`, `ee6d20_anchor` | `dual_arm_eef_rotvec_v1` | end-effector poses, grippers | end-effector poses, grippers |
| `xr1_arms_delta14` | `dual_arm_eef_rotvec_v1` | poses, grippers, arm joints, lift (`waist_pos`) | end-effector poses, grippers |
| `joint_abs`, `joint_delta`, `joint_rel` | `dual_arm_joint_v1` | arm joints, grippers | arm joints, grippers |
"""
from __future__ import annotations

import numpy as np

from robot_policy_suite.client.conventions import EEF, EEF_COMPONENTS, JOINT, JOINT_COMPONENTS, SIDES
from robot_policy_suite.data import actions as anchor_space
from robot_policy_suite.data import spaces, xr1

# First column of each arm in the 20D end-effector vector (xyz, rotation 6D, gripper per arm) and
# in the 14D joint vector (6 joints, gripper per arm); see robot_policy_suite.data.spaces.
EE_ARM_START = {"left": 0, "right": 10}
JOINT_ARM_START = {"left": 0, "right": 7}
POSITION = slice(0, 3)  # xyz within one arm of the end-effector vector


def space_plan(schema, state, actions):
    """Convert end-effector action rows to named absolute targets (positions, rotation vectors, grippers)."""
    if spaces.parse(schema)[0] != "ee":
        raise ValueError(f"{schema} is a joint space; it has no end-effector targets")
    anchored = spaces.decode(schema, state, np.asarray(actions, np.float32))
    # `absolute_plan` takes the `ee6d20_anchor` layout, whose positions are relative to the state.
    for start in EE_ARM_START.values():
        anchored[:, start:start + 3] -= state[start:start + 3]
    return anchor_space.absolute_plan(anchored, state)


class Layout:
    """How one action space maps named physical components to the model's vectors.

    Attributes:
        kind: "joint", "ee" or "xr1".
        convention: The `client.conventions` name that clients use for this action space.
        targets: Name -> width of the absolute targets a plan returns.
        state: Name -> width of the measurements the model state is built from.
    """

    def __init__(self, schema):
        self.schema = schema
        if schema == xr1.SCHEMA:
            self.kind = "xr1"
        elif schema == anchor_space.SCHEMA:
            self.kind = "ee"
        else:
            self.kind = spaces.parse(schema)[0]  # Raises for unknown action spaces.
        self.convention = JOINT if self.kind == "joint" else EEF
        self.targets = dict(JOINT_COMPONENTS if self.kind == "joint" else EEF_COMPONENTS)
        self.state = dict(self.targets)
        if self.kind == "xr1":
            self.state.update({f"{side}_arm_joint": 6 for side in SIDES}, waist_pos=1)

    @property
    def end_effector(self):
        """Whether measured state and targets carry end-effector poses (and so tool rotations)."""
        return self.convention == EEF

    def neutral(self):
        """A neutral measurement for warm-up: zero joints and grippers, identity orientations."""
        return {name: np.zeros(width, np.float32) for name, width in self.state.items()}

    def model_state(self, measured):
        """Build the model's state vector from named measurements."""
        if self.kind == "xr1":
            return xr1.state_from_proprio(measured)
        if self.kind == "ee":
            return anchor_space.state_from_proprio(measured)
        return np.concatenate([np.asarray(measured[f"{side}_{part}"], np.float32).reshape(width)
                               for side in SIDES for part, width in (("arm_joint", 6), ("gripper_pos", 1))])

    def anchor(self, measured, state):
        """Return what the checkpoint's actions are relative to: XR1's measured poses, else the state."""
        return xr1.pose_from_proprio(measured) if self.kind == "xr1" else state

    def decode(self, anchor, actions):
        """Convert model action rows to absolute targets in the model's vector layout (for `LastPlan`)."""
        return xr1.decode(anchor, actions) if self.kind == "xr1" else spaces.decode(self.schema, anchor, actions)

    def encode(self, anchor, targets):
        """Inverse of `decode`: absolute targets in the model's vector layout -> action rows."""
        return xr1.encode(anchor, targets) if self.kind == "xr1" else spaces.encode(self.schema, anchor, targets)

    def plan(self, actions, measured, state):
        """Convert model action rows to named absolute targets, each [H, width]."""
        if self.kind == "xr1":
            return xr1.absolute_plan(actions, measured)
        if self.schema == anchor_space.SCHEMA:
            return anchor_space.absolute_plan(actions, state)
        if self.kind == "ee":
            return space_plan(self.schema, state, actions)
        targets = spaces.decode(self.schema, state, np.asarray(actions, np.float32))
        return {f"{side}_{part}": targets[:, start + offset:start + offset + width]
                for side, start in JOINT_ARM_START.items()
                for part, offset, width in (("arm_joint", 0, 6), ("gripper_pos", 6, 1))}


def joint_vector(targets):
    """Stack named joint targets into [H, 14] rows of the joint-space layout (6 joints, gripper per arm)."""
    return np.concatenate([np.asarray(targets[f"{side}_{part}"], np.float32)
                           for side in SIDES for part in ("arm_joint", "gripper_pos")], axis=-1)


class JointStepLimitExceeded(ValueError):
    """A plan exceeds the configured arm-joint step limit."""


def check_joint_steps(state, targets, limit):
    """Reject a plan whose first target or consecutive targets move an arm joint more than `limit` rad.

    This catches joint order, unit or normalization errors before they reach the arm. Grippers are
    not checked: their targets are absolute and may open or close in one step.

    Args:
        state: Measured joint-space state [14].
        targets: Named joint targets, each [H, width].
        limit: Largest allowed arm-joint motion per step, in rad.

    Raises:
        JointStepLimitExceeded: If any step moves an arm joint further than `limit`.
    """
    arms = np.concatenate([np.arange(start, start + 6) for start in JOINT_ARM_START.values()])
    path = np.concatenate([np.asarray(state, np.float32)[None, arms], joint_vector(targets)[:, arms]])
    step = float(np.nanmax(np.abs(np.diff(path, axis=0)))) if len(path) > 1 else 0.0
    if step > limit:
        raise JointStepLimitExceeded(f"Planned joint step {step:.3f} rad exceeds the {limit} rad limit (--max-joint-step)")
