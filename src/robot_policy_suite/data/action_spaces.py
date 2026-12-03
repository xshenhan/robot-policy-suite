"""Registry of every action space that `data.action_schema` can select.

`data.action_schema` is recorded in manifests, `normalize.json` and exports; its value names
the action space. For an observation at frame t, a[t+k] are the commanded targets and s[t] is
the measured state:

| action space       | action | state | each action row k                                              |
| ------------------ | ------ | ----- | -------------------------------------------------------------- |
| `ee6d20_anchor`    | 20     | 20    | end-effector a[t+k]; xyz minus s[t]'s xyz (base frame);        |
|                    |        |       | rotation 6D and gripper absolute                               |
| `xr1_arms_delta14` | 14     | 60    | per arm: a[t+k] relative to the measured pose at t, expressed  |
|                    |        |       | in that pose's own frame (local xyz, axis-angle of R_s^T R_a), |
|                    |        |       | gripper difference; state is XR1's 60D joint layout            |
| `joint_abs`        | 14     | 14    | joints a[t+k]                                                  |
| `joint_rel`        | 14     | 14    | a[t+k] - s[t]                                                  |
| `joint_delta`      | 14     | 14    | a[t+k] - a[t+k-1], with a[t-1] := s[t] (per-step differences)  |
| `ee_abs`           | 20     | 20    | end-effector a[t+k]                                            |
| `ee_rel`           | 20     | 20    | xyz difference to s[t] (base frame), rotation R_s^T R_a        |
| `ee_delta`         | 20     | 20    | as `ee_rel`, against a[t+k-1] with a[t-1] := s[t]              |

Joint vectors are, per arm, 6 joints + gripper; end-effector vectors are, per arm, xyz +
rotation 6D (first two matrix columns) + gripper (`data.geometry`). Grippers are absolute in
the joint and `ee_*` spaces. The "delta" of `xr1_arms_delta14` is relative to the anchor
pose, unlike the per-step `*_delta` spaces.
"""
from __future__ import annotations

from typing import NamedTuple


class ActionSpace(NamedTuple):
    """Dimensions and description of one action space.

    Attributes:
        action_dim: Width of one action row.
        state_dim: Width of the state vector.
        module: Dotted path of the module that implements the encoding.
        summary: One-line description of each action row.
    """

    action_dim: int
    state_dim: int
    module: str
    summary: str


SPACES = {
    "ee6d20_anchor": ActionSpace(20, 20, "robot_policy_suite.data.actions",
                                 "end-effector targets; xyz relative to the measured xyz at t, rotation/gripper absolute"),
    "xr1_arms_delta14": ActionSpace(14, 60, "robot_policy_suite.data.xr1",
                                    "per arm: target relative to the measured pose at t, in that pose's frame "
                                    "(xyz, axis-angle, gripper difference); XR1 60D joint state"),
    "joint_abs": ActionSpace(14, 14, "robot_policy_suite.data.spaces", "absolute joint targets"),
    "joint_rel": ActionSpace(14, 14, "robot_policy_suite.data.spaces", "joint targets minus the measured joints at t"),
    "joint_delta": ActionSpace(14, 14, "robot_policy_suite.data.spaces",
                               "joint target minus the previous target (the measured joints for the first)"),
    "ee_abs": ActionSpace(20, 20, "robot_policy_suite.data.spaces", "absolute end-effector targets"),
    "ee_rel": ActionSpace(20, 20, "robot_policy_suite.data.spaces",
                          "end-effector targets relative to the measured pose at t"),
    "ee_delta": ActionSpace(20, 20, "robot_policy_suite.data.spaces",
                            "end-effector target relative to the previous target (the measured pose for the first)"),
}
DEFAULT = "ee6d20_anchor"


def get(name) -> ActionSpace:
    """Return the action space registered as `name`.

    Raises:
        ValueError: If `name` is unknown; the message names `data.action_schema` and lists
            the valid choices.
    """
    if name not in SPACES:
        raise ValueError(f"Unknown action space {name!r} in data.action_schema; choose one of "
                         f"{', '.join(SPACES)} (docs/data.md#action-spaces)")
    return SPACES[name]


def dimensions(name=DEFAULT):
    """Return the `(action_dim, state_dim)` widths of the action space `name`."""
    space = get(name)
    return space.action_dim, space.state_dim
