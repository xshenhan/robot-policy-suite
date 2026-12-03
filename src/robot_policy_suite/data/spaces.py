"""The six bimanual joint/end-effector action spaces: {absolute, delta, relative} x {joint, end-effector}.

Per arm (left, then right):

- joint: 6 joint positions + gripper -> 14D state and action
- ee:    xyz(3) + rotation 6D (first two rotation-matrix columns) + gripper -> 20D

For an observation at frame t and targets a[t..t+H-1]:

- `*_abs`:   a[t+k]
- `*_rel`:   a[t+k] relative to the measured state s[t]
- `*_delta`: a[t+k] relative to a[t+k-1], with a[t-1] := s[t]

Joints use differences. End-effector positions use base-frame differences and
rotations use R_ref^T R_target. Grippers are always absolute. The state is the
absolute measured joint (14D) or end-effector (20D) vector. Both kinds use
`{side}_ee_pos`, `{side}_ee_rotm` and `{side}_gripper_pos` in `proprios` and
`actions`. Joint spaces also require `{side}_arm_joint` in both groups.

Compiled [N, 68] arrays use these column slices:

| Block         | Joint slice   | End-effector slice |
|---------------|---------------|--------------------|
| Measured      | `0:14`        | `14:34`            |
| Commanded     | `34:48`       | `48:68`            |

Joint spaces store both kinds of data and use the joint slices for training.
End-effector spaces use the end-effector slices and fill the joint blocks with NaN.
"""
from __future__ import annotations

import numpy as np

from robot_policy_suite.data import action_spaces, geometry

KINDS = {"joint": 14, "ee": 20}
MODES = ("abs", "delta", "rel")
SCHEMAS = tuple(f"{kind}_{mode}" for kind in KINDS for mode in MODES)
JOINT, EE = slice(0, 14), slice(14, 34)  # within MEASURED or COMMANDED
WIDTH = 34  # absolute joint(14) + absolute ee(20)
MEASURED, COMMANDED = slice(0, WIDTH), slice(WIDTH, 2 * WIDTH)  # columns of a compiled [N, 68] array
# Floor applied to each standard deviation under mean_std normalization (`normalize.mode_fields`).
STD_FLOOR = 1e-4


def is_space(schema) -> bool:
    """Return whether `schema` names one of the six joint/end-effector action spaces."""
    return schema in SCHEMAS


def parse(schema):
    """Return the `(kind, mode)` of one of the six action spaces, e.g. `("ee", "rel")`.

    Raises:
        ValueError: If `schema` is unknown or names another action space.
    """
    if schema not in SCHEMAS:
        action_spaces.get(schema)  # unknown names raise the registry's error
        raise ValueError(f"{schema} is not a joint/end-effector action space ({', '.join(SCHEMAS)})")
    kind, mode = schema.split("_")
    return kind, mode


def dimensions(schema):
    """Return the `(action_dim, state_dim)` widths of `schema`."""
    kind, _ = parse(schema)
    return KINDS[kind], KINDS[kind]


def columns(schema):
    """Return the columns of `schema`'s kind within `MEASURED` or `COMMANDED`: `JOINT` or `EE`."""
    kind, _ = parse(schema)
    return JOINT if kind == "joint" else EE


def _vectors(container, group, schema) -> np.ndarray:
    """Return absolute joint (14) and end-effector (20) vectors `[N, 34]` of one episode group.

    For `ee_*` schemas the joint block is NaN, so `{side}_arm_joint` is not required.
    """
    n = len(container["left_ee_pos"])
    joint = []
    ee = geometry.ee20(container)
    if schema is not None and parse(schema)[0] == "ee":
        if not np.isfinite(ee).all():
            raise ValueError("Non-finite end-effector values")
        return np.concatenate([np.full((n, 14), np.nan, np.float32), ee], axis=-1)
    for side, start in zip(geometry.SIDES, geometry.ARM_STARTS, strict=True):
        key = f"{side}_arm_joint"
        if key not in container:
            raise ValueError(f"Joint action spaces require {group}.{key}; supply six arm joints per frame")
        joints = np.asarray(container[key], np.float32)
        if not joints.ndim or len(joints) != n or joints.size != n * 6:
            raise ValueError(f"{group}.{key} must contain six arm joints per frame")
        joint.extend([joints.reshape(n, 6), ee[:, start + geometry.GRIPPER.start:start + geometry.GRIPPER.stop]])
    result = np.concatenate([*joint, ee], axis=-1)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite joint/end-effector values")
    return result


def snapshot(episode, schema=None) -> np.ndarray:
    """Return the compiled `[N, 68]` array of an episode: measured, then commanded vectors.

    The joint blocks are NaN for `ee_*` schemas.

    Raises:
        ValueError: If a required field is missing or malformed, or a value is not finite.
    """
    return np.concatenate([_vectors(episode[group], group, schema) for group in ("proprios", "actions")], axis=-1)


def _rotm(r6):
    """Convert rotation 6D to float64 matrices; degenerate vectors are clamped, not rejected (`geometry`)."""
    return geometry.matrix_from_rot6d(r6)


_r6 = geometry.rot6d


def _relative_ee(reference, target):
    """Express ee20 `target` against `reference`: xyz difference, R_ref^T R_target, absolute gripper."""
    out = np.array(target, np.float64, copy=True)
    for s in (0, 10):
        out[..., s:s + 3] = target[..., s:s + 3] - reference[..., s:s + 3]
        out[..., s + 3:s + 9] = _r6(np.swapaxes(_rotm(reference[..., s + 3:s + 9]), -1, -2) @ _rotm(target[..., s + 3:s + 9]))
    return out


def _compose_ee(reference, relative):
    """Inverse of `_relative_ee`: xyz sum, R_ref R_relative, gripper from `relative`."""
    out = np.array(relative, np.float64, copy=True)
    for s in (0, 10):
        out[..., s:s + 3] = reference[..., s:s + 3] + relative[..., s:s + 3]
        out[..., s + 3:s + 9] = _r6(_rotm(reference[..., s + 3:s + 9]) @ _rotm(relative[..., s + 3:s + 9]))
    return out


GRIPS = {"joint": (6, 13), "ee": (9, 19)}  # gripper columns of each kind, left then right


def encode(schema, state, targets):
    """Encode absolute targets as actions in `schema`.

    Args:
        schema: One of the six action spaces.
        state: Absolute measured state `[D]` at the anchor frame.
        targets: Absolute commanded targets `[H, D]`.

    Returns:
        float32 actions `[H, D]`.
    """
    kind, mode = parse(schema)
    state, targets = np.asarray(state, np.float64), np.asarray(targets, np.float64)
    reference = np.concatenate([state[None], targets[:-1]], axis=0) if mode == "delta" else state
    return encode_targets(kind, mode, reference, targets)


def encode_targets(kind, mode, reference, targets):
    """Encode absolute targets against references already chosen per mode.

    `reference` is the anchor state for `rel` and the previous target (the state for the first
    step) for `delta`; it is ignored for `abs`.

    Raises:
        ValueError: If the result is not finite.
    """
    targets = np.asarray(targets, np.float64)
    if mode == "abs":
        out = targets
    elif kind == "joint":
        out = targets - np.asarray(reference, np.float64)
        out[..., GRIPS[kind]] = targets[..., GRIPS[kind]]
    else:
        out = _relative_ee(reference, targets)
    out = np.asarray(out, np.float32)
    if not np.isfinite(out).all():
        raise ValueError("Non-finite action")
    return out


def decode(schema, state, actions):
    """Decode actions in `schema` back to absolute targets; the inverse of `encode`.

    Args:
        schema: One of the six action spaces.
        state: Absolute measured state `[D]` at the anchor frame.
        actions: Actions `[H, D]`.

    Returns:
        float32 absolute targets `[H, D]`.
    """
    kind, mode = parse(schema)
    state, actions = np.asarray(state, np.float64), np.asarray(actions, np.float64)
    if mode == "abs":
        return actions.astype(np.float32)
    if kind == "joint":
        if mode == "rel":
            out = actions + state
        else:
            out = state + np.cumsum(actions, axis=0)
        out[..., GRIPS[kind]] = actions[..., GRIPS[kind]]
        return out.astype(np.float32)
    if mode == "rel":
        return _compose_ee(np.broadcast_to(state, actions.shape), actions).astype(np.float32)
    out, reference = np.empty_like(actions), state
    for k in range(len(actions)):
        out[k] = reference = _compose_ee(reference, actions[k])
    return out.astype(np.float32)


def sample(array, anchor, horizon, schema):
    """Return the state `[D]`, action `[H, D]` and loss mask `[H, D]` at one anchor of a compiled array.

    Targets past the episode end repeat the last frame and are masked from the loss (tail policy
    `masked_repeat`, the only one these action spaces use).

    Args:
        array: Compiled `[N, 68]` episode array.
        anchor: Anchor frame.
        horizon: Action chunk length H.
        schema: One of the six action spaces.
    """
    cols = columns(schema)
    steps = min(horizon, len(array) - anchor)
    targets = np.asarray(array[anchor:anchor + steps, COMMANDED][:, cols])
    if steps < horizon:
        targets = np.concatenate([targets, np.repeat(targets[-1:], horizon - steps, axis=0)])
    state = np.array(array[anchor, MEASURED][cols], np.float32, copy=True)
    action = encode(schema, state, targets)  # repeated tail targets are masked below
    mask = np.zeros_like(action)
    mask[:steps] = 1
    return state, action, mask


def state_at(array, index, schema):
    """Return a float32 copy of the measured state of `schema`'s kind at frame `index`."""
    return np.array(array[index, MEASURED][columns(schema)], np.float32, copy=True)
