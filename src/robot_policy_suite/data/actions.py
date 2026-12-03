"""The `ee6d20_anchor` action space: vectors, action chunks, episode ends and serving helpers.

State and targets are 20D end-effector vectors (`data.geometry`: per arm xyz, rotation 6D,
gripper). A chunk anchored at frame t holds the commanded `actions[t:t+H]` with each arm's
xyz minus the measured xyz at t (base frame); rotation and gripper stay absolute.

Compiled arrays (`data.compile_arrays: true`) have shape `[2, N, 20]`: `MEASURED`
(proprios), then `COMMANDED` (actions), both absolute.

`SCHEMA` and `dimensions` are re-exported from `data.action_spaces`, the table of every
action space.
"""
from __future__ import annotations

import numpy as np

from robot_policy_suite.data import geometry
from robot_policy_suite.data.action_spaces import DEFAULT as SCHEMA
from robot_policy_suite.data.action_spaces import dimensions

__all__ = ["SCHEMA", "dimensions", "MEASURED", "COMMANDED", "TAIL_POLICIES", "tail_policy", "target_frames",
           "anchor_relative", "vector", "sequence", "chunk", "matrix_from_6d", "state_from_proprio",
           "absolute_plan"]

MEASURED, COMMANDED = 0, 1  # indices along the first axis of a compiled [2, N, 20] array

# Tail policies: what a chunk that runs past the end of its episode holds. `data.tail_policy`
# selects one for the RPS training loop; upstream trainers fix their own
# (docs/data.md#episode-ends).
TAIL_POLICIES = {
    "complete": "anchors only where all H targets exist (RPS training loop default)",
    "masked_repeat": "every frame is an anchor; missing targets repeat the last frame and are masked from the loss",
    "repeat": "every frame is an anchor; missing targets repeat the last frame, unmasked (OpenPI, as LeRobot)",
}


def tail_policy(data) -> str:
    """Return the RPS training loop's `data.tail_policy` for `ee6d20_anchor`.

    Returns:
        `complete` (default) or `masked_repeat`.

    Raises:
        ValueError: For any other value.
    """
    value = data.get("tail_policy") or "complete"
    if value not in ("complete", "masked_repeat"):
        raise ValueError(f"data.tail_policy must be complete or masked_repeat, not {value!r}")
    return value


def target_frames(anchor, horizon, num_frames):
    """Return the frame index of each target in the chunk at `anchor`, and which targets are real.

    Args:
        anchor: Anchor frame.
        horizon: Chunk length H.
        num_frames: Frames in the episode.

    Returns:
        `(frames, real)`, both `[H]`: target frame indices, with the last frame repeated past
        the episode end, and a boolean mask that is false for those repeated targets.
    """
    steps = np.arange(anchor, anchor + horizon)
    return np.minimum(steps, num_frames - 1), steps < num_frames


def anchor_relative(targets, state):
    """Convert absolute ee20 targets `[..., 20]` to `ee6d20_anchor` actions.

    Each arm's xyz becomes the difference to the anchor state's xyz; rotation 6D and gripper
    are copied unchanged. `state` must broadcast against `targets`.
    """
    targets = np.array(targets, np.float32, copy=True)
    for start in geometry.ARM_STARTS:
        targets[..., start:start + 3] -= state[..., start:start + 3]
    return targets


def vector(container: dict, frame: int) -> np.ndarray:
    """Return the ee20 vector `[20]` of one frame of an episode's `proprios` or `actions`.

    Raises:
        ValueError: If any value is not finite.
    """
    result = geometry.ee20(container, slice(frame, frame + 1))[0]
    if not np.isfinite(result).all():
        raise ValueError("Non-finite action/state")
    return result


def sequence(container: dict) -> np.ndarray:
    """Return every frame of an episode's `proprios` or `actions` as absolute ee20 vectors `[N, 20]`.

    Raises:
        ValueError: If any value is not finite.
    """
    result = geometry.ee20(container)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite action/state")
    return result


def chunk(episode: dict, anchor: int, horizon: int) -> np.ndarray:
    """Return the `ee6d20_anchor` action chunk `[horizon, 20]` of one complete window.

    The window must lie inside the episode; no episode-end padding is applied.

    Raises:
        ValueError: If the window leaves the episode or holds non-finite values.
    """
    if anchor < 0 or horizon < 1 or anchor + horizon > episode["num_frames"]:
        raise ValueError("Action chunk must stay within one episode; no unmasked tail padding")
    state = vector(episode["proprios"], anchor)
    targets = geometry.ee20(episode["actions"], slice(anchor, anchor + horizon))
    if not np.isfinite(targets).all():
        raise ValueError("Non-finite action")
    # Rotation and gripper stay absolute; both arms' xyz are relative to the same anchor frame.
    return anchor_relative(targets, state)


def matrix_from_6d(value: np.ndarray) -> np.ndarray:
    """Convert rotation 6D to float32 rotation matrices, raising on a degenerate vector.

    See `geometry.matrix_from_rot6d` with `strict=True`.
    """
    return geometry.matrix_from_rot6d(value, strict=True).astype(np.float32)


def state_from_proprio(proprio: dict) -> np.ndarray:
    """Return the ee20 state `[20]` of a robot request.

    Args:
        proprio: Per arm `{side}_ee_pos` (xyz), `{side}_ee_aa` (axis-angle, radians) and
            `{side}_gripper_pos`.
    """
    # SciPy is imported lazily: it is needed only for serving, and XR1's training environment lacks it.
    from scipy.spatial.transform import Rotation
    container = {}
    for side in geometry.SIDES:
        for name, width in [("ee_pos", 3), ("gripper_pos", 1)]:
            x = np.asarray(proprio[f"{side}_{name}"], np.float32).reshape(width)
            container[f"{side}_{name}"] = x[None]
        aa = np.asarray(proprio[f"{side}_ee_aa"], np.float32).reshape(3)
        container[f"{side}_ee_rotm"] = Rotation.from_rotvec(aa).as_matrix().reshape(1, 9)
    return vector(container, 0)


def absolute_plan(actions: np.ndarray, anchor_state: np.ndarray) -> dict[str, np.ndarray]:
    """Convert predicted `ee6d20_anchor` actions to absolute per-arm targets.

    Args:
        actions: Predicted actions `[H, 20]`.
        anchor_state: The ee20 state `[20]` the actions are relative to.

    Returns:
        `{side}_ee_pos` `[H, 3]`, `{side}_ee_aa` (axis-angle, radians) `[H, 3]` and
        `{side}_gripper_pos` `[H, 1]` for each arm, as float32.

    Raises:
        ValueError: If `actions` is not a finite `[H, 20]` array or holds a degenerate rotation.
    """
    actions = np.asarray(actions, np.float32)
    if actions.ndim != 2 or actions.shape[-1] != 20 or not np.isfinite(actions).all():
        raise ValueError("Expected finite [horizon,20] actions")
    from scipy.spatial.transform import Rotation  # Serving only; see `state_from_proprio`.
    result = {}
    for side, start in zip(geometry.SIDES, geometry.ARM_STARTS, strict=True):
        result[f"{side}_ee_pos"] = actions[:, start:start + 3] + anchor_state[start:start + 3]
        rot = matrix_from_6d(actions[:, start + 3:start + 9])
        result[f"{side}_ee_aa"] = Rotation.from_matrix(rot).as_rotvec().astype(np.float32)
        result[f"{side}_gripper_pos"] = actions[:, start + 9:start + 10]
    return result
