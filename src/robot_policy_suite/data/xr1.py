"""The `xr1_arms_delta14` action space: XR1's arms-only contract of 14 local deltas and its 60D joint state.

Each action row holds, per arm (left, then right), the target relative to the measured pose at
the anchor frame, expressed in that pose's own frame: xyz (3), the axis-angle of
R_anchor^T R_target (3, radians) and the gripper difference (1). The 14 entries correspond
exactly to XR1's 60D action slots 0-6 and 8-14 (`XR1_ACTION_INDICES`); the other slots are
padding or the masked lift and base, not additional robot commands.
"""
from __future__ import annotations

import numpy as np

from robot_policy_suite.data.geometry import frame_rows

SCHEMA = "xr1_arms_delta14"
ACTION_DIM, STATE_DIM = 14, 60
XR1_ACTION_INDICES = list(range(7)) + list(range(8, 15))  # XR1 action slots of the 14 entries
EPS = 1e-6  # XR1's normalization epsilon: std + EPS and q99 - q01 + EPS

# Columns of one frame of `snapshot` (the [N, 112] arrays `rps prepare` compiles for this action space):
STATE = slice(0, 60)  # XR1's 60D state; only the first LIVE_STATE_DIM slots are measured
MEASURED_POSE = slice(60, 86)  # measured end-effector poses (`poses` of proprios), the action anchor
COMMANDED_POSE = slice(86, 112)  # commanded end-effector poses (`poses` of actions), the action targets
LIVE_STATE_DIM = 17  # arm joints, grippers and lift within STATE; the rest is padding
WAIST = 16  # the lift (waist) slot of STATE
# XR1 pose vectors hold per arm, left then right: xyz (offset 0), a row-major rotation matrix
# (offsets 3-11) and the gripper (offset 12).
ARM_POSE = 13  # width of one arm's pose
POSE_DIM = 2 * ARM_POSE  # width of a pose row, both arms


def matrix_to_rotvec(matrices: np.ndarray) -> np.ndarray:
    """Convert rotation matrices `[..., 3, 3]` to rotation vectors `[..., 3]`.

    A rotation vector is the axis times the angle, with the angle in [0, pi] radians.

    Goes through the unit quaternion (w, x, y, z): the diagonal gives each 4 q_i^2, and the
    largest of them (at least 1/4 of the sum) fixes the others through the off-diagonal sums and
    differences, 4 q_i q_j, without dividing by a small number. The angle is 2 atan2(|xyz|, w)
    with w >= 0. Computed in float64; at exactly pi the axis sign is arbitrary.
    """
    matrices = np.asarray(matrices, np.float64)
    r = matrices.reshape(-1, 3, 3)
    d0, d1, d2 = r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]
    squares = np.stack([1 + d0 + d1 + d2, 1 + d0 - d1 - d2, 1 - d0 + d1 - d2, 1 - d0 - d1 + d2], axis=1)
    wx, wy, wz = r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]
    xy, xz, yz = r[:, 0, 1] + r[:, 1, 0], r[:, 0, 2] + r[:, 2, 0], r[:, 1, 2] + r[:, 2, 1]
    products = np.stack([  # row i: 4 q_i (w, x, y, z)
        np.stack([squares[:, 0], wx, wy, wz], axis=1),
        np.stack([wx, squares[:, 1], xy, xz], axis=1),
        np.stack([wy, xy, squares[:, 2], yz], axis=1),
        np.stack([wz, xz, yz, squares[:, 3]], axis=1),
    ], axis=1)
    quaternion = products[np.arange(len(r)), np.argmax(squares, axis=1)]
    quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
    quaternion *= np.where(quaternion[:, :1] < 0, -1.0, 1.0)
    w, v = quaternion[:, 0], quaternion[:, 1:]
    s = np.linalg.norm(v, axis=1)
    angle = 2 * np.arctan2(s, w)
    tiny = s <= 1e-12
    scale = np.where(tiny, 2 / np.maximum(w, 1e-12), angle / np.where(tiny, 1.0, s))  # angle / s -> 2 / w
    return (v * scale[:, None]).reshape(matrices.shape[:-2] + (3,))


def poses(container, *, context="<episode>", n=None):
    """Return the pose rows `[N, 26]` of an episode group (`proprios` or `actions`).

    Each row holds, per arm, xyz, the row-major rotation matrix and the gripper.

    Args:
        container: The episode group.
        context: Label of the group, passed on with each field name.
        n: Number of frames (default: the length of `left_ee_pos`).

    Raises:
        ValueError: If any value is not finite.
    """
    n = len(container["left_ee_pos"]) if n is None else n
    parts = []
    for side in ("left", "right"):
        for name, width in (("ee_pos", 3), ("ee_rotm", 9), ("gripper_pos", 1)):
            field = f"{side}_{name}"
            parts.append(frame_rows(container[field], n, width, f"{context}.{field}"))
    result = np.concatenate(parts, axis=-1)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite XR1 pose")
    return result


def joint_rows(container, field, n, context):
    """Return the joint field `field` as float32 `[n, joints]`; `context` labels the group."""
    return np.asarray(container[field], np.float32).reshape(n, -1)


def states(container, *, context="<episode> proprios", n=None):
    """Return XR1's 60D states `[N, 60]` from an episode's `proprios`.

    Arm joints fill the slots from 0 (left) and 8 (right), grippers slots 7 and 15, and the
    waist slot `WAIST`; every other slot is zero.

    Raises:
        ValueError: If any value is not finite.
    """
    n = len(container["left_ee_pos"]) if n is None else n
    result = np.zeros((n, STATE_DIM), np.float32)
    for side, start, grip in (("left", 0, 7), ("right", 8, 15)):
        joints = joint_rows(container, f"{side}_arm_joint", n, context)
        result[:, start:start + joints.shape[1]] = joints
        field = f"{side}_gripper_pos"
        result[:, grip:grip + 1] = frame_rows(container[field], n, 1, f"{context}.{field}")
    # Arms-only recordings may omit the waist; its slot then stays zero.
    if "waist_pos" in container:
        result[:, WAIST:WAIST + 1] = frame_rows(container["waist_pos"], n, 1, f"{context}.waist_pos")
    if not np.isfinite(result).all():
        raise ValueError("Non-finite XR1 state")
    return result


def encode(anchor, targets):
    """Encode absolute target poses as `xr1_arms_delta14` actions relative to the anchor pose.

    Follows XR1's local-frame semantics and its float32 einsum operation order.

    Args:
        anchor: Measured pose rows `[..., 26]` at the anchor frame.
        targets: Commanded pose rows `[..., H, 26]`.

    Returns:
        float32 actions `[..., H, 14]`.

    Raises:
        ValueError: If any action is not finite.
    """
    targets = np.asarray(targets, np.float32)
    shape = targets.shape[:-1]
    anchor = np.broadcast_to(np.asarray(anchor, np.float32), targets.shape[:-2] + (POSE_DIM,)).reshape(-1, POSE_DIM)
    target = targets.reshape(-1, targets.shape[-2], POSE_DIM)
    parts = []
    for start in (0, ARM_POSE):
        rotation = anchor[:, start + 3:start + 12].reshape(-1, 3, 3)
        delta = target[:, :, start:start + 3] - anchor[:, None, start:start + 3]
        local = np.einsum("mlj,mjk->mlk", delta, rotation, optimize=True)
        target_rotation = target[:, :, start + 3:start + 12].reshape(*target.shape[:-1], 3, 3)
        relative = np.einsum("mji,mljk->mlik", rotation, target_rotation, optimize=True)
        aa = matrix_to_rotvec(relative)
        grip = target[:, :, start + 12:start + 13] - anchor[:, None, start + 12:start + 13]
        parts.extend([local, aa.astype(np.float32), grip])
    result = np.concatenate(parts, axis=-1).reshape(*shape, ACTION_DIM).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite XR1 action")
    return result


def _aa2rotm(aa):
    """Rodrigues: axis-angle [..., 3] -> rotation matrices [..., 3, 3] (inverse of `matrix_to_rotvec`)."""
    aa = np.asarray(aa, np.float64)
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = aa / np.maximum(theta, 1e-12)
    x, y, z = np.moveaxis(axis, -1, 0)
    zero = np.zeros_like(x)
    k = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*aa.shape[:-1], 3, 3)
    s, c = np.sin(theta)[..., None], np.cos(theta)[..., None]
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def decode(anchor, actions):
    """Decode actions back to absolute poses; the inverse of `encode`.

    Per arm: position `p + R d`, rotation `R exp(aa)`, gripper `g + dg`, as XR1's
    `recover_action`.

    Args:
        anchor: Measured pose row `[26]` at the anchor frame.
        actions: Local deltas `[H, 14]`.

    Returns:
        float32 absolute pose rows `[H, 26]`.
    """
    anchor, actions = np.asarray(anchor, np.float64), np.asarray(actions, np.float64)
    if anchor.shape != (POSE_DIM,) or actions.ndim != 2 or actions.shape[1] != ACTION_DIM:
        raise ValueError(f"Expected a [{POSE_DIM}] pose and [H,{ACTION_DIM}] actions, got {anchor.shape}, {actions.shape}")
    out = np.empty((len(actions), POSE_DIM))
    for pose, action in ((0, 0), (ARM_POSE, 7)):
        rotation = anchor[pose + 3:pose + 12].reshape(3, 3)
        out[:, pose:pose + 3] = anchor[pose:pose + 3] + actions[:, action:action + 3] @ rotation.T
        out[:, pose + 3:pose + 12] = (rotation @ _aa2rotm(actions[:, action + 3:action + 6])).reshape(-1, 9)
        out[:, pose + 12] = anchor[pose + 12] + actions[:, action + 6]
    return out.astype(np.float32)


def end_effector(poses):
    """Convert XR1 pose rows `[..., 26]` (per arm xyz, row-major rotation, gripper) to ee20 `[..., 20]`."""
    from robot_policy_suite.data.geometry import ee20_from_poses
    return ee20_from_poses(poses)


def snapshot(episode, *, annotation="<episode>"):
    """Return the compiled `[N, 112]` array of an episode: `STATE`, `MEASURED_POSE`, then `COMMANDED_POSE`."""
    measured = episode["proprios"]
    n = int(episode.get("num_frames", len(measured["left_ee_pos"])))
    return np.concatenate([states(measured, context=f"{annotation} proprios", n=n),
                           poses(measured, context=f"{annotation} proprios", n=n),
                           poses(episode["actions"], context=f"{annotation} actions", n=n)], axis=-1)


def sample(array, anchor, horizon):
    """Return the state `[60]`, action `[H, 14]` and loss mask `[H, 14]` at one anchor of a compiled array.

    Matches XR1's `action[t:t+H]`: targets past the episode end repeat the last frame and are
    masked from the loss.
    """
    steps = min(horizon, len(array) - anchor)
    targets = array[anchor:anchor + steps, COMMANDED_POSE]
    if steps < horizon:
        targets = np.concatenate([targets, np.repeat(targets[-1:], horizon - steps, axis=0)])
    action = encode(array[anchor, MEASURED_POSE], targets)
    mask = np.zeros_like(action)
    mask[:steps] = 1
    return np.array(array[anchor, STATE], copy=True), action, mask


def complete_chunks(array, horizon):
    """Return the actions `[W, H, 14]` of every complete H-frame window of a compiled array."""
    count = len(array) - horizon + 1
    if count < 1:
        return np.empty((0, horizon, ACTION_DIM), np.float32)
    targets = np.lib.stride_tricks.sliding_window_view(array[:, COMMANDED_POSE], horizon, axis=0)
    return encode(array[:count, MEASURED_POSE], targets.transpose(0, 2, 1))


def state_from_proprio(proprio):
    """Return the XR1 state `[60]` of a client's proprio.

    Robots without a lift send no `waist_pos` (the MiBot client omits it unless lift control is
    enabled); their recordings hold 0 there, so a missing waist is 0.
    """
    container = {key: np.asarray(value)[None] for key, value in proprio.items()}
    container.setdefault("waist_pos", np.zeros((1, 1), np.float32))
    return states(container)[0]


def pose_from_proprio(proprio):
    """Return the measured pose row `[26]` (the anchor of `encode` / `decode`) of a client's proprio.

    The proprio holds per arm `{side}_ee_pos`, `{side}_ee_aa` (axis-angle) and `{side}_gripper_pos`.
    """
    container = {}
    for side in ("left", "right"):
        container[f"{side}_ee_pos"] = np.asarray(proprio[f"{side}_ee_pos"]).reshape(1, 3)
        container[f"{side}_ee_rotm"] = _aa2rotm(np.asarray(proprio[f"{side}_ee_aa"]).reshape(3)).reshape(1, 9)
        container[f"{side}_gripper_pos"] = np.asarray(proprio[f"{side}_gripper_pos"]).reshape(1, 1)
    return poses(container)[0]


def absolute_plan(actions, proprio):
    """Convert predicted actions to absolute per-arm targets.

    Args:
        actions: Predicted actions `[H, 14]`.
        proprio: The client's measured state: per arm `{side}_ee_pos`, `{side}_ee_aa`
            (axis-angle, radians) and `{side}_gripper_pos`.

    Returns:
        `{side}_ee_pos` `[H, 3]`, `{side}_ee_aa` `[H, 3]` and `{side}_gripper_pos` `[H, 1]`
        for each arm.

    Raises:
        ValueError: If `actions` is not a finite `[H, 14]` array.
    """
    # SciPy is imported lazily: it is needed only for serving, and XR1's training environment lacks it.
    from scipy.spatial.transform import Rotation
    actions = np.asarray(actions, np.float32)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or not np.isfinite(actions).all():
        raise ValueError("Expected finite [horizon,14] XR1 arms actions")
    plan = {}
    for side, start in (("left", 0), ("right", 7)):
        rotation = Rotation.from_rotvec(np.asarray(proprio[f"{side}_ee_aa"]).reshape(3))
        plan[f"{side}_ee_pos"] = (np.asarray(proprio[f"{side}_ee_pos"], np.float32).reshape(1, 3)
                                  + actions[:, start:start + 3] @ rotation.as_matrix().T).astype(np.float32)
        plan[f"{side}_ee_aa"] = (rotation * Rotation.from_rotvec(actions[:, start + 3:start + 6])).as_rotvec().astype(np.float32)
        plan[f"{side}_gripper_pos"] = (np.asarray(proprio[f"{side}_gripper_pos"], np.float32).reshape(1, 1)
                                       + actions[:, start + 6:start + 7])
    return plan


def statistics(dataset):
    """Compute XR1-style normalization statistics of a `RobotDataset`.

    Action mean/std are per horizon step over every complete window; state q01/q99 and
    moments cover every frame's live slots and are zero-padded to 60.

    Raises:
        ValueError: If no episode has a complete window.
    """
    horizon = dataset.horizon
    total = np.zeros((horizon, ACTION_DIM), np.float64)
    square = np.zeros_like(total)
    count, state_rows = 0, []
    for index, row in enumerate(dataset.rows):
        array = (dataset.compiled_array(row)
                 if row.get("array_path") else snapshot(dataset.episode(row)))
        actions = complete_chunks(array, horizon)
        total += actions.sum(axis=0, dtype=np.float64)
        square += np.square(actions, dtype=np.float64).sum(axis=0)
        count += len(actions)
        state_rows.append(np.array(array[:, :LIVE_STATE_DIM], copy=True))
        if (index + 1) % 50 == 0:
            print(f"XR1 statistics: {index + 1}/{len(dataset.rows)} trajectories", flush=True)
    if not count:
        raise ValueError("No complete windows for XR1 normalization")
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean * mean, 0))
    state = np.concatenate(state_rows)
    q01, q99 = np.quantile(state, [0.01, 0.99], axis=0)
    def padded(value):
        return np.pad(value, (0, STATE_DIM - len(value))).tolist()
    return dict(action_schema=SCHEMA, action_dim=ACTION_DIM, state_dim=STATE_DIM,
                xr1_action_indices=XR1_ACTION_INDICES,
                horizon=horizon, normalization_anchors=count, total_anchors=len(dataset),
                method="XR1: all complete windows, per-horizon action mean/std; all-frame state q01/q99",
                action=dict(mean=mean.tolist(), std=std.tolist()),
                state=dict(q01=padded(q01), q99=padded(q99), mean=padded(state.mean(0)), std=padded(state.std(0))))
