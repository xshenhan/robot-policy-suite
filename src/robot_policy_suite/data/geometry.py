"""End-effector vector packing and rotation 6D conversions shared by every action space.

An end-effector vector ("ee20") holds, for the left then the right arm,
`[xyz(3), rotation 6D(6), gripper(1)]`: 20 floats. Rotation 6D is the first two
COLUMNS of the rotation matrix, `R[:, 0]` then `R[:, 1]`. Episodes store each
rotation as a row-major 3x3 matrix (`{side}_ee_rotm`, 9 floats). The module depends
on NumPy only.
"""
from __future__ import annotations

import numpy as np

SIDES = ("left", "right")
ARM_WIDTH = 10  # xyz(3) + rotation 6D(6) + gripper(1)
ARM_STARTS = (0, ARM_WIDTH)  # first column of each arm in an ee20 vector
POSITION, ROTATION6D, GRIPPER = slice(0, 3), slice(3, 9), slice(9, 10)  # within one arm
DEGENERATE = 1e-8  # norm below which a rotation 6D column cannot be normalized


def rot6d(matrix):
    """Convert rotation matrices `[..., 3, 3]` to rotation 6D `[..., 6]` (first two columns)."""
    return np.concatenate([matrix[..., :, 0], matrix[..., :, 1]], axis=-1)


def matrix_from_rot6d(value, strict=False):
    """Convert rotation 6D `[..., 6]` to float64 rotation matrices `[..., 3, 3]` by Gram-Schmidt.

    The columns are the normalized first vector, the second vector made orthogonal to it,
    and their cross product.

    Args:
        value: Rotation 6D values, first column then second column.
        strict: If true, raise on a vector shorter than `DEGENERATE`. Otherwise its norm is
            clamped to `DEGENERATE` and the result is then not a rotation.

    Raises:
        ValueError: If `strict` is true and either 3-vector is degenerate.
    """
    value = np.asarray(value, np.float64)
    a, b = value[..., :3], value[..., 3:6]
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    if strict and np.any(norm < DEGENERATE):
        raise ValueError("Degenerate rotation6d first column")
    a = a / np.maximum(norm, DEGENERATE)
    b = b - np.sum(a * b, axis=-1, keepdims=True) * a
    norm = np.linalg.norm(b, axis=-1, keepdims=True)
    if strict and np.any(norm < DEGENERATE):
        raise ValueError("Degenerate rotation6d second column")
    b = b / np.maximum(norm, DEGENERATE)
    return np.stack([a, b, np.cross(a, b)], axis=-1)


def pack_arm(position, rotation, gripper):
    """Pack one arm as `[xyz, rotation 6D, gripper]` `[..., 10]`.

    Args:
        position: xyz `[..., 3]`.
        rotation: Rotation matrices `[..., 3, 3]`.
        gripper: Gripper position `[..., 1]`.
    """
    return np.concatenate([position, rotation[..., :, 0], rotation[..., :, 1], gripper], axis=-1)


def frame_rows(values, n, width, field):
    """Return `values` as a float32 `[n, width]` array.

    `field` names the episode field the values come from; it is accepted for context and
    does not affect the result.
    """
    return np.asarray(values, np.float32).reshape(n, width)


def ee20(container, frames=slice(None)):
    """Pack the selected frames of an episode group as float32 ee20 vectors `[N, 20]`.

    Args:
        container: An episode's `proprios` or `actions`, holding `{side}_ee_pos`,
            `{side}_ee_rotm` (row-major) and `{side}_gripper_pos` per frame.
        frames: Frames to pack (default: all).
    """
    n = len(range(*frames.indices(len(container["left_ee_pos"]))))
    parts = []
    for side in SIDES:
        rows = []
        for name, width in (("ee_pos", 3), ("ee_rotm", 9), ("gripper_pos", 1)):
            field = f"{side}_{name}"
            rows.append(frame_rows(container[field][frames], n, width, field))
        position, rotation, gripper = rows
        parts.append(pack_arm(position, rotation.reshape(n, 3, 3), gripper))
    return np.concatenate(parts, axis=-1)


POSE_WIDTH = 13  # one arm of a pose row: xyz(3), row-major rotation matrix(9), gripper(1)


def ee20_from_poses(poses):
    """Convert pose rows `[..., 26]` to ee20 vectors `[..., 20]`.

    Each pose row holds, per arm, xyz, a row-major rotation matrix and the gripper (`xr1.poses`).
    """
    poses = np.asarray(poses, np.float32)
    parts = []
    for start in (0, POSE_WIDTH):
        rotation = poses[..., start + 3:start + 12].reshape(*poses.shape[:-1], 3, 3)
        parts.append(pack_arm(poses[..., start:start + 3], rotation, poses[..., start + 12:start + 13]))
    return np.concatenate(parts, axis=-1)
