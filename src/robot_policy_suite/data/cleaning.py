"""Static-frame trimming and fisheye rectification for converted teleoperation episodes.

The ARX bag converter (`data.arx_rosbag`) applies both by default.

Static trimming judges the measured proprioception (end-effector pose, joints, grippers,
waist). The leading pause is dropped, a pause of at least `STATIC_GAP_SECONDS` inside an
episode splits it (its first `STATIC_MIDDLE_KEEP_SECONDS` stay with the preceding motion),
and a trailing pause is cut to `STATIC_TAIL_KEEP_SECONDS`, so every segment still shows the
robot coming to rest. Segments whose motion is shorter than `MIN_SEGMENT_SECONDS` are dropped.

Fisheye views are rectified with the recorded K/D (OpenCV fisheye model) onto a pinhole
camera with a fixed horizontal field of view and the recorded principal point. The robot
client must apply the same rectification at run time; for the MiBot client, set
`data.client_distortion_mode: calibrated_fisheye`.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

# Largest displacement from a local baseline that still counts as static, per signal kind:
# metres for positions, radians for rotations (geodesic angle) and joints, and the recorded
# units for grippers and the waist.
TOLERANCES = {"position": 0.005, "rotation": math.radians(0.5), "joint": math.radians(0.5),
              "gripper": 0.01, "waist": 0.01}
# Motion is confirmed only once some signal exceeds its tolerance by this factor.
CONFIRM = {"position": 2.0, "rotation": 2.0, "joint": 2.0, "gripper": 3.0, "waist": 2.0}
LOOKAHEAD_FRAMES = 15      # frames inspected after a local baseline
MIN_MOTION_FRAMES = 5      # frames that must leave tolerance to count as motion
BASELINE_FRAMES = 5        # frames forming the robust local baseline
STATIC_GAP_SECONDS = 1.5          # shortest interior pause that splits an episode
STATIC_TAIL_KEEP_SECONDS = 1.5    # retained head of the trailing pause
STATIC_MIDDLE_KEEP_SECONDS = 1.0  # retained head of an interior pause
MIN_SEGMENT_SECONDS = 0.5         # shortest motion that keeps a segment
RECTIFIED_FOV_DEG = 105.0         # horizontal field of view of the rectified pinhole camera


def signal_kind(name):
    """Return the `TOLERANCES` kind of a proprioception field name, or None to ignore the field."""
    name = name.lower()
    if "gripper" in name:  # checked before position: `left_gripper_pos` contains both tokens
        return "gripper"
    if "rotm" in name or "rotation" in name:
        return "rotation"
    if "joint" in name:
        return "joint"
    if "waist" in name:
        return "waist"
    if "ee_pos" in name or "position" in name:
        return "position"
    return None


def displacement(reference, samples, kind):
    """Return the distance of each sample `[T, D]` from `reference` `[D]`.

    Positions use the Euclidean norm, rotations (row-major 3x3 matrices) the geodesic angle in
    radians, and other kinds the largest absolute component difference.
    """
    if kind == "position":
        return np.linalg.norm(samples - reference, axis=1)
    if kind == "rotation":
        relative = samples.reshape(-1, 3, 3) @ reference.reshape(3, 3).T
        return np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))
    return np.max(np.abs(samples - reference), axis=1)


def robust_center(window):
    """Return the actual sample nearest the per-dimension median of `window`."""
    return window[int(np.argmin(np.linalg.norm(window - np.median(window, axis=0), axis=1)))]


def motion_arrays(proprios):
    """Return `(kind, [T, D] float64 array)` for every finite, recognized proprioception stream."""
    arrays = []
    for name, values in proprios.items():
        kind = signal_kind(name)
        array = np.asarray(values, np.float64)
        if kind and array.ndim == 2 and len(array) >= 2 and np.isfinite(array).all():
            if kind != "rotation" or array.shape[1] == 9:
                arrays.append((kind, array))
    return arrays


def next_motion_onset(arrays, start, limit):
    """Return the first frame at or after `start` that begins sustained motion, or None.

    A window of `LOOKAHEAD_FRAMES` is compared with the robust center of the preceding
    `BASELINE_FRAMES`. It counts as motion when at least `MIN_MOTION_FRAMES` frames leave
    tolerance and some signal exceeds its tolerance by the `CONFIRM` factor.
    """
    for window_start in range(max(1, start), limit):
        window_end = min(limit, window_start + LOOKAHEAD_FRAMES)
        if window_end - window_start < MIN_MOTION_FRAMES:
            return None
        moving, confirmed = np.zeros(window_end - window_start, bool), False
        for kind, array in arrays:
            d = displacement(robust_center(array[max(0, window_start - BASELINE_FRAMES):window_start]),
                             array[window_start:window_end], kind)
            moving |= d > TOLERANCES[kind]
            confirmed |= float(d.max()) > TOLERANCES[kind] * CONFIRM[kind]
        if confirmed and np.count_nonzero(moving) >= MIN_MOTION_FRAMES:
            return window_start + int(np.flatnonzero(moving)[0])
    return None


def is_static(arrays, start, end):
    """Return whether every signal stays within tolerance of its robust center over `[start, end)`."""
    return all(float(displacement(robust_center(a[start:end]), a[start:end], k).max()) <= TOLERANCES[k]
               for k, a in arrays)


def next_static_onset(arrays, start, limit, frames):
    """Return the first frame at or after `start` that begins `frames` static frames, or None."""
    for s in range(max(0, start), limit - frames + 1):
        if is_static(arrays, s, s + frames):
            return s
    return None


def static_run_end(arrays, pause_start, limit, frames):
    """Return the first frame after a pause at which any signal leaves its tolerance, or `limit`.

    The pause starts at `pause_start`; its first `frames` frames give each signal's reference.
    """
    end = limit
    for kind, array in arrays:
        rest = array[pause_start + frames:limit]
        if len(rest):
            moved = np.flatnonzero(displacement(robust_center(array[pause_start:pause_start + frames]), rest, kind)
                                   > TOLERANCES[kind])
            if moved.size:
                end = min(end, pause_start + frames + int(moved[0]))
    return end


class Segment(NamedTuple):
    """One retained range of an episode's frames."""

    start: int       # first retained frame
    end: int         # one past the last retained frame
    motion_end: int  # frames [motion_end, end) are the retained head of the following pause


class SegmentPlan(NamedTuple):
    """Retained segments of one episode and the frames dropped before, between and after them."""

    segments: list
    leading: int     # frames dropped before the first motion
    middle: int      # frames dropped inside the episode
    trailing: int    # frames dropped at the end


def plan_segments(proprios, frames, fps):
    """Plan the retained segments of one episode.

    Args:
        proprios: The episode's measured proprioception streams, keyed by field name.
        frames: Number of frames in the episode.
        fps: Frame rate, which converts the `*_SECONDS` thresholds into frames.

    Returns:
        The retained segments and the dropped frame counts. An episode without sustained
        motion yields no segments.

    Raises:
        ValueError: If no proprioception stream can judge static frames.
    """
    gap = max(1, round(STATIC_GAP_SECONDS * fps))
    tail_keep, middle_keep = round(STATIC_TAIL_KEEP_SECONDS * fps), round(STATIC_MIDDLE_KEEP_SECONDS * fps)
    arrays = motion_arrays(proprios)
    if not arrays:
        raise ValueError("No proprioception stream to judge static frames")
    limit = min(frames, *(len(a) for _, a in arrays))
    onset = next_motion_onset(arrays, 1, limit)
    if onset is None:
        return SegmentPlan([], limit, 0, 0)
    segments, middle, trailing, cursor = [], 0, 0, onset
    while True:
        pause = next_static_onset(arrays, cursor, limit, gap)
        if pause is None:
            segments.append(Segment(cursor, limit, limit))
            break
        motion = next_motion_onset(arrays, static_run_end(arrays, pause, limit, gap), limit)
        boundary = limit if motion is None else motion
        end = cursor
        if pause > cursor:
            end = min(boundary, pause + (tail_keep if motion is None else middle_keep))
            segments.append(Segment(cursor, end, pause))
        if motion is None:
            trailing = limit - end
            break
        middle += boundary - end
        cursor = motion
    shortest = MIN_SEGMENT_SECONDS * fps
    kept = [s for s in segments if s.motion_end - s.start >= shortest]
    middle += sum(s.end - s.start for s in segments if s not in kept)
    return SegmentPlan(kept, onset, middle, trailing)


def rectified_intrinsics(width, height, cx, cy, fov_deg=RECTIFIED_FOV_DEG):
    """Return the 3x3 pinhole matrix with horizontal field of view `fov_deg` and principal point (cx, cy).

    Pixels are square; the focal length depends on `width` only.
    """
    f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])


def fisheye_maps(intrinsics, coefficients, width, height, fov_deg=RECTIFIED_FOV_DEG):
    """Return `cv2.remap` tables from a recorded fisheye camera to the rectified pinhole camera.

    Args:
        intrinsics: Recorded (fx, fy, cx, cy) in pixels.
        coefficients: OpenCV fisheye distortion coefficients; the first four (k1..k4) are used.
        width: Image width in pixels.
        height: Image height in pixels.
        fov_deg: Horizontal field of view of the rectified camera, in degrees.

    Returns:
        `(map1, map2, K)`: the remap tables and the rectified 3x3 intrinsic matrix.
    """
    import cv2
    fx, fy, cx, cy = map(float, intrinsics)
    k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    d = np.asarray(coefficients, np.float64)[:4].reshape(4, 1)
    target = rectified_intrinsics(width, height, cx, cy, fov_deg)
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(k, d, np.eye(3), target, (width, height), cv2.CV_16SC2)
    return map1, map2, target
