"""Trimming idle time from episodes, fisheye rectification maps, and source runs in ARX rosbags."""

import numpy as np
import pytest

from robot_policy_suite.data import cleaning


def episode(still_head=40, move=60, pause=0, move2=0, still_tail=30, seed=0):
    """Right-arm ee position and joints: still, linear motion, optional long pause and second motion, still."""
    rng = np.random.default_rng(seed)
    pieces, x = [], 0.0
    for kind, n in (("still", still_head), ("move", move), ("still", pause), ("move", move2), ("still", still_tail)):
        for _ in range(n):
            x += 0.004 if kind == "move" else 0.0
            pieces.append(x)
    x = np.asarray(pieces)
    pos = np.stack([x, np.zeros_like(x), np.zeros_like(x)], 1) + rng.normal(0, 2e-4, (len(x), 3))
    rot = np.tile(np.eye(3).reshape(9), (len(x), 1))
    return {"right_ee_pos": pos.tolist(), "right_ee_rotm": rot.tolist(), "right_gripper_pos": np.zeros((len(x), 1)).tolist(),
            "right_arm_joint": np.stack([x] * 6, 1).tolist(), "waist_pos": np.zeros((len(x), 1)).tolist()}


def test_trims_leading_and_tail():
    proprios = episode(still_head=40, move=60, still_tail=80)
    plan = cleaning.plan_segments(proprios, 180, 30)
    assert len(plan.segments) == 1
    seg = plan.segments[0]
    assert 38 <= seg.start <= 41                       # The leading pause is dropped up to motion onset.
    assert seg.motion_end in range(98, 102)
    assert seg.end - seg.motion_end == 45              # 1.5 s of the trailing pause is kept (30 FPS).
    assert plan.leading == seg.start and plan.trailing == 180 - seg.end


def test_long_interior_pause_splits():
    proprios = episode(still_head=10, move=40, pause=90, move2=40, still_tail=10)
    plan = cleaning.plan_segments(proprios, 190, 30)
    assert len(plan.segments) == 2
    first, second = plan.segments
    assert first.end - first.motion_end == 30          # 1.0 s of the interior pause is kept.
    assert plan.middle > 0 and second.start >= 138


def test_no_motion_yields_nothing():
    proprios = episode(still_head=100, move=0, still_tail=0)
    assert cleaning.plan_segments(proprios, 100, 30).segments == []


def test_fisheye_maps_keep_principal_point():
    pytest.importorskip("cv2")
    map1, map2, target = cleaning.fisheye_maps([418.4, 418.3, 488.1, 359.2], [-0.19, 0.016, 0.002, -0.001], 960, 720)
    assert map1.shape[:2] == (720, 960)
    assert target[0, 2] == pytest.approx(488.1) and target[1, 2] == pytest.approx(359.2)
    # The rectified pinhole camera has a 105-degree horizontal field of view.
    assert target[0, 0] == pytest.approx(960 / (2 * np.tan(np.radians(105) / 2)))
    # The principal point maps onto itself.
    x, y = map1[359, 488]
    assert abs(x - 488) <= 1 and abs(y - 359) <= 1


class _Source:
    """Stand-in for a ROS string message on the active-source topic."""

    def __init__(self, data):
        self.data = data


def test_source_runs_split_at_activate_source_changes():
    """Frames are grouped into runs wherever the active control source (teleop or inference) changes."""
    from robot_policy_suite.data.arx_rosbag import bag_time, source_runs
    # Ten frames at 30 FPS; labels arrive at 0.05 s, 0.15 s and 0.25 s.
    clock = np.arange(10) / 30.0
    messages = [(0.05, _Source("src_teleop")), (0.15, _Source("src_infer")), (0.25, _Source("src_teleop"))]
    # Frames before the first label belong to the first labelled source.
    assert source_runs(clock, messages) == [(0, "src_teleop", 0, 5), (1, "src_infer", 5, 8), (2, "src_teleop", 8, 10)]
    assert source_runs(clock, []) == [(0, "src_teleop", 0, 10)]
    # The recording time is parsed from the rosbag directory name.
    assert bag_time("rosbag2_2026-11-17_11_22_45_ac-25") == "2026-11-17_11_22_45"
