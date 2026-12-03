"""Shared fixtures: small synthetic MiBot JSON episodes with matching camera videos."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
# Import the source tree and the vendored OpenVLA-OFT and Re3Sim ACT packages without installing them.
for path in [ROOT / "src", ROOT / "third_party/openvla_oft", ROOT / "third_party/re3sim_act"]:
    sys.path.insert(0, str(path))


@pytest.fixture
def joint_episode(tmp_path):
    """One 9-frame MiBot JSON episode under tmp_path/source, with joint, end-effector and three camera views."""
    cv2 = pytest.importorskip("cv2")
    for module in ("pyarrow", "av"):
        pytest.importorskip(module)
    from robot_policy_suite.config import write_json
    n = 9
    video = tmp_path / "camera.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (32, 32))
    for i in range(n):
        writer.write(np.full((32, 32, 3), i * 10, np.uint8))
    writer.release()
    rng = np.random.default_rng(0)
    from scipy.spatial.transform import Rotation
    ep = dict(num_frames=n, proprios={}, actions={}, observations={})
    for group in ("proprios", "actions"):
        for side in ("left", "right"):
            ep[group][f"{side}_arm_joint"] = np.cumsum(rng.normal(0, .02, (n, 6)), 0).tolist()
            ep[group][f"{side}_gripper_pos"] = rng.uniform(0, 1, (n, 1)).tolist()
            ep[group][f"{side}_ee_pos"] = np.cumsum(rng.normal(0, .01, (n, 3)), 0).tolist()
            rot = Rotation.from_rotvec(np.cumsum(rng.normal(0, .1, (n, 3)), 0)).as_matrix()
            ep[group][f"{side}_ee_rotm"] = rot.reshape(n, 9).tolist()
    for camera in ("ego", "wrist_left", "wrist_right"):
        ep["observations"][camera] = [dict(path=str(video), start=0, end=n, fps=30)]
    (tmp_path / "source").mkdir()
    write_json(tmp_path / "source/ep.json", ep)
    return tmp_path


@pytest.fixture
def episode(tmp_path):
    """One 12-frame end-effector episode (ee6d20_anchor) with three synchronized views: (episode, file, cfg)."""
    cv2 = pytest.importorskip("cv2")
    from scipy.spatial.transform import Rotation

    from robot_policy_suite.config import write_json
    n = 12
    video = tmp_path / "camera.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (32, 32))
    assert writer.isOpened()
    # Two extra leading video frames, so the episode starts at video frame 2; frame i has pixel value 10 * i.
    for i in range(n + 2):
        writer.write(np.full((32, 32, 3), i * 10, np.uint8))
    writer.release()
    ep = dict(num_frames=n, actions={}, proprios={}, observations={})
    for side, sign in [("left", 1), ("right", -1)]:
        for group, offset in [("proprios", 0), ("actions", .005)]:
            ep[group][f"{side}_ee_pos"] = [[sign * (i * .01 + offset), .1, .2] for i in range(n)]
            ep[group][f"{side}_ee_rotm"] = [Rotation.from_euler("xyz", [.2, sign * .3, i * .1]).as_matrix().reshape(9).tolist() for i in range(n)]
            ep[group][f"{side}_gripper_pos"] = [[i / n] for i in range(n)]
    for camera in ("ego", "wrist_left", "wrist_right"):
        ep["observations"][camera] = [dict(path=str(video), start=2, end=n + 2, fps=30)]
    source = tmp_path / "source"
    source.mkdir()
    file = source / "ep.json"
    write_json(file, ep)
    cfg = dict(task="test", prompt="pack banana banana", data=dict(
        roots=[str(source)], action_schema="ee6d20_anchor", fps=30, cameras=list(ep["observations"])))
    return ep, file, cfg
