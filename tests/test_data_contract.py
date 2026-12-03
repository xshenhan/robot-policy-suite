"""Action chunks, dataset windows, normalization and episode selection for the anchor action schema."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robot_policy_suite.config import write_json
from robot_policy_suite.data.actions import absolute_plan, chunk, matrix_from_6d, vector
from robot_policy_suite.data.dataset import RobotDataset
from robot_policy_suite.data.manifest import create
from robot_policy_suite.data.normalize import Normalizer, compute


def test_both_arm_anchor_and_rotation_columns(episode):
    """Both arms' targets are positions relative to the anchor state plus 6D rotations, and they map back
    to the recorded absolute poses."""
    ep, _, _ = episode
    state = vector(ep["proprios"], 4)
    targets = chunk(ep, 4, 3)
    # Action x at frames 4-6 minus the state x at frame 4 (the fixture offsets actions by 0.005).
    np.testing.assert_allclose(targets[:, 0], [.005, .015, .025], atol=1e-7)
    np.testing.assert_allclose(targets[:, 10], [-.005, -.015, -.025], atol=1e-7)
    result = absolute_plan(targets, state)
    for side, start in [("left", 0), ("right", 10)]:
        np.testing.assert_allclose(result[f"{side}_ee_pos"], ep["actions"][f"{side}_ee_pos"][4:7], atol=1e-7)
        expected = np.array(ep["actions"][f"{side}_ee_rotm"][4:7]).reshape(3, 3, 3)
        np.testing.assert_allclose(matrix_from_6d(targets[:, start + 3:start + 9]), expected, atol=1e-6)
        np.testing.assert_allclose(Rotation.from_rotvec(result[f"{side}_ee_aa"]).as_matrix(), expected, atol=1e-6)
    # A chunk may not run past the last of the 12 frames.
    with pytest.raises(ValueError, match="within one episode"):
        chunk(ep, 11, 3)


def test_video_alignment_tail_stats(episode, tmp_path):
    """Frames are read at the episode's video offset, only complete windows are sampled, and
    normalization clips actions to the q01/q99 bounds."""
    _, _, cfg = episode
    manifest, stats = tmp_path / "manifest.json", tmp_path / "normalize.json"
    create(cfg, manifest, 4)
    ds = RobotDataset(manifest, 4, (16, 16))
    assert len(ds) == 9  # 12 frames with horizon 4 leave 9 complete windows.
    # The episode starts at video frame 2, whose pixels are 20; frame 8 maps to video frame 10.
    assert ds.raw(0)["images"]["ego"].mean() == pytest.approx(20, abs=2)
    assert ds.raw(8)["images"]["wrist_right"].mean() == pytest.approx(100, abs=2)
    assert ds.raw(8)["anchor"] == 8
    compute(manifest, stats, 4, max_samples=9)
    n = Normalizer(stats)
    assert n.stats["normalization"] == "q01_q99" and n.stats["clip_action"]
    x = ds.raw(8)["action"]
    # Targets inside the training bounds round-trip; others come back at the bound (constant dims at q01).
    low, high = np.asarray(n.stats["action"]["q01"]), np.asarray(n.stats["action"]["q99"])
    expected = np.where(high > low, np.clip(x, low, high), low)
    np.testing.assert_allclose(n.transform(n.transform(x, "action"), "action", inverse=True), expected, atol=1e-6)


def test_exclude_and_reject_unsynchronized_data(episode, tmp_path):
    ep, file, cfg = episode
    exclusion = tmp_path / "exclude.txt"
    exclusion.write_text(str(file) + "\n")
    cfg["data"]["exclude_files"] = [str(exclusion)]
    with pytest.raises(ValueError, match="No eligible"):
        create(cfg, tmp_path / "manifest.json", 4)
    cfg["data"]["exclude_files"] = []
    ep["actions"]["right_ee_pos"].pop()
    write_json(file, ep)
    with pytest.raises(ValueError, match="Unsynchronized"):
        create(cfg, tmp_path / "manifest.json", 4)


def test_compiled_numeric_snapshot_matches_raw(episode, tmp_path):
    ep, _, cfg = episode
    cfg['data']['compile_arrays'] = True
    manifest = tmp_path / 'manifest.json'
    create(cfg, manifest, 4)
    ds = RobotDataset(manifest, 4, (16, 16))
    for index in [0, 8]:
        actual = ds.raw(index)
        np.testing.assert_allclose(actual['state'], vector(ep['proprios'], index))
        np.testing.assert_allclose(actual['action'], chunk(ep, index, 4), atol=1e-7)
        assert actual['images']['ego'].shape == (1, 16, 16, 3)


def test_quality_selection_and_precomputed_video_rewrite(episode, tmp_path):
    """Episodes come from the passing entries of a quality report, and video paths are rewritten to the
    first target prefix that exists."""
    _, file, cfg = episode
    quality = tmp_path / 'quality.json'
    write_json(quality, dict(episodes=[dict(path=str(file), ok=True), dict(path='/excluded.json', ok=False)]))
    cfg['data'].pop('roots')
    cfg['data']['quality_report'] = str(quality)
    cfg['data']['video_path_rewrite'] = dict(source_prefix=str(tmp_path), target_prefixes=[str(tmp_path / 'absent'),str(tmp_path)])
    manifest = tmp_path / 'manifest.json'
    result = create(cfg, manifest, 4)
    assert len(result['episodes']) == 1
    assert RobotDataset(manifest, 4, (16, 16)).raw(0)['images']['ego'].shape == (1,16,16,3)
