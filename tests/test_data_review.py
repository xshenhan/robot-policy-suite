"""Data preparation and loading: compiled arrays, episode selection, frame caches, path checks and decode errors."""

import json

import numpy as np
import pytest

from robot_policy_suite.config import write_json
from robot_policy_suite.data import actions, prepared, xr1
from robot_policy_suite.data.dataset import RobotDataset
from robot_policy_suite.data.export import lerobot
from robot_policy_suite.data.frame_cache import key
from robot_policy_suite.data.manifest import create


def test_openpi_jax_accepts_end_effector_only_episodes(episode, tmp_path):
    from robot_policy_suite.data.openpi import OpenPIDataset, chunk_statistics

    ep, path, cfg = episode
    # An extra action stream that the anchor schema ignores.
    ep["actions"]["base_vel"] = [[1., 0., 0.]] * ep["num_frames"]
    write_json(path, ep)
    cfg["policy"] = dict(name="pi0", engine="openpi_jax", horizon=4)
    output = prepared.prepare(cfg, tmp_path / "prepared")
    manifest = output / "manifest.json"
    array = np.load(json.loads(manifest.read_text())["episodes"][0]["array_path"])
    assert array.shape == (ep["num_frames"], 112)
    assert not array[:, xr1.STATE].any()
    sample = OpenPIDataset(manifest, actions.SCHEMA, 4, (16, 16))[10]
    np.testing.assert_allclose(sample["observation.state"], actions.vector(ep["proprios"], 10))
    # Past the last frame (11), the chunk repeats the final action.
    np.testing.assert_allclose(sample["action"], actions.sequence(ep["actions"])[[10, 11, 11, 11]])
    states, _ = next(chunk_statistics(array, actions.SCHEMA, 4))
    np.testing.assert_allclose(states[10], sample["observation.state"])


def test_expected_episodes_counts_only_selected_episodes(episode, tmp_path):
    ep, path, cfg = episode
    excluded = path.with_name("held-out.json")
    write_json(excluded, ep)
    listing = tmp_path / "holdout.txt"
    listing.write_text(f"{excluded}\n")
    write_json(path.with_name("summary.json"), {"episodes": 2})
    cfg["data"].update(expected_episodes=1, exclude_files=[str(listing)])
    manifest = create(cfg, tmp_path / "manifest.json", 4)
    assert [row["path"] for row in manifest["episodes"]] == [str(path)]


def test_export_video_worker_reads_the_same_frame_cache(episode, tmp_path, monkeypatch):
    """The LeRobot video export worker reads frames from the same cache as the training dataset."""
    ep, _, cfg = episode
    cache = tmp_path / "cache"
    cache.mkdir()
    view = ep["observations"]["ego"][0]
    size = (16, 16)
    # Cached frames hold a value (233) that the source video never contains.
    frames = np.full((view["end"], *size, 3), 233, dtype=np.uint8)
    np.save(cache / key(view["path"], size), frames)
    cfg["data"]["frame_cache"] = str(cache)
    manifest = tmp_path / "manifest.json"
    create(cfg, manifest, 4)
    dataset = RobotDataset(manifest, 4, size)

    def verify_cached_frame(reader, episode, camera, count, path, fps):
        result = reader.read_image(episode, camera, 0)
        np.testing.assert_array_equal(result, frames[view["start"]])
        np.testing.assert_array_equal(result, dataset.read_image(episode, camera, 0))

    monkeypatch.setattr(lerobot, "write_video", verify_cached_frame)
    lerobot.write_video_job(ep, "ego", ep["num_frames"], tmp_path / "out.mp4", 30, size, str(cache), manifest)


def test_rectification_error_names_the_controller_setting(episode, tmp_path):
    _, _, cfg = episode
    cfg["data"]["rectify"] = True
    with pytest.raises(ValueError, match="same camera transform.*data.client_distortion_mode: calibrated_fisheye"):
        create(cfg, tmp_path / "manifest.json", 4)


def test_openpi_pytorch_exports_short_episodes_and_honors_min_frames(episode, tmp_path, capsys):
    pytest.importorskip("pyarrow")
    pytest.importorskip("av")
    ep, path, cfg = episode
    cfg.update(policy=dict(name="pi05", engine="openpi_pytorch", horizon=30))
    cfg["data"].update(image_size=[16, 16], min_frames=12)
    shorter = dict(ep, num_frames=11)
    write_json(path.with_name("shorter.json"), shorter)
    output = prepared.prepare(cfg, tmp_path / "prepared")
    manifest = json.loads((output / "manifest.json").read_text())
    assert [row["num_frames"] for row in manifest["episodes"]] == [12]
    assert "Dropped 1 episodes below the minimum of 12 frames" in capsys.readouterr().out
    assert len(list((output / "lerobot/data").rglob("*.parquet"))) == 1
    assert lerobot.export(cfg, output / "manifest.json", output / "lerobot") == output / "lerobot"


@pytest.mark.parametrize(("key", "label"), [
    ("roots", r"data.roots\[1\]"),
    ("exclude_files", r"data.exclude_files\[1\]"),
    ("source_manifest", "data.source_manifest"),
    ("quality_report", "data.quality_report"),
])
def test_preparation_validates_unexpanded_paths(episode, tmp_path, key, label):
    """An unexpanded variable in any data path fails before the output folder is created."""
    _, _, cfg = episode
    cfg["data"][key] = ["missing", "${UNSET_DATA}"] if key in {"roots", "exclude_files"} else "${UNSET_DATA}"
    output = tmp_path / "not-created/manifest.json"
    with pytest.raises(ValueError, match=rf"{label}.*set the environment variable UNSET_DATA"):
        create(cfg, output, 4)
    assert not output.parent.exists()


@pytest.mark.parametrize("schema", ["ee_abs", "ee_rel", "ee_delta"])
def test_end_effector_spaces_compile_without_arm_joints(episode, tmp_path, schema):
    """Episodes without arm joints compile with NaN joint columns for end-effector spaces and are rejected
    for joint spaces."""
    _, _, cfg = episode
    cfg["data"]["action_schema"] = schema
    manifest = tmp_path / "prepared/manifest.json"
    result = create(cfg, manifest, 4)
    array = np.load(result["episodes"][0]["array_path"])
    assert np.isnan(array[:, :14]).all()
    sample = RobotDataset(manifest, 4).raw(0, images=False)
    assert np.isfinite(sample["action"]).all()
    assert np.isfinite(sample["state"]).all()
    cfg["data"]["action_schema"] = "joint_abs"
    with pytest.raises(ValueError, match=r"proprios.left_arm_joint.*supply six arm joints"):
        create(cfg, tmp_path / "joint/manifest.json", 4)


def test_frame_cache_builds_from_rewritten_manifest_paths(episode, tmp_path):
    from robot_policy_suite.data.frame_cache import build

    ep, path, cfg = episode
    video = tmp_path / "camera.avi"
    original = tmp_path / "original"
    for views in ep["observations"].values():
        views[0]["path"] = str(original / video.name)
    write_json(path, ep)
    cfg["data"]["video_path_rewrite"] = dict(source_prefix=str(original), target_prefixes=[str(tmp_path)])
    manifest = tmp_path / "manifest.json"
    create(cfg, manifest, 4)
    output = tmp_path / "frames"
    build(manifest, (16, 16), output, workers=1)
    frames = np.load(output / key(video, (16, 16)))
    assert len(frames) == ep["observations"]["ego"][0]["end"]


def test_directory_scan_skips_converter_reports(episode, tmp_path):
    _, path, cfg = episode
    write_json(path.with_name("report.json"), {"num_frames": 12})
    write_json(path.with_name("conversion.json"), {"num_frames": 12})
    manifest = tmp_path / "manifest.json"
    assert len(create(cfg, manifest, 4)["episodes"]) == 1


def test_manifest_names_conflicting_episode_sources(episode, tmp_path):
    _, _, cfg = episode
    cfg["data"].update(quality_report="report.json", source_manifest="source.json")
    with pytest.raises(ValueError, match=r"exactly one.*data\.quality_report, data\.source_manifest, data\.roots"):
        create(cfg, tmp_path / "manifest.json", 4)


def test_frame_cache_manifest_defaults(episode, tmp_path, monkeypatch):
    """Given only a manifest, the frame-cache CLI takes the image size and cache folder from it and uses
    8 workers."""
    from robot_policy_suite.data import frame_cache

    ep, _, cfg = episode
    manifest = tmp_path / "prepared dataset" / "manifest.json"
    cache = tmp_path / "frame cache"
    cfg["data"].update(image_size=[16, 24], frame_cache=str(cache))
    create(cfg, manifest, 4)
    calls = []
    monkeypatch.setattr(frame_cache, "build", lambda *args: calls.append(args))
    frame_cache.main(["--manifest", str(manifest)])
    assert calls == [(str(manifest), [16, 24], str(cache), 8)]


def test_decode_error_reports_absolute_frame_and_segment(tmp_path, monkeypatch):
    import cv2

    from robot_policy_suite.data.dataset import FrameReader

    class UnreadableVideo:
        position = 0

        def get(self, prop):
            return self.position

        def set(self, prop, frame):
            assert (prop, frame) == (cv2.CAP_PROP_POS_FRAMES, 23)
            self.position = frame
            return True

        def read(self):
            return False, None

    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: UnreadableVideo())
    # Episode frame 8 is the fourth frame of the second segment (the first has five), i.e. video frame 23.
    video = tmp_path / "wrist.avi"
    episode = dict(observations={"wrist_left": [
        dict(path="first.avi", start=2, end=7),
        dict(path=str(video), start=20, end=30),
    ]})
    with pytest.raises(OSError, match=r"frame 23.*wrist_left.*wrist.avi.*\[20, 30\).*check the video and annotation endpoints"):
        FrameReader((16, 16), None, None).read_image(episode, "wrist_left", 8)


