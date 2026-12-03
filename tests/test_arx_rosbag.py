"""ARX rosbag conversion: camera synchronization, source filtering, fractional frame rates and short runs."""
import json
from types import SimpleNamespace

import pytest

from robot_policy_suite.data import arx_rosbag


def fake_video(images, path, fps, **kwargs):
    """Stand in for video encoding by creating an empty file at `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def test_keep_static_drops_out_of_sync_edge_frames(tmp_path, monkeypatch):
    """Edge frames that not every stream covers are dropped and counted, and the clip offset records the
    first kept frame."""
    bag = tmp_path / "bag"
    bag.mkdir()
    (bag / "episode.mcap").touch()
    # Only the ego camera covers the start and end of the recording.
    head = [0., .1, .2, .3, .4, .5, .6]
    covered = head[2:5]

    def messages(times):
        return [(t, SimpleNamespace(data=b"image")) for t in times]

    streams = {topic: messages(head if camera == "ego" else covered)
               for camera, topic in arx_rosbag.CAMERAS.items()}
    streams[arx_rosbag.STATUS] = messages(covered)
    streams[arx_rosbag.SOURCE] = [(0., SimpleNamespace(data="src_teleop"))]
    monkeypatch.setattr(arx_rosbag, "read_bag", lambda _path: streams)
    monkeypatch.setattr(arx_rosbag, "arm_fields", lambda msg, measured: {"position": [0.]})
    monkeypatch.setattr(arx_rosbag, "encode_video", fake_video)
    output = tmp_path / "converted"
    report = arx_rosbag.convert(bag, output, "task", "prompt", 10, trim_static=False, rectify=False)
    assert report["frames"] == 3 and report["dropped_sync_frames"] == 3
    converted = json.loads(next((output / "data").iterdir()).read_text())
    assert converted["meta"]["clip_offset"] == 2
    assert not converted["meta"]["static_trimmed"]
    assert converted["meta"]["max_match_skew_s"]["status"] == 0


@pytest.mark.parametrize("include_selected", [False, True])
def test_converter_reports_source_filtered_bags(tmp_path, monkeypatch, include_selected):
    """Bags of an unselected source are reported with their skipped frames and produce no videos; with no
    episode converted at all, the command exits with an error."""
    from concurrent.futures import ThreadPoolExecutor

    root = tmp_path / "recordings"
    labels = {"filtered": "src_policy"}
    if include_selected:
        labels["selected"] = "src_teleop"
    for name in labels:
        bag = root / name
        bag.mkdir(parents=True)
        (bag / "episode.mcap").touch()

    # Each bag carries the source label given for its folder name.
    def read_bag(path):
        messages = [(i / 10, SimpleNamespace(data=b"image")) for i in range(5)]
        streams = {topic: messages for topic in (*arx_rosbag.CAMERAS.values(), arx_rosbag.STATUS)}
        streams[arx_rosbag.SOURCE] = [(0., SimpleNamespace(data=labels[path.parent.name]))]
        return streams

    # Threads instead of processes keep the monkeypatched readers in effect.
    monkeypatch.setattr(arx_rosbag, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(arx_rosbag, "read_bag", read_bag)
    monkeypatch.setattr(arx_rosbag, "arm_fields", lambda msg, measured: {"position": [0.]})
    monkeypatch.setattr(arx_rosbag, "encode_video", fake_video)
    output = tmp_path / "converted"
    args = ["--input", str(root), "--output", str(output), "--task", "task", "--prompt", "prompt",
            "--keep-static", "--keep-fisheye", "--fps", "10"]
    if include_selected:
        arx_rosbag.main(args)
    else:
        with pytest.raises(SystemExit, match="No episodes converted"):
            arx_rosbag.main(args)
    summary = json.loads((output / "conversion.json").read_text())
    assert summary["failures"] == []
    assert summary["episodes"] == int(include_selected)
    filtered = summary["results"][0]
    assert filtered["name"] == "filtered"
    assert filtered["episodes"] == []
    assert filtered["skipped_sources"] == [dict(segment=0, source="src_policy", frames=4)]
    assert not (output / "videos/filtered").exists()


def test_fractional_fps_reaches_trimming_encoding_and_metadata(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    fps = 29.97
    bag = tmp_path / "recordings" / "bag"
    bag.mkdir(parents=True)
    (bag / "episode.mcap").touch()
    messages = [(i / fps, SimpleNamespace(data=b"image")) for i in range(5)]
    streams = {topic: messages for topic in (*arx_rosbag.CAMERAS.values(), arx_rosbag.STATUS)}
    streams[arx_rosbag.SOURCE] = [(0., SimpleNamespace(data="src_teleop"))]
    monkeypatch.setattr(arx_rosbag, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(arx_rosbag, "read_bag", lambda _: streams)
    monkeypatch.setattr(arx_rosbag, "arm_fields", lambda msg, measured: {"position": [0.]})
    # Record the frame rate that reaches static trimming and video encoding.
    trimmed, encoded = [], []

    def plan(proprios, frames, rate):
        trimmed.append(rate)
        return SimpleNamespace(segments=[SimpleNamespace(start=0, end=frames)], leading=0, middle=0, trailing=0)

    def encode(images, path, rate, **kwargs):
        encoded.append(rate)
        fake_video(images, path, rate, **kwargs)

    monkeypatch.setattr(arx_rosbag.cleaning, "plan_segments", plan)
    monkeypatch.setattr(arx_rosbag, "encode_video", encode)
    output = tmp_path / "converted"
    arx_rosbag.main(["--input", str(bag.parent), "--output", str(output), "--task", "task", "--prompt", "prompt",
                     "--keep-fisheye", "--fps", str(fps)])
    summary = json.loads((output / "conversion.json").read_text())
    annotation = json.loads(next((output / "data").iterdir()).read_text())
    assert trimmed == [fps]
    assert encoded == [fps] * len(arx_rosbag.CAMERAS)
    assert summary["fps"] == fps
    assert {views[0]["fps"] for views in annotation["observations"].values()} == {fps}


@pytest.mark.parametrize("with_long_run", [False, True])
def test_keep_static_reports_one_frame_source_run(tmp_path, monkeypatch, with_long_run):
    """A one-frame teleop run before the source switches is reported as dropped, not converted."""
    bag = tmp_path / "bag"
    bag.mkdir()
    (bag / "episode.mcap").touch()
    messages = [(i / 10, SimpleNamespace(data=b"image")) for i in range(5 if with_long_run else 2)]
    streams = {topic: messages for topic in (*arx_rosbag.CAMERAS.values(), arx_rosbag.STATUS)}
    streams[arx_rosbag.SOURCE] = [(0., SimpleNamespace(data="src_teleop")),
                                 (.1, SimpleNamespace(data="src_policy"))]
    monkeypatch.setattr(arx_rosbag, "read_bag", lambda _: streams)
    monkeypatch.setattr(arx_rosbag, "arm_fields", lambda msg, measured: {"position": [0.]})
    monkeypatch.setattr(arx_rosbag, "encode_video", fake_video)
    report = arx_rosbag.convert(bag, tmp_path / "converted", "task", "prompt", 10,
                               trim_static=False, rectify=False, sources=("src_teleop", "src_policy"))
    assert report["dropped_short_runs"] == [dict(segment=0, source="src_teleop", frames=1)]
    assert len(report["episodes"]) == int(with_long_run)


