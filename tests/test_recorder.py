"""Recording of served requests to per-episode videos and step logs, and the serve options for it."""

import json

import cv2
import numpy as np
import yaml

from robot_policy_suite.serve.recorder import Recorder


def write(recorder, step, *args):
    """Record one step with fixed request metadata."""
    recorder.write(*args, step=step, request_id=7, task="pack", prompt="pack fruits")


def test_recorder_writes_model_frames_and_steps_per_episode(tmp_path):
    recorder = Recorder(tmp_path, "10.0.0.5:4242", fps=5)
    frame = np.zeros((24, 32, 3), np.uint8)
    frame[..., 0] = 255  # Pure red in RGB must stay red after BGR conversion.
    for step in range(3):
        write(recorder, step, {"ego": frame, "wrist_left": frame}, np.arange(4, dtype=np.float32),
                       np.ones((2, 3), np.float32), 1.5)
    recorder.new_episode()
    write(recorder, 0, {"ego": frame}, np.zeros(4, np.float32), np.zeros((2, 3), np.float32), 2.0)
    recorder.close()
    (session,) = tmp_path.iterdir()
    assert "10.0.0.5:4242" in session.name
    first, second = session / "episode_000", session / "episode_001"
    rows = [json.loads(line) for line in (first / "steps.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [0, 1, 2]
    assert rows[0]["prompt"] == "pack fruits" and rows[0]["actions"] == [[1, 1, 1]] * 2
    video = cv2.VideoCapture(str(first / "ego.mp4"))
    frames = []
    while True:
        ok, bgr = video.read()
        if not ok:
            break
        frames.append(bgr)
    assert len(frames) == 3 and frames[0].shape == (24, 32, 3)
    # OpenCV decodes to BGR, so red is channel 2.
    assert frames[0][..., 2].mean() > 200 and frames[0][..., 0].mean() < 50
    assert (first / "wrist_left.mp4").is_file() and (second / "ego.mp4").is_file()
    assert len((second / "steps.jsonl").read_text().splitlines()) == 1


def test_serve_record_dir_resolves(tmp_path):
    """A relative `record_dir` resolves against the deployment profile's folder; `--record-dir` is kept as given."""
    from robot_policy_suite.cli import parser
    from robot_policy_suite.deployment import serve_settings
    profile = tmp_path / "deploy.yaml"
    profile.write_text(yaml.safe_dump(dict(server=dict(record_dir="recordings"), models=dict(
        pi05=dict(checkpoint="weights/step_1")))))
    kind, result = serve_settings(parser().parse_args(["serve", "--config", str(profile), "--model", "pi05"]))
    assert kind == "rps" and result["record_dir"] == str(tmp_path / "recordings")
    _, result = serve_settings(parser().parse_args(["serve", "--checkpoint", "w", "--record-dir", str(tmp_path / "x")]))
    assert result["record_dir"] == str(tmp_path / "x")


def test_serve_defaults_to_zmq():
    from robot_policy_suite.cli import parser
    from robot_policy_suite.deployment import serve_settings
    assert serve_settings(parser().parse_args(["serve", "--checkpoint", "w"]))[1]["transport"] == "zmq"
    assert serve_settings(parser().parse_args(["serve", "--checkpoint", "w", "--transport", "openpi"]))[1]["transport"] == "openpi"


def test_recorder_encodes_off_the_request_thread(tmp_path, monkeypatch):
    import threading

    from robot_policy_suite.serve import recorder as module
    release, written = threading.Event(), []

    class SlowWriter:
        def __init__(self, path, *args):
            self.path = path

        def isOpened(self):
            return "broken" not in self.path

        def write(self, frame):
            release.wait(5)  # Encoding blocks until the test lets it finish.
            written.append((self.path, threading.current_thread().name))

        def release(self):
            pass

    # A video writer that blocks until released and records the thread it ran on.
    monkeypatch.setattr(module.cv2, "VideoWriter", SlowWriter)
    recorder = Recorder(tmp_path, "peer")
    frame = np.zeros((4, 4, 3), np.uint8)
    write(recorder, 0, {"ego": frame}, np.zeros(2, np.float32), np.zeros((1, 2), np.float32), 1.0)
    assert written == []  # write() returned while the frame was still being encoded.
    release.set()
    recorder.close()
    assert len(written) == 1 and written[0][1].startswith("rps-recorder")
    assert len((next(tmp_path.iterdir()) / "episode_000" / "steps.jsonl").read_text().splitlines()) == 1
