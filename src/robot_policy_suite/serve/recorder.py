"""Request recording: exact states, prompts, prefixes and actions, and lossy videos of the model inputs.

Each client connection (openpi) or ZMQ session writes to its own directory, and a restarted step
count begins a new episode:

    <record_dir>/<YYYYmmdd_HHMMSS>_<peer>_<n>/episode_000/<camera>.mp4
    <record_dir>/<YYYYmmdd_HHMMSS>_<peer>_<n>/episode_000/steps.jsonl

Each inference request adds one video frame per camera and one row to steps.jsonl. A row's
`actions` field holds the final plan in the model's action space, with the committed prefix
restored; `prefix` holds the conditioning input in the same action space, or null when no
prefix was supplied.

Encoding and file writes run on one background thread per recorder, in request order. Each
recorder allows 32 pending operations (`Recorder.pending_limit`), including the one in progress;
submissions block while it is full. The recorded `inference_ms` excludes that wait. `close`
drains pending work.
"""
from __future__ import annotations

import itertools
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

_COUNTER = itertools.count()


def _plain(value):
    """Convert NumPy values (also inside dicts) to JSON-serializable Python values."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


class Recorder:
    """Write one connection's or session's model inputs and plans under `<root>/<time>_<peer>_<n>/`.

    Args:
        root: Recording directory (`--record-dir`).
        peer: Label of the client in the directory name.
        fps: Nominal playback rate of the videos; None uses the class default.
    """

    pending_limit = 32  # Queued requests (one set of frames each) before `write` waits for the disk.
    fps = 10.0  # Nominal playback rate of the videos, in frames per second.

    def __init__(self, root, peer="client", fps=None):
        self.root = Path(root) / f"{time.strftime('%Y%m%d_%H%M%S')}_{peer}_{next(_COUNTER)}"
        self.fps = float(fps or self.fps)
        self.episode = -1
        self.writers, self.steps = {}, None
        self._worker = None
        self._pending = threading.BoundedSemaphore(self.pending_limit)

    def new_episode(self):
        """Queue the start of the next `episode_<n>` directory after pending writes."""
        self._submit(self._new_episode)

    def write(self, images, state, actions, inference_ms, *, step=None, request_id=None, task=None, prompt=None,
              prefix=None):
        """Queue one request for writing.

        `images` maps each camera to the RGB array the model received, and `inference_ms` is the
        request's inference time in milliseconds. The arrays are written later, so the caller must
        not modify them afterwards.
        """
        row = dict(time=time.time(), request_id=request_id, step=step, task_id=task,
                   prompt=prompt, state=state, actions=actions, prefix=prefix, inference_ms=inference_ms)
        self._submit(self._write, dict(images), row)

    def close(self):
        """Write everything queued, then close the episode's files."""
        if self._worker is not None:
            self._worker.shutdown(wait=True)
            self._worker = None
        self._close()

    def _submit(self, fn, *args):
        # Acquire before submitting, so that a full queue blocks the caller (back-pressure).
        self._pending.acquire()
        try:
            if self._worker is None:
                self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rps-recorder")
            self._worker.submit(self._run, fn, *args)
        except BaseException:
            self._pending.release()
            raise

    def _run(self, fn, *args):
        try:
            fn(*args)
        finally:
            self._pending.release()

    def _new_episode(self):
        self._close()
        self.episode += 1
        self.directory = self.root / f"episode_{self.episode:03d}"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.steps = (self.directory / "steps.jsonl").open("a")

    def _write(self, images, row):
        if self.steps is None:
            self._new_episode()
        for camera, rgb in images.items():
            frame = np.ascontiguousarray(rgb[..., ::-1])  # VideoWriter expects BGR.
            writer = self.writers.get(camera)
            if writer is None:
                height, width = frame.shape[:2]
                filename = f"{camera}.mp4"
                writer = cv2.VideoWriter(str(self.directory / filename),
                                         cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height))
                if not writer.isOpened():
                    writer.release()
                    raise RuntimeError(f"Cannot open video writer for {camera}")
                self.writers[camera] = writer
            writer.write(frame)
        self.steps.write(json.dumps(_plain(row)) + "\n")
        self.steps.flush()

    def _close(self):
        with ExitStack() as files:
            if self.steps is not None:
                files.callback(self.steps.close)
                self.steps = None
            for writer in self.writers.values():
                files.callback(writer.release)
            self.writers.clear()
