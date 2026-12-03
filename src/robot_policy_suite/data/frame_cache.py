"""Optional cache of pre-decoded training frames for the RPS training loop (advanced).

Random-access video decoding can starve the GPU when many short videos feed a small
model. `build` decodes every referenced video once, applying exactly the dataset's own
transform (OpenCV resize, then BGR -> RGB), and writes one memory-mappable uint8 RGB
array `[frames, H, W, 3]` per video and image size, keyed by the video path, file size
and modification time. Set `data.frame_cache` to the cache root before `rps prepare`
(the manifest records it); the cache itself can be built at any time before training:

    python -m robot_policy_suite.data.frame_cache --manifest PREPARED/manifest.json

`RobotDataset` reads frames from the cache when a video has been cached.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def key(video, size):
    """Return the cache file name of `video` decoded at `size` (height, width).

    The key hashes the resolved path, file size and modification time, so a replaced video
    is decoded again.
    """
    stat = Path(video).stat()
    digest = hashlib.sha256(f"{Path(video).resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:24]
    return f"{digest}_{size[0]}x{size[1]}.npy"


def decode(video, size):
    """Decode every frame of `video`, resized to `size` (height, width), as uint8 RGB `[T, H, W, 3]`."""
    import cv2
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(image, tuple(size)[::-1]), cv2.COLOR_BGR2RGB))
    capture.release()
    if not frames:
        raise OSError(f"Cannot decode {video}; repair or replace the video before building the frame cache")
    return np.stack(frames)


def build_one(video, size, output):
    """Cache one video; return its cache path and frame count, or "cached" if it already existed."""
    target = Path(output) / key(video, size)
    if target.exists():
        return str(target), "cached"
    frames = decode(video, size)
    np.save(target, frames, allow_pickle=False)
    return str(target), len(frames)


def build(manifest, size, output, workers=8):
    """Decode every video referenced by `manifest` into the cache at `output`.

    Args:
        manifest: Path of a prepared `manifest.json`.
        size: Image size (height, width), as `data.image_size`.
        output: Cache root directory; created if missing.
        workers: Number of decoding processes.
    """
    from robot_policy_suite.data.dataset import RobotDataset

    dataset = RobotDataset(manifest, 1, size)
    videos = set()
    for row in dataset.rows:
        observations = (row if "observations" in row else dataset.episode(row))["observations"]
        for camera in dataset.cameras:
            for view in observations[camera]:
                path = str(Path(view["path"]).resolve())
                videos.add(path)
    Path(output).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(build_one, sorted(videos), [size] * len(videos), [output] * len(videos)))
    print(json.dumps(dict(videos=len(videos), size=list(size), output=str(output),
                          built=sum(1 for _, n in results if n != "cached"))))


class FrameCache:
    """Read-only access to cached frames of one image size, memory-mapping each video lazily."""

    def __init__(self, root, size):
        self.root, self.size, self._arrays = Path(root), tuple(size), {}

    def frame(self, video, index):
        """Return a copy of frame `index` of `video`, or None if the video is not cached."""
        if video not in self._arrays:
            path = self.root / key(video, self.size)
            self._arrays[video] = np.load(path, mmap_mode="r", allow_pickle=False) if path.is_file() else None
        array = self._arrays[video]
        return None if array is None else np.array(array[index], copy=True)


def main(argv=None):
    """Command line: build the cache for a prepared manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--size", nargs=2, type=int, metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--output")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    selection = json.loads(Path(args.manifest).read_text()).get("selection", {})
    size = args.size or selection.get("image_size")
    output = args.output or selection.get("frame_cache")
    if not size:
        parser.error("Pass --size HEIGHT WIDTH or set data.image_size and rerun rps prepare")
    if not output:
        parser.error("Pass --output or set data.frame_cache and rerun rps prepare")
    build(args.manifest, size, output, args.workers)


if __name__ == "__main__":
    main()
