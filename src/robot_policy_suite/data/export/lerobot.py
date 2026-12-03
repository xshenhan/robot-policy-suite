"""Write LeRobot v2.1 datasets from a prepared manifest: the shared writer and the canonical export.

The canonical export (`export`) holds, per frame, the absolute measured end-effector state and
the absolute commanded target as ee20 vectors (`data.geometry`; rotation 6D is the first two
matrix columns), one H.264 video per camera at `data.image_size`, and each episode's
instruction as its task. The trainer applies the `ee6d20_anchor` relative transform itself. OpenPI
PyTorch trains on it; WALL and LingBot convert it (`export.wall_lingbot`). GR00T writes its own
variant with the same writer (`export.groot`).

    data/chunk-XXX/episode_XXXXXX.parquet          observation.state, action, timestamp, indices
    videos/chunk-XXX/observation.images.<camera>/episode_XXXXXX.mp4
    meta/info.json, meta/episodes.jsonl, meta/tasks.jsonl
    RPS_EXPORT.json                                export settings

`meta/info.json` records `data.robot_type` (default `mibot_dual_arm`); none of the readers that
RPS uses selects on it. An existing output is reused only when its recorded contract (the
export settings) matches.
"""
from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot_policy_suite.config import write_json

EXPORT_VERSION = 2  # recorded in the contract; bump when the layout changes
ROBOT_TYPE = "mibot_dual_arm"  # meta/info.json robot_type unless data.robot_type is set
CHUNK = 1000  # episodes per data/videos chunk directory
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
INDEX_KEYS = ("timestamp", "frame_index", "episode_index", "index", "task_index")  # per-frame index columns


def robot_type(cfg):
    """Return the `robot_type` recorded in `meta/info.json`."""
    return cfg["data"].get("robot_type", ROBOT_TYPE)


def write_video(ds, ep, camera, count, path, fps):
    """Encode the first `count` frames of an episode's `camera` as H.264 (yuv420p) at `path`.

    Args:
        ds: Frame source with `image_size` and `read_image` (`RobotDataset` or `FrameReader`).
        ep: Episode or manifest row holding `observations`.
        camera: Camera name.
        count: Number of frames.
        path: Output video path.
        fps: Frame rate.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = ds.image_size
    from fractions import Fraction

    import av
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=Fraction(str(fps)))
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"crf": "18", "preset": "fast", "threads": "1"}
        for index in range(count):
            frame = av.VideoFrame.from_ndarray(ds.read_image(ep, camera, index), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def write_video_job(ep, camera, count, path, fps, size, cache_root, manifest):
    """One camera of one episode, decoded and resized exactly as the RPS training loop reads it."""
    from robot_policy_suite.data.dataset import FrameReader

    write_video(FrameReader(size, cache_root, manifest), ep, camera, count, path, fps)


def video_path(output, chunk, camera, episode):
    """Return the video path of one camera of one episode in a LeRobot v2.1 layout."""
    return output / VIDEO_PATH.format(episode_chunk=chunk, video_key=f"observation.images.{camera}",
                                    episode_index=episode)


def features(width, cameras, image_size, names=("state", "action")):
    """Return the `meta/info.json` features: state/action vectors, one video per camera, index columns."""
    result = {"observation.state": dict(dtype="float32", shape=[width], names=[names[0]]),
              "action": dict(dtype="float32", shape=[width], names=[names[1]])}
    for camera in cameras:
        result[f"observation.images.{camera}"] = dict(dtype="video", shape=[*image_size, 3],
                                                      names=["height", "width", "channels"])
    for key in INDEX_KEYS:
        result[key] = dict(dtype="float32" if key == "timestamp" else "int64", shape=[1], names=None)
    return result


def info(cfg, episodes, frames, tasks, fps, features):
    """Return the `meta/info.json` of a LeRobot v2.1 dataset."""
    return dict(codebase_version="v2.1", robot_type=robot_type(cfg), total_episodes=episodes, total_frames=frames,
                total_tasks=tasks, fps=fps, chunks_size=CHUNK, data_path=DATA_PATH, video_path=VIDEO_PATH,
                features=features, splits={"train": f"0:{episodes}"})


def write_jsonl(path, rows):
    """Write `rows` as JSON lines."""
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def check_manifest(ds):
    """Check that the dataset's image size can be encoded (H.264 yuv420p needs even dimensions)."""
    if any(size % 2 for size in ds.image_size):
        raise ValueError("H264 yuv420p requires even image dimensions (data.image_size)")


def contract(cfg, manifest, ds, **fields):
    """Return the export settings an existing output must match to be reused."""
    result = dict(version=EXPORT_VERSION, manifest=str(Path(manifest).resolve()), image_size=list(ds.image_size),
                  **fields, action_schema=cfg["data"]["action_schema"], cameras=ds.cameras)
    if robot_type(cfg) != ROBOT_TYPE:
        result["robot_type"] = robot_type(cfg)
    return result


def timestamps(count, fps):
    """Return the float32 timestamps in seconds of `count` frames at `fps`."""
    import pyarrow as pa

    return pa.array(np.arange(count) / fps, type=pa.float32())


def write(cfg, manifest, output, ds, contract, vectors, width, note, finish=None):
    """Write a LeRobot v2.1 dataset of `ds` to `output` and return the output path.

    An existing `output` is reused only if its recorded contract equals `contract`.

    Args:
        cfg: Resolved experiment config.
        manifest: Path of the prepared manifest that `ds` reads.
        output: Output directory.
        ds: `RobotDataset` of `manifest`.
        contract: Export settings recorded in `RPS_EXPORT.json`.
        vectors: `vectors(row)` returns one episode's `(state [N, width], action [N, width],
            episode or None)`.
        width: Width of the state and action vectors.
        note: Free-text note recorded in `RPS_EXPORT.json`.
        finish: Optional `finish(output)` that adds files before the export marker is written.

    Raises:
        FileExistsError: If `output` exists with a different or missing contract.
        ValueError: If segments of one original episode have different prompts.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    output = Path(output).resolve()
    marker = output / "RPS_EXPORT.json"
    if output.exists():
        if not marker.is_file() or json.loads(marker.read_text()).get("contract") != contract:
            raise FileExistsError("Output already exists; use a new output directory")
        return output
    m = ds.manifest
    pool = ProcessPoolExecutor(max_workers=cfg["data"].get("export_workers", 1),
                               mp_context=multiprocessing.get_context("spawn"))
    pending = []
    try:
        tasks, episodes, offsets = {}, [], 0
        source_prompts = {}
        for i, row in enumerate(ds.rows):
            n = row["num_frames"]
            state, action, ep = vectors(row)
            prompt = row.get("prompt", m["prompt"])
            group = row.get("source_episode", row["path"])
            if group in source_prompts and source_prompts[group] != prompt:
                raise ValueError("Segments from the same original episode have different prompts")
            source_prompts[group] = prompt
            task = tasks.setdefault(prompt, len(tasks))
            table = pa.table({"observation.state": pa.array(state.tolist(), type=pa.list_(pa.float32(), width)),
                              "action": pa.array(action.tolist(), type=pa.list_(pa.float32(), width)),
                              "timestamp": timestamps(n, m["fps"]),
                              "frame_index": list(range(n)), "episode_index": [i] * n,
                              "index": list(range(offsets, offsets + n)), "task_index": [task] * n})
            chunk = i // CHUNK
            path = output / DATA_PATH.format(episode_chunk=chunk, episode_index=i)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, path)
            observations = row if row.get("observations") else ep
            for camera in ds.cameras:
                pending.append(pool.submit(write_video_job, observations, camera, n, video_path(output, chunk, camera, i),
                                           m["fps"], ds.image_size, ds.frame_cache_root, manifest))
            episodes.append(dict(episode_index=i, length=n, tasks=[prompt], source_episode=group))
            offsets += n
        for index, future in enumerate(pending):
            future.result()
            if index % 30 == 0:
                print(f"Exported {index + 1}/{len(pending)} videos", flush=True)
        write_json(output / "meta/info.json", info(cfg, len(episodes), offsets, len(tasks), m["fps"],
                                                 features(width, ds.cameras, ds.image_size)))
        write_jsonl(output / "meta/episodes.jsonl", episodes)
        write_jsonl(output / "meta/tasks.jsonl", [dict(task_index=v, task=k) for k, v in tasks.items()])
        if finish:
            finish(output)
        write_json(marker, dict(contract=contract, note=note))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return output


def export(cfg, manifest, output):
    """Write the canonical LeRobot export of an `ee6d20_anchor` manifest: absolute ee20 state and targets."""
    from robot_policy_suite.data.actions import SCHEMA, sequence
    from robot_policy_suite.data.dataset import RobotDataset
    if cfg["data"]["action_schema"] != SCHEMA:
        raise ValueError(f"The LeRobot export holds {SCHEMA} vectors; the joint/end-effector spaces are exported "
                         "for each trainer from the prepared manifest (rps export --format groot, wall or lingbot)")
    ds = RobotDataset(manifest, 1, cfg["data"]["image_size"])
    check_manifest(ds)

    def vectors(row):
        ep = ds.episode(row)
        return sequence(ep["proprios"]), sequence(ep["actions"]), ep

    return write(cfg, manifest, output, ds, contract(cfg, manifest, ds, format="lerobot"), vectors, 20,
                 "Absolute measured state and commanded targets; all exported episodes are training data.")
