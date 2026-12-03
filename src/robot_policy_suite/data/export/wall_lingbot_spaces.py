"""Write WALL and LingBot datasets of the joint/end-effector action spaces from a prepared manifest.

`rps prepare` writes these for WALL and LingBot when `data.action_schema` is one of the six
joint/end-effector action spaces; `ee6d20_anchor` goes through the canonical LeRobot export
instead (`export.wall_lingbot`). Each frame stores the absolute measured state and one
action vector:

- `*_abs` and `*_rel`: the absolute commanded target. For `*_rel` the upstream loader
  subtracts the observation state once (WALL `*_relative` keys, LingBot
  `subtract_state`), which reproduces `spaces.encode` exactly.
- `*_delta`: the per-frame step `a[i]` relative to `a[i-1]` (`a[-1] := s[0]`), with no
  upstream transform. Chunk entries k >= 1 equal `spaces.encode`; entry k = 0 of an
  anchor t > 0 is `a[t]` relative to `a[t-1]` instead of the measured state `s[t]`.

Rotations: WALL keeps the RPS rotation 6D (first two matrix COLUMNS,
`wall_lingbot.WALL_ROTATION["columns"]`). WALL reads six values as the first two rows of a
matrix, here R^T, and forms `M_a @ M_s^T = R_a^T R_s`; its first two rows are the first two
columns of `R_s^T R_a`, the RPS relative rotation. (The `ee6d20_anchor` conversion stores rows
of R instead, `WALL_ROTATION["rows"]`; checkpoints depend on each, so both are kept.) LingBot
stores xyz + xyzw quaternion per arm; `quaternion_world` gives the base-frame xyz difference
and `q_s^-1 q_a` (= `R_s^T R_a`). LingBot's `robot_configs/rps.yaml` is a template.
`rps train` writes a run-local copy with `norm_stats` set to `RUN/normalize.json`.
"""
from __future__ import annotations

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from robot_policy_suite.config import write_json
from robot_policy_suite.data import spaces
from robot_policy_suite.data.export import lerobot
from robot_policy_suite.data.export.wall_lingbot import (
    LINGBOT_CAMERAS,
    MARKER,
    RUN_NORM_STATS,
    WALL_ROTATION,
    check_lingbot_cameras,
    convert_vectors,
    robot_config,
    vector_stats,
)

__all__ = ["LINGBOT_CAMERAS", "wall_layout", "lingbot_robot", "vectors", "export"]

EXPORT_VERSION = 3  # recorded in RPS_NATIVE_EXPORT.json
WALL_WIDTH = 26  # WALL-OSS-0.5 pretraining action/state width; `action_padding` fills the rest
# What the upstream loader does to the stored action, per mode (recorded as `native_transform`).
UPSTREAM_TRANSFORM = {"abs": "none", "rel": "subtract observation state (upstream loader)",
                      "delta": "none; per-frame step precomputed by RPS"}


def wall_layout(schema):
    """Return WALL's `(dof_config, agent_pos_config)`; `*_relative` keys appear only for `*_rel` spaces."""
    kind, mode = spaces.parse(schema)
    parts = ([("arm_joint_pos", 6, True), ("gripper", 1, False)] if kind == "joint" else
             [("ee_cartesian_pos", 3, True), ("ee_rotation_6D", 6, True), ("gripper", 1, False)])
    action, state = {}, {}
    for side in ("left", "right"):
        for name, dim, relative in parts:
            action[f"follow_{side}_{name}{'_relative' if relative and mode == 'rel' else ''}"] = dim
            state[f"follow_{side}_{name}"] = dim
    padding = WALL_WIDTH - sum(action.values())
    return {**action, "action_padding": padding}, {**state, "action_padding": padding}


def lingbot_robot(schema, norm_stats):
    """Return the LingBot robot config for the exported vectors (joint 14D or xyz + quaternion 16D)."""
    kind, mode = spaces.parse(schema)
    return robot_config(kind, mode == "rel", norm_stats)


def vectors(array, schema, backend):
    """Return the backend's float32 `(state, action)` per frame of a compiled `[N, 68]` episode.

    Raises:
        ValueError: If `backend` is neither wall nor lingbot.
    """
    kind, mode = spaces.parse(schema)
    columns = spaces.columns(schema)
    array = np.asarray(array)
    state = np.asarray(array[:, spaces.MEASURED][:, columns], np.float32)
    target = np.asarray(array[:, spaces.COMMANDED][:, columns], np.float32)
    # `spaces.encode` over the whole episode: a[i] relative to a[i-1], with a[-1] := s[0].
    action = spaces.encode(f"{kind}_delta", state[0], target) if mode == "delta" else target
    if kind == "ee" and backend == "lingbot":
        state, action = convert_vectors(state, "lingbot"), convert_vectors(action, "lingbot")
    elif backend not in ("wall", "lingbot"):
        raise ValueError(f"Unsupported backend {backend!r}; expected wall or lingbot")
    return np.asarray(state, np.float32), np.asarray(action, np.float32)


def export(cfg, manifest, output, backend):
    """Write `backend`'s dataset of a prepared joint/end-effector `manifest` to `output`.

    An existing `output` is reused only if its recorded contract matches.

    Raises:
        ValueError: If the action space or backend is unsupported, or LingBot's cameras do not match.
        FileExistsError: If `output` holds another export.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from robot_policy_suite.data.dataset import RobotDataset

    schema = cfg["data"]["action_schema"]
    spaces.parse(schema)
    if backend not in ("wall", "lingbot"):
        raise ValueError(f"Unsupported backend {backend!r}; expected wall or lingbot")
    if backend == "lingbot":
        check_lingbot_cameras(cfg["data"]["cameras"])
    ds = RobotDataset(manifest, 1, cfg["data"]["image_size"])
    m = ds.manifest
    lerobot.check_manifest(ds)
    contract = lerobot.contract(cfg, manifest, ds, backend=backend)
    output = Path(output).resolve()
    if output.exists():
        marker = output / MARKER
        saved = json.loads(marker.read_text()) if marker.is_file() else {}
        if saved.get("contract") != contract:
            raise FileExistsError(f"{output} holds another export; use a new output directory")
        return output
    pool = ProcessPoolExecutor(max_workers=cfg["data"].get("export_workers", 1),
                               mp_context=multiprocessing.get_context("spawn"))
    try:
        tasks, episodes, ep_stats, pending = {}, [], [], []
        all_vectors = {"observation.state": [], "action": []}
        total = 0
        for i, row in enumerate(ds.rows):
            array = ds.compiled_array(row)
            n = row["num_frames"]
            state, action = vectors(array, schema, backend)
            prompt = row.get("prompt", m["prompt"])
            task = tasks.setdefault(prompt, len(tasks))
            width = state.shape[1]
            table = pa.table({"observation.state": pa.array(state.tolist(), type=pa.list_(pa.float32(), width)),
                              "action": pa.array(action.tolist(), type=pa.list_(pa.float32(), width)),
                              "timestamp": lerobot.timestamps(n, m["fps"]),
                              "frame_index": list(range(n)), "episode_index": [i] * n,
                              "index": list(range(total, total + n)), "task_index": [task] * n})
            chunk = i // lerobot.CHUNK
            path = output / lerobot.DATA_PATH.format(episode_chunk=chunk, episode_index=i)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, path)
            for camera in ds.cameras:
                pending.append(pool.submit(lerobot.write_video_job, row, camera, n,
                                           lerobot.video_path(output, chunk, camera, i), m["fps"], ds.image_size,
                                           ds.frame_cache_root, manifest))
            all_vectors["observation.state"].append(state)
            all_vectors["action"].append(action)
            ep_stats.append(dict(episode_index=i, stats={"observation.state": vector_stats(state),
                                                         "action": vector_stats(action)}))
            episodes.append(dict(episode_index=i, length=n, tasks=[prompt],
                                 source_episode=row.get("source_episode", row["path"])))
            total += n
        for index, future in enumerate(pending):
            future.result()
            if index % 30 == 0:
                print(f"Exported {index + 1}/{len(pending)} videos", flush=True)
        write_json(output / "meta/info.json", lerobot.info(cfg, len(episodes), total, len(tasks), m["fps"],
                   lerobot.features(width, ds.cameras, ds.image_size, names=("values", "values"))))
        for name, rows in (("episodes", episodes), ("tasks", [dict(task_index=v, task=k) for k, v in tasks.items()]),
                           ("episodes_stats", ep_stats)):
            lerobot.write_jsonl(output / f"meta/{name}.jsonl", rows)
        # Statistics of the stored (absolute or per-frame) vectors; the trainers compute their relative
        # statistics before training.
        write_json(output / "meta/stats.json", {k: vector_stats(np.concatenate(v)) for k, v in all_vectors.items()})
        kind, mode = spaces.parse(schema)
        if backend == "wall":
            dof_config, agent_pos_config = wall_layout(schema)
            layout = dict(dof_config=dof_config, agent_pos_config=agent_pos_config,
                          rotation=WALL_ROTATION["columns"])
        else:
            import yaml
            robot = lingbot_robot(schema, RUN_NORM_STATS)
            (output / "robot_configs").mkdir()
            (output / "robot_configs/rps.yaml").write_text(yaml.safe_dump(robot, sort_keys=False))
            layout = dict(robot_config="robot_configs/rps.yaml",
                          packing=("left joints+grip, right joints+grip" if kind == "joint" else
                                   "left xyz+xyzw, right xyz+xyzw, left grip, right grip"))
        write_json(output / MARKER, dict(
            version=EXPORT_VERSION, backend=backend, action_schema=schema, source=str(Path(manifest).resolve()),
            contract=contract, frames=total, episodes=len(episodes), layout=layout,
            state="absolute measured state", action=("per-frame step a[i] vs a[i-1], a[-1] := s[0]" if mode == "delta"
                                                    else "absolute commanded target"),
            native_transform=UPSTREAM_TRANSFORM[mode]))  # key name is part of the recorded export format
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return output
