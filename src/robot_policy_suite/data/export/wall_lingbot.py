"""Convert the canonical `ee6d20_anchor` LeRobot export into WALL, LingBot and OpenPI layouts.

`rps prepare` runs this for WALL and LingBot with `ee6d20_anchor`, after writing the canonical
export (`export.lerobot`); the joint/end-effector action spaces are exported from the prepared
manifest instead (`export.wall_lingbot_spaces`). States and actions stay absolute physical
poses; each upstream loader applies its own relative transform once (`*_relative` keys in
WALL's recipe, `subtract_state` in LingBot's robot config). Videos are symlinked to the source.

Backends:

- `wall`: per arm xyz, rotation 6D, gripper (20D). WALL reads six rotation values as the first
  two ROWS of a matrix M and forms M_action M_state^T. This export stores the first two rows of
  R (M = R), so WALL's relative rotation is R_a R_s^T (`WALL_ROTATION["rows"]`). The
  joint/end-effector exports store RPS columns instead (`WALL_ROTATION["columns"]`); trained
  checkpoints depend on each convention, so both are kept.
- `lingbot`: per arm xyz + xyzw quaternion, then both grippers (16D), and
  `robot_configs/rps.yaml` mapping them (`quaternion_world`: base-frame xyz difference and
  q_s^-1 q_a). The exported YAML is a template. `rps train` writes a run-local copy
  with `norm_stats` set to `RUN/normalize.json`.
- `openpi`: vectors unchanged, adding the LeRobot v2.1 per-episode statistics OpenPI PyTorch's
  loader needs; the OpenPI PyTorch trainer runs it on its dataset.

Each output records `RPS_NATIVE_EXPORT.json`, which the trainers read. `rps prepare` runs this
conversion; for advanced use, the command line converts an existing canonical export by hand:

    python -m robot_policy_suite.data.export.wall_lingbot --source LEROBOT_EXPORT --output OUT --backend wall
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from robot_policy_suite.config import write_json
from robot_policy_suite.data import geometry
from robot_policy_suite.data.actions import matrix_from_6d

BACKENDS = ("wall", "lingbot", "openpi")
MARKER = "RPS_NATIVE_EXPORT.json"  # written by every WALL/LingBot/OpenPI conversion; trainers read it
# RPS camera name -> LingBot image key, in the order LingBot's robot config lists them.
LINGBOT_CAMERAS = {"ego": "camera_top", "wrist_left": "camera_wrist_left", "wrist_right": "camera_wrist_right"}
# How six rotation values in a WALL export relate to R; WALL reads them as the first two rows of M.
WALL_ROTATION = {"rows": "first two matrix rows",  # M = R (this module)
                 "columns": "RPS 6D (first two matrix columns), read by WALL as rows of R^T"}  # M = R^T (spaces)


def check_lingbot_cameras(cameras):
    """Check that `cameras` are exactly ego, wrist_left and wrist_right, in this order, as LingBot maps them.

    Raises:
        ValueError: Otherwise.
    """
    if list(cameras) != list(LINGBOT_CAMERAS):
        raise ValueError(f"LingBot exports map the cameras {', '.join(LINGBOT_CAMERAS)} (in this order) to "
                         f"{', '.join(LINGBOT_CAMERAS.values())}; data.cameras is {list(cameras)}")


RUN_NORM_STATS = "<run>/normalize.json"  # placeholder; `rps train` writes a run-local config


def robot_config(kind, relative, norm_stats):
    """Return the LingBot robot config for exported joint (14D) or xyz + quaternion (16D) vectors.

    Args:
        kind: "joint" or "ee".
        relative: Whether LingBot's loader subtracts the state from the arm actions.
        norm_stats: Path written as `norm_stats`.
    """
    feature, relative_type = ("arm.position", None) if kind == "joint" else ("end.position", "quaternion_world")
    slices = ({feature: [(0, 6), (7, 13)], "effector.position": [(6, 7), (13, 14)]} if kind == "joint" else
              {feature: [(0, 14)], "effector.position": [(14, 16)]})

    def keys(group, name):
        return [{group: dict(start=start, end=end)} for start, end in slices[name]]

    return dict(
        states=[{f"observation.state.{name}": {"origin_keys": keys("observation.state", name)}} for name in slices],
        # relative_type must be explicit: the upstream default (quaternion_local) fails an assertion on
        # joint features.
        actions=[{f"action.{feature}": {"origin_keys": keys("action", feature), "subtract_state": relative,
                                        "relative_type": relative_type}},
                 {"action.effector.position": {"origin_keys": keys("action", "effector.position"),
                                               "subtract_state": False}}],
        images=[{f"observation.images.{target}": {"origin_keys": f"observation.images.{source}"}}
                for source, target in LINGBOT_CAMERAS.items()],
        norm_stats=str(norm_stats))


def convert_vectors(values, backend):
    """Convert absolute ee20 vectors `[frames, 20]` to the backend's packing; physical poses are preserved.

    Raises:
        ValueError: If `values` is not a finite `[frames, 20]` array or `backend` is unknown.
    """
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 20 or not np.isfinite(values).all():
        raise ValueError("Expected finite absolute trajectories with shape [frames,20]")
    if backend == "openpi":
        return values.copy()
    parts, grips = [], []
    for start in geometry.ARM_STARTS:
        matrix = matrix_from_6d(values[:, start + 3:start + 9])
        xyz = values[:, start:start + 3]
        grip = values[:, start + 9:start + 10]
        if backend == "wall":
            # WALL_ROTATION["rows"]: the first two ROWS of R; RPS stores columns.
            parts.extend((xyz, matrix[:, :2, :].reshape(-1, 6), grip))
        elif backend == "lingbot":
            quat = Rotation.from_matrix(matrix).as_quat(canonical=True).astype(np.float32)
            parts.extend((xyz, quat))
            grips.append(grip)
        else:
            raise ValueError(f"Unsupported backend {backend!r}; expected one of {', '.join(BACKENDS)}")
    return np.concatenate(parts + grips, axis=-1)


def vector_stats(values):
    """Return LeRobot per-dimension statistics (mean, std, min, max, q01, q99, count) of `[N, D]` values."""
    x = np.asarray(values, dtype=np.float64)
    return dict(mean=x.mean(0).tolist(), std=x.std(0).tolist(), min=x.min(0).tolist(),
                max=x.max(0).tolist(), q01=np.quantile(x, .01, axis=0).tolist(),
                q99=np.quantile(x, .99, axis=0).tolist(), count=[len(x)])


def export(source, output, backend):
    """Convert the canonical LeRobot export `source` to `backend`'s layout in `output`.

    An existing `output` is reused if it records the same source and backend; videos are symlinked.

    Raises:
        ValueError: If `backend` is unknown, LingBot's cameras do not match, or `output` holds
            another conversion.
    """
    if backend not in BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {', '.join(BACKENDS)}")
    source, output = Path(source).resolve(), Path(output).resolve()
    metadata = source / "meta/info.json"
    info = copy.deepcopy(json.loads(metadata.read_text()))
    if backend == "lingbot":
        check_lingbot_cameras([key.removeprefix("observation.images.") for key in info["features"]
                              if key.startswith("observation.images.")])
    source_videos = source / "videos"
    if output.exists():
        existing = json.loads((output / MARKER).read_text())
        if existing["source"] != str(source) or existing["backend"] != backend:
            raise ValueError(f"{output} holds another conversion; use a new output directory")
        return output
    import pyarrow as pa
    import pyarrow.parquet as pq

    (output / "meta").mkdir(parents=True)
    width = 20 if backend in {"wall", "openpi"} else 16
    for key in ("observation.state", "action"):
        info["features"][key].update(shape=[width], names=["values"])
    (output / "videos").symlink_to(os.path.relpath(source_videos, output), target_is_directory=True)
    for name in ("tasks.jsonl", "episodes.jsonl"):
        shutil.copy2(source / "meta" / name, output / "meta" / name)
    all_vectors = {k: [] for k in ("observation.state", "action")}
    ep_stats = []
    total = 0
    for path in sorted((source / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        stats = {}
        for key in all_vectors:
            x = convert_vectors(table[key].to_pylist(), backend)
            all_vectors[key].append(x)
            table = table.set_column(table.schema.get_field_index(key), key,
                                    pa.array(x.tolist(), type=pa.list_(pa.float32(), width)))
            stats[key] = vector_stats(x)
        ep_stats.append(dict(episode_index=int(table["episode_index"][0].as_py()), stats=stats))
        table = table.set_column(table.schema.get_field_index("timestamp"), "timestamp",
                                table["timestamp"].cast(pa.float32()))
        dest = output / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, dest)
        total += len(table)
    write_json(output / "meta/info.json", info)
    write_json(output / "meta/stats.json", {k: vector_stats(np.concatenate(v)) for k, v in all_vectors.items()})
    (output / "meta/episodes_stats.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ep_stats))
    if backend == "lingbot":
        import yaml
        # LingBot's loader applies its relative quaternion transform once, after this absolute export.
        robot = robot_config("ee", True, RUN_NORM_STATS)
        (output / "robot_configs").mkdir()
        (output / "robot_configs/rps.yaml").write_text(yaml.safe_dump(robot, sort_keys=False))
    write_json(output / MARKER, dict(version=2, backend=backend, source=str(source),
               frames=total, episodes=len(ep_stats),
               physical_actions="absolute; the upstream loader applies its relative transform once",
               rotation_layout={"wall": WALL_ROTATION["rows"], "lingbot": "xyzw quaternion",
                                "openpi": "first two matrix columns"}[backend],
               packing="left pose+grip,right pose+grip" if backend in {"wall", "openpi"} else "left pose,right pose,left grip,right grip"))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a canonical LeRobot export (advanced; rps prepare runs "
                                                 "this for WALL and LingBot)")
    parser.add_argument("--source", required=True, help="Canonical ee6d20_anchor LeRobot export")
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    args = parser.parse_args()
    print(export(args.source, args.output, args.backend))
