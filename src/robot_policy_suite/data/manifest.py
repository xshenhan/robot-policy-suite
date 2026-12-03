"""Create `manifest.json`, the list of episodes and frames a prepared dataset holds for training.

`create` selects episodes (`data.roots`, `data.source_manifest` or `data.quality_report`,
minus `data.exclude_files`, `data.exclude_dates`, `data.dagger_modes` and episodes shorter
than `data.min_frames`), checks state and action lengths, annotated camera segment lengths,
video file existence and frame-rate metadata; training later checks that the requested video
frames can be decoded. The manifest records each episode's instruction (`data.prompt_source`).
For the joint/end-effector action spaces, or with `data.compile_arrays: true`, one NumPy
array per episode is also written:

- `ee6d20_anchor`: [2, N, 20], measured then commanded end-effector vectors (`actions`)
- joint/end-effector action spaces: [N, 68] (`spaces.MEASURED`, `spaces.COMMANDED`)
- `xr1_arms_delta14`: [N, 112] (`xr1.STATE`, `xr1.MEASURED_POSE`, `xr1.COMMANDED_POSE`)

Error messages name the `data.*` key to change.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

from robot_policy_suite.config import require, write_json
from robot_policy_suite.data import actions, spaces, xr1
from robot_policy_suite.data.action_spaces import DEFAULT as SCHEMA
from robot_policy_suite.data.action_spaces import dimensions
from robot_policy_suite.data.actions import sequence
from robot_policy_suite.data.instructions import episode_prompt, source_group


def rewrite_video(path, config):
    """Apply `data.video_path_rewrite` to a video path.

    Returns the same video under the first `target_prefixes` entry that holds it.

    Raises:
        ValueError: If `path` does not start with `source_prefix`.
        FileNotFoundError: If no target prefix holds the video.
    """
    if not config:
        return path
    prefix = config["source_prefix"]
    if not path.startswith(prefix + "/"):
        raise ValueError(f"Video path {path} does not start with data.video_path_rewrite.source_prefix {prefix}")
    suffix = path[len(prefix):].lstrip("/")
    for target in config["target_prefixes"]:
        candidate = Path(target) / suffix
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"No data.video_path_rewrite.target_prefixes entry holds {suffix} (for {path})")


def validate_source_paths(data):
    """Check the configured source paths: `roots`, `exclude_files`, `source_manifest`, `quality_report`."""
    for key in ("roots", "exclude_files"):
        for index, value in enumerate(data.get(key) or []):
            require(value, f"data.{key}[{index}]")
    for key in ("source_manifest", "quality_report"):
        if data.get(key) is not None:
            require(data[key], f"data.{key}")


def excluded_annotations(listings):
    """Return the resolved annotation paths listed in `data.exclude_files` (one absolute path per line).

    Raises:
        ValueError: If an entry is not an absolute path.
    """
    excluded = set()
    for path in listings:
        for line in Path(path).read_text().splitlines():
            if line.strip():
                entry = Path(line.strip())
                if not entry.is_absolute():
                    raise ValueError(f"data.exclude_files entries must be absolute annotation paths: "
                                     f"{entry} (in {path})")
                excluded.add(str(entry.resolve()))
    return excluded


def check_camera_fps(views, fps, camera, file):
    """Check that every video segment's annotated `fps`, if present, equals `data.fps`."""
    for view in views:
        if "fps" in view:
            annotated = float(view["fps"])
            if not math.isclose(annotated, fps, rel_tol=0, abs_tol=1e-4):
                raise ValueError(f"Camera {camera} in {file} lists {annotated:g} fps, but data.fps is {fps:g}; "
                                 "check the recorded rate and correct the annotation or data.fps")


def xr1_episode(ep, file):
    """Return `ep` in XR1's arms-only layout, adding a zero `waist_pos` where the recording has none.

    XR1's converter marks arms-only episodes with `action_excluded_dims` (its MOTION_DIMS, the
    waist and base); episodes from other converters carry no waist or base commands at all.
    """
    from robot_policy_suite.data.xr1_native import MOTION_DIMS
    excluded = ep.get("action_excluded_dims")
    if excluded is not None and set(excluded) != set(MOTION_DIMS):
        raise ValueError(f"xr1_arms_delta14 trains arms only; action_excluded_dims must be {MOTION_DIMS}: {file}")
    if excluded is None and ({"waist_pos", "base_vel"} & set(ep["actions"])):
        raise ValueError(f"xr1_arms_delta14 trains arms only, but {file} commands the waist or base without "
                         "action_excluded_dims")
    if "waist_pos" in ep["proprios"]:
        return ep
    return dict(ep, proprios=dict(ep["proprios"], waist_pos=[[0.0]] * int(ep["num_frames"])))


def trainer_allows_short_episodes(config):
    """Return whether the trainer also uses episodes shorter than the horizon.

    True for the upstream WALL, LingBot, GR00T and OpenPI trainers.
    """
    policy = config.get("policy", {})
    return (policy.get("name") in {"wall", "lingbot", "groot"}
            or policy.get("engine") in {"openpi_jax", "openpi_pytorch"})


def read_json(path):
    """Parse a JSON file, naming the file in the error if it is malformed."""
    try:
        return json.loads(Path(path).read_bytes())
    except ValueError as exc:
        raise ValueError(f"Cannot parse JSON in {path}: {exc}. Fix the file and retry.") from exc


def create(config: dict, output: str | Path, horizon: int, *, pose_only=False, allow_short=False, frozen=False) -> dict:
    """Select and check the task's episodes, then write the manifest (and compiled arrays) to `output`.

    Args:
        config: Resolved experiment config; `config["data"]` selects the episodes.
        output: Path of the `manifest.json` to write; compiled arrays go to `arrays/` beside it.
        horizon: Action chunk length H, the shortest kept episode unless every frame is an anchor.
        pose_only: Compile `[N, 112]` arrays with only the pose slots filled (OpenPI JAX on
            `ee6d20_anchor`).
        allow_short: Keep episodes shorter than `horizon`.
        frozen: Read only the `kept` entries of `data.source_manifest` (XR1 parity gate).

    Returns:
        The manifest written.

    Raises:
        ValueError: On an invalid selection or an episode that fails a check; the message
            names the `data.*` key to change.
        FileNotFoundError: If a referenced video does not exist.
    """
    data = config["data"]
    validate_source_paths(data)
    allow_short = allow_short or trainer_allows_short_episodes(config)
    output = Path(output).resolve()
    if data.get("format", "mibot_json") != "mibot_json":
        raise ValueError(f"data.format {data['format']!r} is not supported; RPS reads MiBot JSON episodes "
                         "(data.format: mibot_json, docs/data.md#episodes); convert other recordings first")
    schema = data.get("action_schema", SCHEMA)
    dimensions(schema)
    missing = [f"data.{key}" for key in ("cameras", "fps") if not data.get(key)]
    if missing:
        raise ValueError(f"Set {' and '.join(missing)} (the episodes' camera names and frame rate)")
    selectors = [f"data.{key}" for key in ("quality_report", "source_manifest", "roots") if data.get(key)]
    if len(selectors) > 1:
        raise ValueError(f"Set exactly one episode source; remove the extra selectors from {', '.join(selectors)}")
    excluded = excluded_annotations(data.get("exclude_files", []))
    if data.get("quality_report"):
        source = read_json(Path(data["quality_report"]))
        files = [Path(row["path"]) for row in source["episodes"] if row["ok"]]
    elif data.get("source_manifest"):
        source_path = Path(data["source_manifest"])
        source = read_json(source_path)
        entries = source.get("kept") if frozen else source.get("episodes", source.get("kept"))
        if not entries:
            raise ValueError(f"data.source_manifest {data['source_manifest']} lists no `episodes` (or XR1 `kept` "
                             "records)")
        files = [Path(row.get("target", row.get("path")) if isinstance(row, dict) else row) for row in entries]
    elif data.get("roots"):
        root_files = set()
        for index, root in enumerate(data["roots"]):
            label = f"data.roots[{index}] ({root})"
            directory = Path(root)
            if not directory.is_dir():
                raise ValueError(f"{label} is not an existing directory; set it to an episode directory")
            root_files.update(p.resolve() for p in directory.rglob("*.json")
                                 if p.name not in {"conversion.json", "report.json"} and p.is_file())
        files = sorted(root_files)
    else:
        raise ValueError("Set data.roots (directories of episode JSON files), data.source_manifest or "
                         "data.quality_report")
    if data.get("rectify", False):
        raise ValueError("data.rectify: true is not supported; training reads videos as recorded. Rectify "
                         "fisheye views when converting (the bag converter does by default), set "
                         "data.rectify: false, and apply the same camera transform on the controller as in training "
                         "(data.client_distortion_mode: calibrated_fisheye for MiBot)")
    rows = []
    array_dir = output.parent / "arrays"
    compile_arrays = spaces.is_space(schema) or data.get("compile_arrays", False)
    if compile_arrays:
        array_dir.mkdir(parents=True)
    episode_keys = {"observations", "proprios", "actions", "num_frames"}
    every_anchor = (allow_short or schema == xr1.SCHEMA or spaces.is_space(schema)
                    or actions.tail_policy(data) == "masked_repeat")
    minimum = 1 if every_anchor else horizon
    minimum = max(minimum, data.get("min_frames", minimum))
    dropped = 0
    for file in files:
        file = file.resolve()
        if str(file) in excluded or any(date in file.parts for date in data.get("exclude_dates", [])):
            continue
        ep = read_json(file)
        if not episode_keys <= ep.keys():
            continue  # directory scans also find unrelated JSON files
        # data.dagger_modes keeps episodes whose meta.dagger (the recording source, e.g. src_teleop) is listed.
        if data.get("dagger_modes") and ep.get("meta", {}).get("dagger") not in data["dagger_modes"]:
            continue
        n = int(ep["num_frames"])
        if n < minimum:
            dropped += 1
            continue
        camera_type = ep.get("meta", {}).get("camera_type")
        if data.get("expected_camera_type") and camera_type != data["expected_camera_type"]:
            raise ValueError(f"{file} has meta.camera_type {camera_type!r}, expected "
                             f"data.expected_camera_type {data['expected_camera_type']!r}; "
                             "check the episode selection or update data.expected_camera_type")
        for side in ("left", "right"):
            for group in ("actions", "proprios"):
                for name in ("ee_pos", "ee_rotm", "gripper_pos"):
                    if len(ep[group][f"{side}_{name}"]) != n:
                        raise ValueError(f"Unsynchronized {file}: {group}/{side}_{name} has "
                                         f"{len(ep[group][f'{side}_{name}'])} frames, num_frames is {n}")
        observations = copy.deepcopy(ep["observations"])
        for camera in data["cameras"]:
            if camera not in observations:
                raise ValueError(f"{file} has no camera {camera!r} of data.cameras; it records "
                                 f"{sorted(observations)}")
            views = observations[camera]
            for v in views:
                if int(v.get("start", 0)) < 0 or int(v["end"]) <= int(v.get("start", 0)):
                    raise ValueError(f"Invalid video interval: {file}")
                if v.get("crop_bbox") is not None:
                    raise ValueError(f"crop_bbox is not supported; crop the videos when converting: {file}")
                v["path"] = rewrite_video(v["path"], data.get("video_path_rewrite"))
                if not Path(v["path"]).is_file():
                    raise FileNotFoundError(v["path"])
            if sum(int(v["end"]) - int(v.get("start", 0)) for v in views) != n:
                raise ValueError(f"Unsynchronized camera {camera}: {file}")
            check_camera_fps(views, data["fps"], camera, file)
        row = dict(path=str(file), num_frames=n,
                   prompt=episode_prompt(ep, data, config["prompt"]),
                   source_episode=source_group(ep, file, data))
        if compile_arrays:
            # Immutable numeric snapshot, so training does not reparse megabytes of source JSON per frame.
            if spaces.is_space(schema):
                arrays = spaces.snapshot(ep, schema)
            elif pose_only:
                arrays = np.concatenate([np.zeros((n, xr1.STATE_DIM), np.float32),
                                         xr1.poses(ep["proprios"], context=f"{file} proprios"),
                                         xr1.poses(ep["actions"], context=f"{file} actions")], axis=-1)
            elif schema == xr1.SCHEMA:
                arrays = xr1.snapshot(xr1_episode(ep, file), annotation=file)
            else:
                arrays = np.stack([sequence(ep[group]) for group in ("proprios", "actions")])
            target = array_dir / f"{len(rows):06d}.npy"
            np.save(target, arrays, allow_pickle=False)
            row.update(array_path=str(target), observations=observations)
        elif data.get("video_path_rewrite"):
            row["observations"] = observations
        rows.append(row)
        if len(rows) % 100 == 0:
            print(f"Prepared {len(rows)}/{len(files)} trajectories", flush=True)
    print(f"Dropped {dropped} episodes below the minimum of {minimum} frames", flush=True)
    check_selection(data, rows)
    if not rows:
        raise ValueError("No eligible episodes; check data.roots (or source_manifest/quality_report), "
                         "exclude_files, exclude_dates, dagger_modes and min_frames")
    result = dict(schema_version=1, task=config["task"], action_schema=schema, fps=data["fps"],
                  cameras=data["cameras"], prompt=config["prompt"], horizon=horizon,
                  episodes=rows, total_frames=sum(r["num_frames"] for r in rows),
                  selection=dict(data, image_size=data.get("image_size", [224, 224])))
    write_json(output, result)
    return result


def check_selection(data, rows):
    """Check the selected rows against `data.expected_episodes` / `data.expected_frames`.

    Also requires that segments of one original episode share an instruction.
    """
    frames = sum(row["num_frames"] for row in rows)
    if data.get("expected_episodes") is not None and len(rows) != data["expected_episodes"]:
        raise ValueError(f"data.expected_episodes is {data['expected_episodes']}, but selection retained {len(rows)} episodes. "
                         "Check the episode sources and filters or update data.expected_episodes.")
    if data.get("expected_frames") is not None and frames != data["expected_frames"]:
        raise ValueError(f"data.expected_frames is {data['expected_frames']}, but the episodes hold {frames} frames")
    groups = {}
    for row in rows:
        group = row["source_episode"]
        if group in groups and groups[group] != row["prompt"]:
            raise ValueError(f"Segments of one original episode ({group}, data.source_episode_key) have different "
                             "instructions")
        groups[group] = row["prompt"]
