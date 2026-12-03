"""Prepare MiBot JSON episodes for XR1's own trainer (`tools/train.py`).

Input is a converter output such as `robot_policy_suite.data.arx_rosbag` writes
(`data/*.json`, `videos/`, optional `holdout.txt`). The output directory holds:

- `data/*.json`: training episodes in XR1's JSON layout. Instructions become
  XR1's three-view conversation prompt. For `xr1_arms_delta14`, waist and base
  fields are zero-filled and action slots 16-19 are excluded from the loss.
  For `ee_*`, slots 16-19 carry right-arm actions and are included in the loss.
  Joint schemas use the per-arm joint slots and mask the padding. Videos are
  referenced in place.
- `frame_counts.json`: frames per training file, so the data module reads no episode to count them.
- `normalize.json`: XR1 statistics for `xr1_arms_delta14` (per-horizon action
  mean/std over all complete windows, all-frame 60D state q01/q99).
- `normalize_<space>.json`: the same statistics for each RPS action space, laid
  out in XR1's 60 slots (see `SLOTS`).
- `configs/<schema>.yaml`: one XR1 Hydra data config per action schema, selecting an RPS data
  module (`robot_policy_suite.methods.xr1.datamodule`) that reads the statistics from
  `normalize_path` and leaves `action_excluded_dims` out of the loss.
- `report.json`: counts, exclusions and checks.

    python -m robot_policy_suite.data.xr1_native --source DATA --output OUT \
        --exclude-file DATA/holdout.txt [--xr1-repo XR1_CODE]

With `--xr1-repo` (run with XR1's Python) the `xr1_arms_delta14` statistics are
recomputed with XR1's `tools/compute_normalize.py` and one sample per schema is
loaded through the data modules.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from robot_policy_suite.data import geometry, spaces, xr1
from robot_policy_suite.data.instructions import (
    TASK_DELIMITER,
    episode_prompt,
    source_group,
)
from robot_policy_suite.data.manifest import (
    check_camera_fps,
    check_selection,
    read_json,
    validate_source_paths,
)

HORIZON = 30  # XR1's action horizon (`action_length`)
WIDTH = 60  # XR1's action and state width
# XR1's 60D action (`ACTION_PARTS` in XR1's `mibot.utils.io`): per arm xyz, axis-angle and
# gripper in slots 0-6 and 8-14, the waist in 16 and the base velocity in 17-19; the rest is
# padding.
ACTION_SLOTS = [*range(0, 7), *range(8, 15), 16, 17, 18, 19]
MOTION_DIMS = [16, 17, 18, 19]  # waist and base slots in xr1_arms_delta14
STATISTICS = ("mean", "std", "q01", "q99")
CAMERAS = ("ego", "wrist_left", "wrist_right")  # in the order XR1's prompt shows them
PROMPT_HEADER = ("The following observations are captured from multiple views.\n"
                 "# Ego View\n<image>\n# Left-Wrist View\n<image>\n# Right-Wrist View\n<image>\n"
                 + TASK_DELIMITER)
PROMPT_IMAGES = [f"observations.{camera}" for camera in CAMERAS]
# XR1 slots of each RPS space: joint actions use XR1's per-arm action slots (gripper at 6 and
# 14) and joint states use XR1's joint-state slots (gripper at 7 and 15); end-effector
# vectors (left 10, right 10) fill slots 0-19.
JOINT_STATE = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 15]
SLOTS = {"joint": (xr1.XR1_ACTION_INDICES, JOINT_STATE), "ee": (list(range(20)), list(range(20)))}


def slots(schema):
    """Return the XR1 `(action slots, state slots)` of a joint/end-effector action space."""
    kind, _ = spaces.parse(schema)
    return SLOTS[kind]


def load_statistics(data, params=None):
    """Return the normalization statistics `(mean, std, q01, q99)` of an XR1 data config.

    They are read from the file that `normalize_path` names (in `train_datasets`, else in
    `params`), as the configs written here store them, or inline, as XR1's own configs do.

    Raises:
        ValueError: If a statistic is missing.
    """
    params = params or {}
    path = data.get("normalize_path", params.get("normalize_path"))
    stats = json.loads(Path(path).read_text()) if path else data
    missing = [key for key in STATISTICS if key not in stats]
    if missing:
        raise ValueError(f"{path or 'The XR1 data config'} has no {', '.join(missing)}")
    return tuple(stats[key] for key in STATISTICS)


def excluded_dims(value):
    """Return `action_excluded_dims` as sorted unique slots of XR1's 60D action (None means none)."""
    if value is None:
        return ()
    return tuple(sorted({int(dim) for dim in value}))


def action_mask(horizon, excluded=()):
    """Return the `xr1_arms_delta14` loss mask `[horizon, 60]`: XR1's action slots minus `excluded`."""
    mask = np.zeros((horizon, WIDTH), np.int32)
    mask[:, ACTION_SLOTS] = 1
    mask[:, list(excluded_dims(excluded))] = 0
    return mask


def space_sample(array, anchor, horizon, schema):
    """Return the 60D state, action `[H, 60]` and mask `[H, 60]` at one anchor of a compiled array."""
    action_slots, state_slots = slots(schema)
    state, action, mask = spaces.sample(array, anchor, horizon, schema)
    state60 = np.zeros(WIDTH, np.float32)
    state60[state_slots] = state
    action60 = np.zeros((horizon, WIDTH), np.float32)
    action60[:, action_slots] = action
    mask60 = np.zeros((horizon, WIDTH), np.int32)
    mask60[:, action_slots] = mask.astype(np.int32)
    return state60, action60, mask60


def _space_windows(array, horizon, schema):
    """Return every frame's 60D state `[N, 60]` and the actions `[W, H, D]` of every complete window."""
    kind, _ = spaces.parse(schema)
    columns = spaces.JOINT if kind == "joint" else spaces.EE
    count = len(array) - horizon + 1
    states = np.asarray(array[:, spaces.MEASURED][:, columns], np.float32)
    targets = np.asarray(array[:, spaces.COMMANDED][:, columns], np.float32)
    actions = [spaces.encode(schema, states[t], targets[t:t + horizon]) for t in range(max(count, 0))]
    states60 = np.zeros((len(states), WIDTH), np.float32)
    states60[:, slots(schema)[1]] = states
    return states60, np.stack(actions) if actions else np.empty((0, horizon, states.shape[1]), np.float32)


def _moments(chunks, states, action_slots, floor=0.0):
    """Compute per-horizon action mean/std over complete windows and q01/q99 over `[N, 60]` states.

    XR1 rejects q99 <= q01 unless both are zero (padding). A state slot that is constant
    between its 1% and 99% quantiles (e.g. joints of an idle arm) becomes padding and is
    therefore normalized to 0.

    Args:
        chunks: Per-episode action windows `[W, H, D]`.
        states: Per-episode 60D states `[N, 60]`.
        action_slots: XR1 slots of the D action entries.
        floor: Lower bound applied to each std (0 for none).

    Returns:
        `(statistics, window count, constant state slots)`.

    Raises:
        ValueError: If there is no complete window.
    """
    chunks = np.concatenate(chunks)
    if not len(chunks):
        raise ValueError("No complete action windows; episodes are shorter than the horizon")
    mean = chunks.sum(axis=0, dtype=np.float64) / len(chunks)
    std = np.sqrt(np.maximum(np.square(chunks, dtype=np.float64).sum(axis=0) / len(chunks) - mean * mean, 0))
    if floor:
        std = np.maximum(std, floor)
    full_mean = np.zeros((chunks.shape[1], WIDTH), np.float64)
    full_std = np.zeros_like(full_mean)
    full_mean[:, action_slots], full_std[:, action_slots] = mean, std
    q01, q99 = np.quantile(np.concatenate(states), [0.01, 0.99], axis=0).astype(np.float32)
    constant = np.flatnonzero((q99 <= q01) & ~((q01 == 0) & (q99 == 0)))
    q01[constant] = q99[constant] = 0
    return dict(mean=full_mean.astype(np.float32).tolist(), std=full_std.astype(np.float32).tolist(),
                q01=q01[None].tolist(), q99=q99[None].tolist()), len(chunks), constant.tolist()


def convert_episode(source, videos=True, *, annotation="<episode>"):
    """Convert one RPS (MiBot JSON) episode into an XR1 JsonDataset episode; `source` is not modified.

    `instruction.general` may be a text, a list of texts, or `{"instruction": [text, ...]}`; each
    text becomes one XR1 prompt.

    Args:
        source: The episode.
        videos: Check that every referenced video file exists.
        annotation: Label used in error messages, usually the episode path.

    Raises:
        ValueError: If the episode is not arms-only, holds non-finite values, uses relative
            video paths, asks for fisheye rectification at load time or has no instruction.
        FileNotFoundError: If `videos` is set and a video is missing.
    """
    episode = copy.deepcopy(source)
    n = int(episode["num_frames"])
    for group in ("proprios", "actions"):
        context = f"{annotation} {group}"
        for side in ("left", "right"):
            for field, width in (("arm_joint", None), ("gripper_pos", 1), ("ee_pos", 3), ("ee_rotm", 9)):
                key = f"{side}_{field}"
                if width is None:
                    values = xr1.joint_rows(episode[group], key, n, context)
                else:
                    values = geometry.frame_rows(episode[group][key], n, width, f"{context}.{key}")
                if not np.isfinite(values).all():
                    raise ValueError(f"{context}.{key} contains non-finite values; fix the annotation")
        waist = np.asarray(episode[group].setdefault("waist_pos", [[0.0]] * n), np.float64)
        if waist.shape != (n, 1) or np.any(waist != 0):
            raise ValueError("Expected an arms-only episode with a locked (zero) waist")
    if "base_vel" in episode["actions"]:
        raise ValueError("Expected an arms-only episode without base commands")
    episode["actions"]["base_vel"] = [[0.0, 0.0, 0.0]] * n
    episode["action_excluded_dims"] = list(MOTION_DIMS)
    for camera in CAMERAS:
        entry = episode["observations"][camera][0]
        path = Path(entry["path"])
        if not path.is_absolute():
            raise ValueError(f"Video paths must be absolute: {path}")
        if videos and not path.is_file():
            raise FileNotFoundError(path)
        if "xr1_fisheye_fov" in entry:
            raise ValueError(f"{camera} asks for fisheye rectification while loading; RPS trains XR1 on "
                             "rectified videos: convert the episodes with robot_policy_suite.data.arx_rosbag")
    texts = episode["instruction"]["general"]
    if isinstance(texts, dict):
        texts = texts.get("instruction", [])
    texts = [texts] if isinstance(texts, str) else list(texts)
    if not texts or not all(isinstance(t, str) and t.strip() for t in texts):
        raise ValueError("Expected instruction.general text")
    episode["instruction"] = dict(general=[dict(images=list(PROMPT_IMAGES), conversations=[
        dict(value=PROMPT_HEADER + text.strip(), **{"from": "human"}), dict(value="", **{"from": "gpt"})])
        for text in texts])
    return episode


def data_config(output, schema, max_steps=10000, batch_size=12):
    """Return the XR1 Hydra data config for `schema`.

    Its `type` is an RPS data module, which XR1 imports by dotted path.
    """
    data = dict(batch_size=batch_size, action_length=HORIZON, paths=[str(output / "data")],
                frame_counts_path=str(output / "frame_counts.json"))
    params = dict(type="json", max_steps=max_steps)
    if schema == xr1.SCHEMA:
        params["action_excluded_dims"] = data["action_excluded_dims"] = list(MOTION_DIMS)
        data["normalize_path"] = str(output / "normalize.json")
        kind = "robot_policy_suite.methods.xr1.datamodule.XR1DataModule"
    else:
        params["action_schema"] = schema
        data["normalize_path"] = str(output / f"normalize_{schema}.json")
        kind = "robot_policy_suite.methods.xr1.datamodule.SpaceDataModule"
    params["train_datasets"] = data
    return dict(data=dict(type=kind, params=params))


def _xr1_checks(repo, output, files, native, constant):
    """Cross-check the written dataset against XR1's own tooling (requires XR1's environment).

    Recomputes the `xr1_arms_delta14` statistics with XR1's `tools/compute_normalize.py` and
    loads one sample per action space through the RPS data modules.

    Returns:
        The largest statistics differences and a summary of each loaded sample.

    Raises:
        ValueError: If the statistics differ by more than 1e-5 or a sample is malformed.
    """
    import importlib.util
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location("xr1_compute_normalize", repo / "tools/compute_normalize.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    total, square = np.zeros((HORIZON, WIDTH)), np.zeros((HORIZON, WIDTH))
    count, states = 0, []
    for file in files:
        episode = read_json(file)
        frames = int(episode["num_frames"])
        for index in range(frames - HORIZON + 1):  # every complete window, as `tool.compute` takes them
            action = tool.make_action(episode, index, HORIZON).astype(np.float64)
            total += action
            square += np.square(action)
            count += 1
        states.extend(tool.make_state(episode, index) for index in range(frames))
    mean = total / count
    q01, q99 = np.quantile(np.asarray(states, np.float32), [0.01, 0.99], axis=0)
    reference = dict(mean=mean, std=np.sqrt(np.maximum(square / count - mean * mean, 0)), q01=q01, q99=q99)
    # Slots constant between q01 and q99 are padding here; XR1's tool keeps q01 == q99.
    if np.any(q99[0, constant] > q01[0, constant]):
        raise ValueError("Padded state slots vary in XR1's statistics")
    q01[0, constant] = q99[0, constant] = 0
    errors = {key: float(np.max(np.abs(np.asarray(reference[key]) - np.asarray(native[key])))) for key in STATISTICS}
    if max(errors.values()) > 1e-5:
        raise ValueError(f"{xr1.SCHEMA} statistics differ from XR1's tools/compute_normalize.py: {errors}")
    loaded = {}
    from robot_policy_suite.methods.xr1.datamodule import SpaceJsonDataset, XR1JsonDataset
    for path in sorted((output / "configs").glob("*.yaml")):
        params = yaml.safe_load(path.read_text())["data"]["params"]
        params["max_steps"] = 1
        dataset = (SpaceJsonDataset if "action_schema" in params else XR1JsonDataset)(params)
        item = dataset[0]
        images = [c["image"] for m in item["messages"] for c in m["content"] if c["type"] == "image"]
        action, mask = item["action"].numpy(), item["action_mask"].numpy()
        if item["action"].shape != (HORIZON, WIDTH) or item["state"].shape != (1, WIDTH) or len(images) != 3:
            raise ValueError(f"Unexpected XR1 sample from {path.name}")
        live = slots(params["action_schema"])[0] if "action_schema" in params else xr1.XR1_ACTION_INDICES
        if (not np.isfinite(action).all()
                or sorted(np.flatnonzero(mask[0]).tolist()) != sorted(live)):
            raise ValueError(f"Invalid XR1 action or mask from {path.name}")
        loaded[path.stem] = dict(image_size=list(images[0].size), live_action_dims=int(mask[0].sum()),
                                 max_abs_normalized_action=float(np.abs(action[mask.astype(bool)]).max()))
    return dict(statistics_max_error=errors, loader_samples=loaded)


def prepare_task(cfg, schema, output):
    """Run `prepare` for `rps prepare`: convert the output that the task's `data.roots` names, for `schema`.

    Raises:
        ValueError: If `data.roots` is not a single converter `data` directory or `data.cameras`
            differs from `CAMERAS`.
    """
    data = cfg["data"]
    validate_source_paths(data)
    roots = [Path(root) for root in data.get("roots") or []]
    if len(roots) != 1 or roots[0].name != "data":
        raise ValueError(f"XR1 preparation reads one converter output: set data.roots to [<dir>/data], the data "
                         f"directory of robot_policy_suite.data.arx_rosbag's output (got {data.get('roots')}); or "
                         "point upstream.xr1.data_config at an existing XR1 data config")
    if data.get("cameras") is not None and list(data["cameras"]) != list(CAMERAS):
        raise ValueError(f"XR1's prompt shows the cameras {list(CAMERAS)} in this order; set data.cameras to "
                         f"{list(CAMERAS)} (got {list(data['cameras'])})")
    return prepare(roots[0].parent, output, data.get("exclude_files") or [], [schema],
                   max_steps=cfg["train"]["max_steps"], task_config=cfg)


def prepare(source, output, exclude_files=(), schemas=None, videos=True, xr1_repo=None, max_steps=10000, *, task_config=None):
    """Write the XR1 layout of `source/data/*.json` to a new `output` directory.

    Args:
        source: Converter output directory holding `data/*.json`.
        output: New output directory.
        exclude_files: Listings of held-out episodes, one path per line; episodes are matched by
            file name.
        schemas: Action spaces to write configs and statistics for (default: all).
        videos: Check that every referenced video file exists.
        xr1_repo: XR1's code directory; if set, cross-check with XR1's own tooling.
        max_steps: `max_steps` written into the data configs.
        task_config: Resolved task config when called by `rps prepare`; it supplies the
            instructions (`data.prompt_source`) and the selection checks.

    Returns:
        The report also written to `report.json`.
    """
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"{output} exists; use a new output directory")
    data_dir = source / "data"
    if not data_dir.is_dir():
        raise ValueError(f"data.roots[0] ({data_dir}) is not an existing directory; set it to the converter's data directory")
    files = sorted(p for p in data_dir.glob("*.json") if p.is_file() and p.name not in {"conversion.json", "report.json"})
    if not files:
        raise ValueError(f"data.roots[0] ({data_dir}) holds no episode JSON files; use the converter's data directory")
    excluded = set()
    for listing in exclude_files:
        for line in Path(listing).read_text().splitlines():
            if line.strip():
                excluded.add(Path(line.strip()).name)
    excluded.intersection_update(f.name for f in files)
    train = [f for f in files if f.name not in excluded]
    if not train:
        raise ValueError("data.exclude_files leaves out every episode")
    schemas = list(schemas or [xr1.SCHEMA, *spaces.SCHEMAS])
    (output / "data").mkdir(parents=True)
    (output / "configs").mkdir()
    counts, native_chunks, native_states = {}, [], []
    xr1_statistics = xr1.SCHEMA in schemas
    space_chunks = {s: [] for s in schemas if s != xr1.SCHEMA}
    space_states = {s: [] for s in space_chunks}
    rows = []
    if task_config is not None:
        data = task_config["data"]
    for index, file in enumerate(train):
        source_episode = read_json(file)
        if task_config is not None:
            prompt = episode_prompt(source_episode, data, task_config["prompt"])
            rows.append(dict(source_episode=source_group(source_episode, file, data),
                             prompt=prompt, num_frames=int(source_episode["num_frames"])))
            source_episode["instruction"] = {"general": {"instruction": [prompt]}}
        episode = convert_episode(source_episode, videos, annotation=file)
        if task_config is not None:
            for camera in CAMERAS:
                views = episode["observations"][camera]
                if data.get("fps") is not None:
                    check_camera_fps(views, data["fps"], camera, file)
        target = output / "data" / file.name
        target.write_text(json.dumps(episode, ensure_ascii=False, separators=(",", ":")))
        counts[str(output / "data" / file.name)] = int(episode["num_frames"])
        if xr1_statistics:
            array = xr1.snapshot(episode, annotation=file)
            native_chunks.append(xr1.complete_chunks(array, HORIZON))
            native_states.append(array[:, :xr1.STATE_DIM])
        for schema in space_chunks:
            snapshot = spaces.snapshot(episode, schema)
            states, chunks = _space_windows(snapshot, HORIZON, schema)
            space_chunks[schema].append(chunks)
            space_states[schema].append(states)
        if (index + 1) % 20 == 0:
            print(f"XR1 preparation: {index + 1}/{len(train)} episodes", flush=True)
    if task_config is not None:
        check_selection(task_config["data"], rows)
    report = dict(source=str(source), output=str(output), horizon=HORIZON, episodes=len(train),
                  frames=sum(counts.values()), excluded=sorted(excluded), excluded_episodes=len(excluded),
                  action_excluded_dims={schema: sorted(set(range(WIDTH)) - set(
                      xr1.XR1_ACTION_INDICES if schema == xr1.SCHEMA else slots(schema)[0]))
                      for schema in schemas}, statistics={})
    if xr1_statistics:
        native, windows, constant = _moments(native_chunks, native_states, xr1.XR1_ACTION_INDICES)
        report["statistics"][xr1.SCHEMA] = dict(windows=windows, file="normalize.json", constant_state_slots=constant)
        (output / "normalize.json").write_text(json.dumps(native, indent=2))
    for schema in space_chunks:
        action_slots, state_slots = slots(schema)
        stats, windows, space_constant = _moments(space_chunks[schema], space_states[schema], action_slots,
                                                  spaces.STD_FLOOR)
        stats.update(action_schema=schema, action_slots=action_slots, state_slots=state_slots,
                     std_floor=spaces.STD_FLOOR)
        (output / f"normalize_{schema}.json").write_text(json.dumps(stats, indent=2))
        report["statistics"][schema] = dict(windows=windows, file=f"normalize_{schema}.json",
                                            constant_state_slots=space_constant)
    (output / "frame_counts.json").write_text(json.dumps(counts, sort_keys=True) + "\n")
    for schema in schemas:
        (output / "configs" / f"{schema}.yaml").write_text(
            "# @package _global_\n" + yaml.safe_dump(data_config(output, schema, max_steps), sort_keys=False))
    if xr1_repo and xr1_statistics:
        report["xr1_checks"] = _xr1_checks(Path(xr1_repo).resolve(), output, sorted((output / "data").glob("*.json")),
                                           native, constant)
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("episodes", "frames", "excluded_episodes")}), flush=True)
    return report


def main(argv=None):
    """Command line: write the XR1 layout of a converter output."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     epilog="Uses the instructions embedded in each source episode.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Directory with data/*.json")
    parser.add_argument("--output", required=True, help="New output directory")
    parser.add_argument("--exclude-file", action="append", default=[], help="Held-out annotation paths, one per line")
    parser.add_argument("--schemas", nargs="+", choices=[xr1.SCHEMA, *spaces.SCHEMAS])
    parser.add_argument("--max-steps", type=int, default=10000, help="Written into the data configs")
    parser.add_argument("--xr1-repo", help="XR1's xr1/ directory: recompute the statistics with its "
                        "tools/compute_normalize.py and load a sample per schema (needs XR1's Python)")
    parser.add_argument("--skip-video-check", action="store_true")
    args = parser.parse_args(argv)
    prepare(args.source, args.output, args.exclude_file, args.schemas, not args.skip_video_check,
            args.xr1_repo, args.max_steps)


if __name__ == "__main__":
    main()
