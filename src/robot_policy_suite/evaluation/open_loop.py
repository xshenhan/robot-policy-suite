"""Open-loop evaluation: replay recorded episodes through a checkpoint and score its plans.

    python -m robot_policy_suite.evaluation.open_loop --checkpoint RUN_DIR/step_010000 \\
        --manifest HELD_OUT/manifest.json --output OUT [--episodes 8] [--stride 5]

The checkpoint loads with `serve.runtime.Runtime`, as in `rps serve`, and every anchor frame becomes
the sample the server builds from a robot observation (`Runtime.sample`): the measured model state,
one frame per training camera at the model's input size, and the episode's prompt. Frames come
from an `rps prepare` manifest in the checkpoint's action space (`--manifest`; held-out episodes,
or the training manifest, which overstates accuracy), read by the training dataset class, or for
`ee6d20_anchor` checkpoints from an RPS LeRobot export (`--dataset`).

Predicted and recorded actions are both turned into absolute targets (around the measured state;
for `xr1_arms_delta14` around the measured end-effector poses) and compared over the checkpoint's
execution horizon, per arm:

- joint spaces: mean absolute arm-joint error (rad) and gripper error
- end-effector spaces, `ee6d20_anchor` and `xr1_arms_delta14`: position (mm), geodesic rotation
  (deg) and gripper error

A "hold the current measured pose" baseline is scored alongside, so a wiring error in rotation,
packing or normalization shows as an error near or above it. Steps past an episode's end are
excluded. Both readers use complete training-horizon windows for `ee6d20_anchor`; other manifest
action spaces use all anchors, with the steps past the episode's end masked. `progress.json` is
written every `PROGRESS_EVERY` anchors and at completion; `summary.json` (means, and means per
executed step) and `anchors.jsonl` (one row per anchor) are written at the end.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from robot_policy_suite.config import write_json
from robot_policy_suite.data import actions as anchor_space
from robot_policy_suite.data import spaces, xr1
from robot_policy_suite.data.geometry import matrix_from_rot6d
from robot_policy_suite.serve.layouts import (
    EE_ARM_START,
    JOINT_ARM_START,
    POSITION,
    Layout,
)

PROGRESS_EVERY = 20  # Anchors between progress.json updates.


@dataclass
class Anchor:
    """One evaluation point: a recorded observation and the actions recorded after it."""

    episode: str
    frame: int
    state: np.ndarray        # model state at the anchor
    images: dict             # camera -> RGB uint8 frame
    prompt: str
    actions: np.ndarray      # recorded actions [H, D] in the checkpoint's action space
    valid: np.ndarray        # [H] True for steps inside the episode
    pose: np.ndarray = None  # xr1_arms_delta14: measured end-effector poses [26]


def absolute(schema, state, actions, pose=None):
    """Convert action rows to absolute joint [H, 14] or end-effector [H, 20] vectors."""
    actions = np.asarray(actions, np.float32)
    if schema == xr1.SCHEMA:
        return xr1.end_effector(xr1.decode(pose, actions))
    if schema == anchor_space.SCHEMA:  # Positions are relative to the state; rotations and grippers absolute.
        result = actions.copy()
        for start in EE_ARM_START.values():
            result[:, start:start + 3] += np.asarray(state, np.float32)[start:start + 3]
        return result
    return spaces.decode(schema, state, actions)


def hold(schema, state, pose, horizon):
    """Return the "hold the current measured pose" baseline as `horizon` absolute vectors."""
    return np.tile(xr1.end_effector(pose) if schema == xr1.SCHEMA else np.asarray(state, np.float32), (horizon, 1))


def errors(schema, predicted, target, valid):
    """Return per-arm errors between absolute joint [H, 14] or end-effector [H, 20] vectors, over valid steps.

    Keys are `<side>/joint_rad` and `<side>/gripper` for joint spaces, and `<side>/position_mm`,
    `<side>/rotation_deg` (geodesic angle) and `<side>/gripper` for end-effector spaces; each value
    holds one error per valid step.
    """
    result = {}
    if Layout(schema).kind == "joint":
        for side, start in JOINT_ARM_START.items():
            result[f"{side}/joint_rad"] = np.abs(predicted[:, start:start + 6] - target[:, start:start + 6]).mean(-1)[valid]
            result[f"{side}/gripper"] = np.abs(predicted[:, start + 6] - target[:, start + 6])[valid]
        return result
    for side, start in EE_ARM_START.items():
        position = slice(start + POSITION.start, start + POSITION.stop)
        result[f"{side}/position_mm"] = (np.linalg.norm(predicted[:, position] - target[:, position], axis=-1) * 1000)[valid]
        relative = np.swapaxes(matrix_from_rot6d(target[:, start + 3:start + 9]), -1, -2) @ \
            matrix_from_rot6d(predicted[:, start + 3:start + 9])
        cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
        result[f"{side}/rotation_deg"] = np.degrees(np.arccos(cosine))[valid]
        result[f"{side}/gripper"] = np.abs(predicted[:, start + 9] - target[:, start + 9])[valid]
    return result


def measured_pose(data, index):
    """Measured XR1 end-effector poses [26] at a dataset sample."""
    row, frame = data.locate(index)
    if row.get("array_path"):
        return np.array(np.load(row["array_path"], mmap_mode="r", allow_pickle=False)[frame, xr1.MEASURED_POSE],
                        np.float32)
    return xr1.snapshot(data.episode(row))[frame, xr1.MEASURED_POSE]


def chosen(count, episodes):
    """Return `episodes` evenly spaced indices out of `count`, or all of them for 0."""
    if episodes <= 0 or episodes >= count:
        return range(count)
    return np.unique(np.linspace(0, count - 1, episodes).round().astype(int))


def anchor_stop(frames, horizon, schema):
    """Number of anchor frames in an episode; `ee6d20_anchor` needs a complete `horizon`-frame window from each."""
    return frames - horizon + 1 if schema == anchor_space.SCHEMA else frames


def manifest_samples(manifest, cfg, image_size, episodes, stride):
    """Yield the anchors of an `rps prepare` manifest, read by the training dataset class."""
    from robot_policy_suite.data.dataset import RobotDataset
    # The full training horizon, so the targets cover what the policy predicts; scoring slices it.
    data = RobotDataset(manifest, cfg["policy"]["horizon"], image_size)
    schema = cfg["data"].get("action_schema", anchor_space.SCHEMA)
    starts = [0, *data.ends[:-1]]
    stops = [anchor_stop(row["num_frames"], data.horizon, schema) for row in data.rows]
    eligible = [row for row, stop in enumerate(stops) if stop > 0]
    for index in chosen(len(eligible), episodes):
        row = eligible[index]
        stop = stops[row]
        for frame in range(0, stop, stride):
            index = starts[row] + frame
            raw = data.raw(index)
            mask = raw.get("action_mask")
            valid = np.ones(len(raw["action"]), bool) if mask is None else np.asarray(mask).any(-1).astype(bool)
            yield Anchor(Path(data.rows[row]["path"]).stem, frame, np.asarray(raw["state"], np.float32),
                         {camera: frames[-1] for camera, frames in raw["images"].items()}, raw["prompt"],
                         np.asarray(raw["action"], np.float32), valid,
                         measured_pose(data, index) if data.schema == xr1.SCHEMA else None)


class Videos:
    """Sequential video decoder for one episode's cameras; frames must be requested in increasing order."""

    def __init__(self, root, info, episode, cameras):
        import cv2
        self.cv2, self.captures, self.position, self.frames = cv2, {}, {}, {}
        for camera in cameras:
            path = root / info["video_path"].format(episode_chunk=episode // info["chunks_size"],
                                                    video_key=f"observation.images.{camera}", episode_index=episode)
            self.captures[camera], self.position[camera] = cv2.VideoCapture(str(path)), -1
            if not self.captures[camera].isOpened():
                raise FileNotFoundError(path)

    def frame(self, camera, index):
        """Return frame `index` of `camera` as RGB, decoding forward from the last frame read."""
        capture = self.captures[camera]
        while self.position[camera] < index:
            ok, bgr = capture.read()
            if not ok:
                raise ValueError(f"Video ended before frame {index} ({camera})")
            self.position[camera] += 1
            self.frames[camera] = bgr
        return self.cv2.cvtColor(self.frames[camera], self.cv2.COLOR_BGR2RGB)


def export_samples(dataset, cfg, image_size, episodes, stride):
    """Yield the anchors of an RPS LeRobot export of `ee6d20_anchor` data (absolute 20D state and action).

    Recorded positions are made relative to the anchor state's positions, as `ee6d20_anchor` actions are.
    """
    import pyarrow.parquet as pq
    if cfg["data"].get("action_schema", anchor_space.SCHEMA) != anchor_space.SCHEMA:
        raise ValueError("--dataset reads ee6d20_anchor exports; use --manifest for other action spaces")
    root = Path(dataset).resolve()
    info = json.loads((root / "meta/info.json").read_text())
    tasks = {r["task_index"]: r["task"] for r in map(json.loads, (root / "meta/tasks.jsonl").read_text().splitlines())}
    horizon = cfg["policy"]["horizon"]
    eligible = [row["episode_index"] for row in map(json.loads, (root / "meta/episodes.jsonl").read_text().splitlines())
                if anchor_stop(row["length"], horizon, anchor_space.SCHEMA) > 0]
    for index in chosen(len(eligible), episodes):
        episode = eligible[index]
        path = root / info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)
        table = pq.read_table(path, columns=["observation.state", "action", "task_index"])
        states = np.asarray(table["observation.state"].to_pylist(), np.float32)
        recorded = np.asarray(table["action"].to_pylist(), np.float32)
        prompt = tasks[int(table["task_index"][0].as_py())]
        videos = Videos(root, info, episode, cfg["data"]["cameras"])
        for frame in range(0, anchor_stop(len(states), horizon, anchor_space.SCHEMA), stride):
            images = {camera: videos.frame(camera, frame) for camera in cfg["data"]["cameras"]}
            target = recorded[frame:frame + horizon].copy()
            for start in EE_ARM_START.values():
                target[:, start:start + 3] -= states[frame, start:start + 3]
            yield Anchor(f"episode_{episode:06d}", frame, states[frame], images, prompt, target,
                         np.ones(horizon, bool))


def summarize(records):
    """Return the mean of each error, and its mean per executed step (valid steps form a prefix of the plan)."""
    result = {"anchors": len(records)}
    groups = {source: [record[source] for record in records] for source in ("policy", "hold")}
    for source, scored in groups.items():
        for key in sorted({k for metrics in scored for k in metrics}):
            values = np.concatenate([metrics[key] for metrics in scored])
            result[f"{source}/{key}"] = float(values.mean()) if len(values) else None
            width = max(len(metrics[key]) for metrics in scored)
            sums, counts = np.zeros(width), np.zeros(width)
            for metrics in scored:
                v = np.asarray(metrics[key], np.float64)
                sums[:len(v)] += v
                counts[:len(v)] += 1
            result[f"{source}/{key}/by_step"] = (sums / np.maximum(counts, 1)).round(6).tolist()
    return result


def score(runtime, anchor):
    """Score one anchor: policy and hold-baseline errors, plus the prediction's latency in seconds."""
    schema, horizon = runtime.schema, runtime.execution_horizon
    recorded, valid = anchor.actions[:horizon], anchor.valid[:horizon]
    steps = int(valid.sum())
    target = absolute(schema, anchor.state, recorded[:steps], anchor.pose)
    baseline = errors(schema, hold(schema, anchor.state, anchor.pose, steps), target, valid[:steps])
    started = time.monotonic()
    frames = runtime.model_frames(anchor.images)
    sample = runtime.sample(anchor.state, frames, anchor.prompt)
    predicted = runtime.predict(sample)
    latency = time.monotonic() - started
    prediction = absolute(schema, anchor.state, predicted[:steps], anchor.pose)
    return dict(policy=errors(schema, prediction, target, valid[:steps]), hold=baseline, latency_s=latency)


def main(argv=None):
    """Command-line entry point; see the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="As for rps serve")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", help="`rps prepare` manifest in the checkpoint's action space")
    source.add_argument("--dataset", help="RPS LeRobot export of ee6d20_anchor data")
    parser.add_argument("--output", required=True, help="Directory for progress.json, summary.json, anchors.jsonl")
    parser.add_argument("--episodes", type=int, default=0, help="Evenly spaced episodes to replay (default 0: all)")
    parser.add_argument("--stride", type=int, default=5, help="Frames between anchors (default 5)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--experiment-dir", help="Directory with the run's experiment.json, as for rps serve")
    parser.add_argument("--pretrained", help="OpenVLA base weights, as for rps serve")
    parser.add_argument("--relocate", action="append", default=[], metavar="KEY=PATH",
                        help="Recorded asset path to replace, as models.<name>.relocate")
    args = parser.parse_args(argv)

    from robot_policy_suite.config import use_cache_env
    from robot_policy_suite.serve.runtime import Runtime, find_experiment_dir
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # The same cache placement as `rps serve`, so tokenizer and backbone caches resolve identically.
    use_cache_env(find_experiment_dir(args.checkpoint, args.experiment_dir), keep_existing=True)
    started = time.monotonic()
    runtime = Runtime(args.checkpoint, args.device, args.pretrained, args.experiment_dir,
                      dict(item.split("=", 1) for item in args.relocate))
    load_seconds = time.monotonic() - started
    warm_up_seconds = runtime.warm_up()  # As `rps serve` does, so anchors are timed after compilation.
    cfg = runtime.cfg
    samples, source_path = (manifest_samples, args.manifest) if args.manifest else (export_samples, args.dataset)
    anchors = samples(source_path, cfg, runtime.image_size, args.episodes, args.stride)
    header = dict(policy=cfg["policy"]["name"], checkpoint=str(runtime.checkpoint), action_schema=runtime.schema,
                  source=str(Path(source_path).resolve()), stride=args.stride,
                  execution_horizon=runtime.execution_horizon, load_seconds=load_seconds,
                  warm_up_seconds=warm_up_seconds)
    records, rows = [], []
    for anchor in anchors:
        record = score(runtime, anchor)
        records.append(record)
        rows.append(dict(episode=anchor.episode, anchor=anchor.frame, latency_s=record["latency_s"],
                         **{f"{s}/{k}": float(v.mean()) for s in ("policy", "hold")
                            for k, v in record[s].items() if len(v)}))
        if len(records) % PROGRESS_EVERY == 0:
            write_json(output / "progress.json", dict(header, **summarize(records)))
    if not records:
        raise ValueError("No anchors to evaluate")
    summary = dict(header, mean_latency_s=float(np.mean([r["latency_s"] for r in records])), **summarize(records))
    write_json(output / "summary.json", summary)
    (output / "anchors.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_json(output / "progress.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
