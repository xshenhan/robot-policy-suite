"""Convert ROS 2 (mcap) bags of an ARX dual-arm teleoperation recorder into MiBot JSON + mp4 episodes.

The recorder writes one `rosbag2_*` directory per recording, holding one `.mcap` file and the
recorder's `meta.json`. The topics and message fields read are listed in one block below
(`STATUS`, `SOURCE`, `CAMERAS`, `ARMS`, `FIELDS`, `TOOL_ROTATION`, `META`); adapt them, or write
a converter of your own, for another recorder: the episode format is in docs/data.md#episodes.

- Clock: every head-camera frame is one step (no resampling); `fps` is the nominal
  rate written to the videos. Wrist frames and the ~120 Hz status message are matched
  to each head frame by nearest header stamp.
- proprios: the measured joints (6 + gripper) and end-effector pose of each arm;
  actions: the commanded ones of the same status message. Grippers keep the driver's units.
- Segments: a bag is split wherever the active control source (`SOURCE`) changes; segment `k`
  becomes `<bag>_<k>.json` with `meta.dagger` (the source) and `meta.clip_offset` (its
  first head-camera frame). Only `src_teleop` segments are written by default.
- Rotations are in the robot SDK tool frame (`TOOL_ROTATION`), the frame the robot
  client reports at deployment.
- Frames before or after the common stream span with no match within MAX_SKEW are dropped.
  A gap inside that span rejects the bag. The last head frame is always omitted.
- Cameras: each observation carries `camera_intrinsic`, `camera_distortion` and
  `camera_driver` from the bag's `meta.json`.
- `instruction` is `{"general": {"instruction": [<--prompt>]}}` (docs/data.md#instructions).

These rules reproduce, frame by frame, an independent MiBot JSON conversion of the same
bags. RPS additionally cleans every segment by default (see
`robot_policy_suite.data.cleaning`): static frames are trimmed (an interior pause of 1.5 s or
more splits the segment into `<bag>_<k>_s<j>`) and fisheye views are rectified with the
recorded K/D to a 105-degree pinhole; the written intrinsics are then the rectified ones with
zero distortion. Use the same transform at deployment (`calibrated_fisheye` on the MiBot
client). Videos are all-keyframe H.264 so that training can seek to any frame. Use the RPS
environment's OpenCV, install `mcap` and `mcap-ros2-support` with pip, and provide `ffmpeg`
with libx264.

    python -m robot_policy_suite.data.arx_rosbag --input BAGS_DIR --output OUT_DIR \
        --task my_task --prompt "pick up the object"

Then point a task's `data.roots` at `OUT_DIR/data` and run `rps prepare`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from itertools import chain
from pathlib import Path

import numpy as np

from robot_policy_suite.data import cleaning

# What the converter reads from the recorder --------------------------------------------------------
STATUS = "/arx/dual_arm_status"  # both arms' measured and commanded state, ~120 Hz
SOURCE = "/arx_mux/activate_source"  # optional `data` string naming who drives the arms; else one segment
CAMERAS = {"ego": "/camera/head/color/image_rect_compressed",  # the head camera is the clock
           "wrist_left": "/camera/left/color/image_rect_compressed",
           "wrist_right": "/camera/right/color/image_rect_compressed"}
ARMS = {"left": "left_arm", "right": "right_arm"}  # attribute of each arm in a status message
# Attributes of one arm, (measured -> proprios, commanded -> actions): joints hold 6 arm joints
# then the gripper; poses are the end effector's geometry_msgs/Pose.
FIELDS = {"joints": ("joint_pos_status", "joint_pos_cmd"), "pose": ("end_pos_status", "end_pos_cmd")}
# Rotations are written in the robot SDK tool frame, the frame the robot client reports at
# deployment: R = R(pose quaternion) @ TOOL_ROTATION.
TOOL_ROTATION = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
META = "meta.json"  # recorder metadata: agent.collection.cameras (calibration), attribute, task
# ----------------------------------------------------------------------------------------------------
MAX_SKEW = 0.05  # seconds between a head frame and its matched message


def stamp(message):
    """Return a message's header stamp in seconds."""
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


def quat_to_rotm(q):
    """Return the row-major tool-frame rotation matrix (9 floats) of a geometry_msgs quaternion."""
    from scipy.spatial.transform import Rotation
    return (Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix() @ TOOL_ROTATION).reshape(9)


def read_bag(path):
    """Read the converter's topics from one mcap file.

    Returns:
        topic -> `[(stamp, message), ...]` sorted by header stamp.

    Raises:
        ValueError: If a required topic has no messages (`SOURCE` is optional).
    """
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    topics = set(CAMERAS.values()) | {STATUS, SOURCE}
    streams = {t: [] for t in topics}
    with open(path, "rb") as handle:
        reader = make_reader(handle, decoder_factories=[DecoderFactory()])
        for _, channel, _, decoded in reader.iter_decoded_messages(topics=sorted(topics)):
            streams[channel.topic].append((stamp(decoded), decoded))
    for topic, values in streams.items():
        if not values and topic != SOURCE:
            raise ValueError(f"{path}: no messages on {topic}")
        values.sort(key=lambda x: x[0])
    return streams


def nearest(times, query):
    """Return, for each query time, the index of the nearest sorted `times` entry and its distance."""
    times = np.asarray(times)
    index = np.clip(np.searchsorted(times, query), 1, len(times) - 1)
    left = times[index - 1]
    index = np.where(np.abs(query - left) <= np.abs(times[index] - query), index - 1, index)
    return index, np.abs(times[index] - query)


def arm_fields(message, measured):
    """Return each arm's joints, gripper, xyz and rotation of one status message, measured or commanded."""
    result = {}
    which = 0 if measured else 1
    for side, attr in ARMS.items():
        arm = getattr(message, attr)
        joints = np.asarray(getattr(arm, FIELDS["joints"][which]), np.float64)
        pose = getattr(arm, FIELDS["pose"][which])
        if joints.shape != (7,):
            raise ValueError("Expected 6 arm joints and a gripper per arm")
        result[f"{side}_arm_joint"] = joints[:6].tolist()
        result[f"{side}_gripper_pos"] = [float(joints[6])]
        result[f"{side}_ee_pos"] = [pose.position.x, pose.position.y, pose.position.z]
        result[f"{side}_ee_rotm"] = quat_to_rotm(pose.orientation).tolist()
    return result


def stack(frames):
    """Turn a list of per-frame dicts into a dict of per-field lists."""
    return {key: [frame[key] for frame in frames] for key in frames[0]}


def encode_video(images, target, fps, gop=1, maps=None):
    """Encode compressed images as an H.264 mp4 with ffmpeg.

    Args:
        images: Encoded image bytes, one per frame.
        target: Output video path.
        fps: Playback frame rate.
        gop: Keyframe interval; 1 makes every frame a keyframe.
        maps: Optional `cv2.remap` tables applied to each frame (fisheye rectification).

    Raises:
        RuntimeError: If ffmpeg fails.
    """
    import cv2

    decoded = (cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) for data in images)
    first = next(decoded)
    height, width = first.shape[:2]
    target.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
               "-preset", "medium", "-crf", "18", "-bf", "0", "-g", str(gop), "-pix_fmt", "yuv420p", str(target)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    try:
        for image in chain((first,), decoded):
            if maps is not None:
                image = cv2.remap(image, maps[0], maps[1], cv2.INTER_LINEAR)
            process.stdin.write(image.tobytes())
        process.stdin.close()
    except BaseException:
        process.kill()
        with suppress(OSError):
            process.stdin.close()
        raise
    finally:
        status = process.wait()
    if status != 0:
        raise RuntimeError(f"ffmpeg failed for {target}")


def calibration(source_meta, topic):
    """Return the recorded `meta.json` camera entry of `topic`, or None.

    The entry holds the distortion model, K, D (first four coefficients), size, radius and driver.
    """
    for entries in source_meta.get("agent", {}).get("collection", {}).get("cameras", {}).values():
        for entry in entries:
            if entry.get("topic") == topic:
                return dict(model=entry.get("distortion_model"), intrinsics=[float(v) for v in entry["intrix"]],
                            coefficients=[float(v) for v in entry["distortion_coeff"][:4]],
                            size=[int(v) for v in entry["resolution"]], radius=entry.get("radius"),
                            driver=entry.get("driver"))
    return None


def source_runs(clock, messages):
    """Split the head frames into runs of one control source.

    Each frame takes the latest `activate_source` value at or before it; without such
    messages the whole bag is one `src_teleop` run.

    Returns:
        `[(k, source, start, end), ...]` with frame ranges `[start, end)`.
    """
    if not messages:
        return [(0, "src_teleop", 0, len(clock))]
    times = np.array([t for t, _ in messages])
    index = np.maximum(np.searchsorted(times, clock, side="right") - 1, 0)
    labels = [messages[i][1].data for i in index]
    runs, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            runs.append((len(runs), labels[start], start, i))
            start = i
    return runs


def bag_time(name):
    """Return the episode's `time` field from a bag name.

    For example, `rosbag2_YYYY-MM-DD_hh_mm_ss_suffix` gives `YYYY-MM-DD_hh_mm_ss`; other names
    are returned unchanged.
    """
    parts = name.split("_")
    return "_".join(parts[1:5]) if len(parts) >= 5 else name


def convert(bag_dir, output, task, prompt, fps, video_prefix=None, trim_static=True, rectify=True,
            fov=cleaning.RECTIFIED_FOV_DEG, sources=("src_teleop",)):
    """Convert one bag directory into episodes under `output`.

    A source run needs at least two synchronized frames to be written, even with `--keep-static`.

    Args:
        bag_dir: A `rosbag2_*` directory holding one `.mcap` file and, optionally, `meta.json`.
        output: Output root; episodes go to `data/`, videos to `videos/<bag>/`.
        task: Task name recorded in each episode's `meta`.
        prompt: Instruction recorded in each episode.
        fps: Nominal head-camera frame rate in Hz.
        video_prefix: Directory the output will live at for training (default: `output`).
        trim_static: Trim static frames (`data.cleaning`).
        rectify: Rectify fisheye views.
        fov: Rectified horizontal field of view in degrees.
        sources: Control sources (`SOURCE` values) to keep.

    Returns:
        A per-bag summary: frame counts, dropped frames, skipped sources and written episodes.

    Raises:
        ValueError: If the bag is malformed, its streams do not overlap or leave a gap, or a
            camera lacks a fisheye calibration while `rectify` is set.
    """
    bag_dir, output = Path(bag_dir), Path(output).resolve()
    bags = sorted(bag_dir.glob("*.mcap"))
    if len(bags) != 1:
        raise ValueError(f"{bag_dir}: expected one mcap file, found {len(bags)}")
    name = bag_dir.name
    meta_path = bag_dir / META
    source_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    streams = read_bag(bags[0])
    clock = np.array([t for t, _ in streams[CAMERAS["ego"]]])
    status_times = [t for t, _ in streams[STATUS]]
    index, skew = nearest(status_times, clock)
    # The last head frame is never part of an episode.
    head_clock = clock
    clock, index, skew = clock[:-1], index[:-1], skew[:-1]
    spans = [(t[0][0], t[-1][0]) for t in (streams[STATUS], *(streams[topic] for topic in CAMERAS.values()))]
    inside = (clock >= max(a for a, _ in spans) - MAX_SKEW) & (clock <= min(b for _, b in spans) + MAX_SKEW)
    if not inside.any():
        raise ValueError(f"{name}: camera and status streams do not overlap; check the recording timestamps")
    camera_index, skews = {}, {"status": skew}
    bad = skew > MAX_SKEW
    for camera, topic in CAMERAS.items():
        times = np.array([t for t, _ in streams[topic]])
        camera_index[camera], skews[camera] = nearest(times, clock)
        bad |= skews[camera] > MAX_SKEW
    if (bad & inside).any():
        raise ValueError(f"{name}: {int((bad & inside).sum())} frames inside the episode have no message within "
                         f"{MAX_SKEW} s; check camera and status timestamps")
    first, last = map(int, np.flatnonzero(inside)[[0, -1]])
    last += 1
    dropped_sync = int(bad.sum())
    matched = {key: float(values[first:last].max()) for key, values in skews.items()}
    matched["edge_frames"] = dropped_sync
    selected, skipped, dropped_short_runs = [], [], []
    for k, source, start, end in source_runs(head_clock, streams[SOURCE]):
        lo, hi = max(start, first), min(end, last)
        if hi <= lo:
            continue
        if source not in sources:
            skipped.append(dict(segment=k, source=source, frames=hi - lo))
        elif hi - lo < 2:
            dropped_short_runs.append(dict(segment=k, source=source, frames=hi - lo))
        else:
            selected.append((k, source, lo, hi))
    static_total = dict(leading=0, middle=0, trailing=0)
    if not selected:
        return dict(name=name, frames=0, source_frames=0, dropped_sync_frames=dropped_sync,
                    static=static_total if trim_static else None, skipped_sources=skipped,
                    dropped_short_runs=dropped_short_runs, episodes=[])

    calib = {camera: calibration(source_meta, topic) for camera, topic in CAMERAS.items()}
    if rectify:
        for camera, cal in calib.items():
            if cal is None or cal["model"] != "fisheye":
                raise ValueError(f"{name}: {camera} has no fisheye calibration in {META}; use --keep-fisheye")
    maps, observation_meta = {}, {}
    for camera, cal in calib.items():
        if cal is None:
            observation_meta[camera] = {}
            continue
        fx, fy, cx, cy = cal["intrinsics"]
        intrinsic = dict(fx=round(fx, 2), fy=round(fy, 2), cx=round(cx, 2), cy=round(cy, 2), radius=cal["radius"])
        coefficient = cal["coefficients"]
        if rectify:
            width, height = cal["size"]
            map1, map2, target = cleaning.fisheye_maps(cal["intrinsics"], cal["coefficients"], width, height, fov)
            maps[camera] = (map1, map2)
            intrinsic = dict(fx=float(target[0, 0]), fy=float(target[1, 1]), cx=float(target[0, 2]), cy=float(target[1, 2]))
            coefficient = [0.0, 0.0, 0.0, 0.0]
        observation_meta[camera] = dict(crop_bbox=None, camera_intrinsic=intrinsic,
                                        camera_distortion=dict(coefficient=coefficient), camera_driver=cal["driver"])
    attribute = source_meta.get("attribute", {})
    results, source_frames = [], 0
    for k, source, lo, hi in selected:
        source_frames += hi - lo
        status = [streams[STATUS][i][1] for i in index[lo:hi]]
        proprios = stack([arm_fields(m, measured=True) for m in status])
        actions = stack([arm_fields(m, measured=False) for m in status])
        if trim_static:
            plan = cleaning.plan_segments(proprios, hi - lo, fps)
            pieces = [(p.start, p.end) for p in plan.segments]
            for key, value in dict(leading=plan.leading, middle=plan.middle, trailing=plan.trailing).items():
                static_total[key] += value
        else:
            pieces = [(0, hi - lo)]
        for j, (start, end) in enumerate(pieces):
            suffix = f"{k}" if len(pieces) == 1 else f"{k}_s{j}"
            episode_name, n = f"{name}_{suffix}", end - start
            observations = {}
            for camera, topic in CAMERAS.items():
                indices = camera_index[camera][lo + start:lo + end]
                images = [bytes(streams[topic][i][1].data) for i in indices]
                video = output / "videos" / name / f"{name}_{camera}_{suffix}.mp4"
                encode_video(images, video, fps, maps=maps.get(camera))
                recorded = Path(video_prefix) / video.relative_to(output) if video_prefix else video.resolve()
                observations[camera] = [{"path": str(recorded), "start": 0, "end": n, "fps": fps, **observation_meta[camera]}]
            episode = dict(
                dataset_field="mibot", trajectory_type="ongoing", time=bag_time(name),
                instruction={"general": {"instruction": [prompt]}},
                meta=dict(collector=attribute.get("collector"), task=task, date=attribute.get("collect_date"),
                          dagger=source, clip_offset=int(lo + start),
                          camera_type=f"fisheye undistorted, horizontal FoV={fov:g} deg" if rectify else "fisheye",
                          source=name, source_task=source_meta.get("task", {}).get("name"), segment=k,
                          static_split=None if len(pieces) == 1 else j, static_trimmed=trim_static,
                          clock="head camera header stamps", start_time=float(clock[lo + start]),
                          duration=float(clock[lo + end - 1] - clock[lo + start]), max_match_skew_s=matched,
                          state="joint_pos_status/end_pos_status", action="joint_pos_cmd/end_pos_cmd"),
                num_frames=n,
                observations=observations,
                proprios={key: values[start:end] for key, values in proprios.items()},
                actions={key: values[start:end] for key, values in actions.items()},
            )
            target = output / "data" / f"{episode_name}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(episode))
            results.append(dict(name=episode_name, frames=n, path=str(target.resolve()), skew=matched))
    return dict(name=name, frames=sum(r["frames"] for r in results), source_frames=int(source_frames),
                dropped_sync_frames=dropped_sync, static=static_total if trim_static else None, skipped_sources=skipped,
                dropped_short_runs=dropped_short_runs, episodes=results)


def main(argv=None):
    """Command line: convert every bag directory under `--input`, writing `conversion.json`."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--input", required=True, help="Directory holding one rosbag2_* directory per episode")
    p.add_argument("--output", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--fps", type=float, default=30.0,
                   help="Recorded head-camera frame rate (default: 30). Sets playback rate and trimming thresholds without resampling.")
    p.add_argument("--video-prefix", help="Absolute directory the output will live at when training (default: --output)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--keep-static", action="store_true", help="Do not trim static frames (source runs still need at least two synchronized frames)")
    p.add_argument("--keep-fisheye", action="store_true", help="Write raw fisheye frames (not recommended)")
    p.add_argument("--fov", type=float, default=cleaning.RECTIFIED_FOV_DEG, help="Rectified horizontal field of view")
    p.add_argument("--sources", nargs="+", default=["src_teleop"], help="activate_source values to keep")
    args = p.parse_args(argv)
    bags = sorted(d for d in Path(args.input).iterdir() if d.is_dir() and list(d.glob("*.mcap")))
    if not bags:
        raise SystemExit("No bag directories found")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    results, failures = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(convert, bag, output.resolve(), args.task, args.prompt, args.fps, args.video_prefix,
                               not args.keep_static, not args.keep_fisheye, args.fov, tuple(args.sources)): bag for bag in bags}
        for future, bag in futures.items():
            try:
                results.append(future.result())
                r = results[-1]
                print(f"converted {bag.name}: {r['frames']}/{r['source_frames']} frames kept in {len(r['episodes'])} episode(s)", flush=True)
            except Exception as error:  # noqa: BLE001 - reported in the summary and the exit status
                failures.append(dict(name=bag.name, error=str(error)))
                print(f"FAILED {bag.name}: {error}", flush=True)
    summary = dict(task=args.task, prompt=args.prompt, fps=args.fps, bags=len(results),
                   episodes=sum(len(r["episodes"]) for r in results), frames=sum(r["frames"] for r in results),
                   source_frames=sum(r["source_frames"] for r in results),
                   dropped_sync_frames=sum(r["dropped_sync_frames"] for r in results), trim_static=not args.keep_static,
                   rectified_fov_deg=None if args.keep_fisheye else args.fov, failures=failures, results=results)
    (output / "conversion.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("bags", "episodes", "frames", "source_frames", "failures")}))
    if not summary["episodes"]:
        raise SystemExit("No episodes converted. Check conversion.json, --sources and --keep-static.")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
