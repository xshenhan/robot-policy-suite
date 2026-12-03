# Data

This page describes the episode format, the data keys of the task YAML, the action spaces and
normalization, and the output of `rps prepare`.

## Episodes

RPS reads episodes in the MiBot JSON format (`data.format: mibot_json`). Manifests reference the
source media. The LeRobot and GR00T exports re-encode the videos, as do the WALL and LingBot exports
for the six joint and end-effector spaces. For `ee6d20_anchor`, the WALL and LingBot exports link to
the re-encoded LeRobot videos. Each episode has the following layout:

```text
num_frames: N
proprios / actions:                          # measured state / commanded targets
  left_ee_pos, right_ee_pos: [N, 3]          # metres, in each arm's own base frame
  left_ee_rotm, right_ee_rotm: [N, 9]        # row-major matrices in each arm's own base frame
  left_gripper_pos, right_gripper_pos: [N, 1]
  left_arm_joint, right_arm_joint: [N, 6]    # required for joint spaces; see XR1 below
observations:
  ego / wrist_left / wrist_right:
    - {path: /absolute/video.mp4, start: 0, end: N, fps: 30}
instruction: {"general": {"instruction": ["<text>"]}}   # with prompt_source: xr1
meta: {dagger: src_teleop, ...}
```

If the demonstrations are recorded in a shared frame, the converter must transform the measured
and commanded positions and rotations into each arm's own base frame before `rps prepare` runs.

For `ee6d20_anchor`, `ee_*`, `joint_*` and `xr1_arms_delta14`, both `proprios` and `actions` must
contain positions, rotation matrices and grippers. The `joint_*` spaces additionally require six
joints per arm in both groups. The end-effector spaces may omit joints in the RPS manifest layout.
The `xr1_arms_delta14` manifest additionally requires measured arm joints (one to seven per arm).
[XR1 upstream preparation](xr1.md#prepare) requires arm joint fields in both groups for every schema.

### Converting ARX recordings

`python -m robot_policy_suite.data.arx_rosbag` converts ROS 2 bags from an ARX dual-arm
teleoperation recorder into RPS episodes. `--input` points to a directory with one subdirectory per
recording (typically `rosbag2_*`), each containing one `.mcap` file and its `meta.json` sidecar.
For the default rectification, `meta.json` needs an entry for each camera under
`agent.collection.cameras` (a mapping from camera groups to lists of entries) with:

- `topic` matching the bag topic, one of `/camera/{head,left,right}/color/image_rect_compressed`
- `distortion_model: fisheye`
- `intrix` as `[fx, fy, cx, cy]`, `distortion_coeff` with the four fisheye coefficients first,
  and `resolution` as `[width, height]`

`radius` and `driver` are optional. The converter requires `mcap` and `mcap-ros2-support` in the
RPS environment and `ffmpeg` with `libx264` on the `PATH`.

```bash
python -m pip install mcap mcap-ros2-support
python -m robot_policy_suite.data.arx_rosbag --input /path/to/recordings \
  --output /path/to/episodes --task my_task --prompt "Put the object in the box." --fps "$RECORDED_FPS"
```

`RECORDED_FPS` is the recorded frame rate of the head camera. The converter uses it for video
timing and does not resample. By default it keeps `src_teleop` runs and treats bags without source
messages as teleoperation. `--sources src_teleop src_infer` keeps both labels, and `--keep-static`
retains pauses. The conversion results are written to `conversion.json`.

In the task YAML, point `data.roots` to the `data/` directory of the output, set
`data.rectify: false` for the converted 105° pinhole videos, and set
`data.client_distortion_mode: calibrated_fisheye`. Live camera frames must use the same calibration
and horizontal field of view.

For both measured and commanded poses, the converter stores `R_train = R_ARX @ T`, with
`T = [[0,0,1],[0,-1,0],[1,0,0]]`; positions are unchanged. A controller that uses raw ARX poses
must post-multiply measured rotations by `T` and post-multiply absolute target rotations by `T.T`
before sending them to the robot. For a controller that exchanges raw poses with RPS,
`--client-tool-rotation '[[0,0,1],[0,-1,0],[1,0,0]]'` makes the server apply both conversions. A
controller that already uses the SDK tool frame uses the training rotations directly.

## Task keys

The table lists the keys under `data:` in the task YAML. Exactly one of `data.roots`,
`data.source_manifest` and `data.quality_report` must be set.

| Key | Meaning |
| --- | --- |
| `roots` / `source_manifest` / `quality_report` | where episodes come from (directories, a list with `episodes` or `kept[].target`, or `ok: true` rows) |
| `exclude_files` | files listing held-out episodes, one per line; use absolute annotation paths for the RPS manifest builder |
| `exclude_dates`, `dagger_modes`, `min_frames` | skip date directories, keep only episodes whose `meta.dagger` is listed, skip short episodes |
| `expected_episodes`, `expected_frames`, `expected_camera_type` | fail when the selection differs. `expected_episodes` counts episodes after selection |
| `cameras`, `fps`, `image_size` | camera names, rate and training resolution (see [cameras](#cameras)) |
| `action_schema` | required [action space](#action-spaces) |
| `compile_arrays` | write a NumPy array per episode for `ee6d20_anchor` manifests in the RPS layout |
| `tail_policy` | `ee6d20_anchor` only, see [episode ends](#episode-ends) |
| `normalization` | `q01_q99` or `mean_std`, see [normalization](#normalization) |
| `prompt_source`, `prompt_key`, `source_episode_key` | per-episode instructions, see [instructions](#instructions) |
| `frame_cache` | pre-decoded frames for the RPS training loop. Set the cache root before `rps prepare` and run `python -m robot_policy_suite.data.frame_cache --manifest PREPARED/manifest.json` before training. The command uses the recorded `data.image_size` and `data.frame_cache`, with `--size HEIGHT WIDTH` and `--output DIR` as overrides. A missing cache entry warns once and decodes the video |
| `video_path_rewrite`, `export_workers`, `robot_type` | video relocation, export parallelism, LeRobot `meta/info.json` `robot_type` (default `mibot_dual_arm`; the bundled trainers do not select on it) |
| `format`, `rectify` | only `mibot_json` and `false` are supported; rectify fisheye views during conversion |

## Cameras

OpenPI, XR1 and LingBot read exactly the cameras `ego`, `wrist_left` and `wrist_right` (XR1 and
LingBot in this order). For WALL, set the `data.key_mappings.camera` keys in its recipe to
`observation.images.<camera>`, in `data.cameras` order. `data.fps` is the recorded video rate.

## Action spaces

`data.action_schema` in the task YAML selects the action space; `data/action_spaces.py` holds
the definitions summarized below. For an observation at frame t, a[t+k] are the commanded targets
and s[t] is the measured state. The action and state columns give the vector dimensions.

| Action space | Action | State | Action row k |
| --- | --- | --- | --- |
| `ee6d20_anchor` | 20 | 20 | end-effector a[t+k]; xyz minus s[t]'s xyz, rotation and gripper absolute |
| `xr1_arms_delta14` | 14 | 60 | per arm a[t+k] relative to the measured pose at t, in that pose's own frame (xyz, axis-angle), gripper difference; XR1's 60D joint state |
| `joint_abs` / `joint_rel` / `joint_delta` | 14 | 14 | a[t+k]; a[t+k] - s[t]; a[t+k] - a[t+k-1] with a[t-1] := s[t] |
| `ee_abs` / `ee_rel` / `ee_delta` | 20 | 20 | as the joint spaces; xyz differences in each arm's base frame, rotations R_ref^T R |

End-effector vectors are `[xyz, rotation 6D, gripper]` per arm, where rotation 6D is the first two
columns of the rotation matrix. Grippers are absolute except in `xr1_arms_delta14`, whose "delta" is
relative to the anchor; the `*_delta` spaces are per-step differences.

Episodes without `waist_pos` receive a zero waist in the XR1 state. `xr1_arms_delta14` rejects
episodes that command the waist or base unless XR1's converter masked them (`action_excluded_dims`).

## Episode ends

Action chunks near the end of an episode extend past its last frame. Each trainer handles them as
follows:

| Trainer | Chunks past the episode end |
| --- | --- |
| RPS training loop (except LeRobot models), `ee6d20_anchor` | `tail_policy: complete` (default): only complete windows; `masked_repeat`: repeat the last target, masked from the loss |
| RPS training loop (except LeRobot models), other spaces | always `masked_repeat` |
| RPS training loop, LeRobot π0, π0.5 and SmolVLA | only complete chunks contribute to the loss |
| OpenPI (JAX and PyTorch) | repeat the last target, unmasked, as LeRobot |
| GR00T | complete windows only |
| WALL / LingBot | each loader's own (LingBot masks, WALL trains on the repeat) |

WALL, LingBot and GR00T retain episodes shorter than the prediction horizon, subject to
`data.min_frames`. A GR00T export requires at least one complete action window in the dataset to
compute relative statistics.

## Normalization

`data.normalization` selects the normalization of the RPS training loop.

- `q01_q99` (default): the 1st and 99th percentiles map to `[-1, 1]`. `normalize.json` records
  `clip_action: true`, which clips states as well as actions, sets dimensions that are constant in
  training to 0 and keeps inverse-normalized predictions within q01/q99. Files written before this
  key was introduced keep unclipped action targets.
- `mean_std`: standardization with a std floor of `1e-2` for `ee6d20_anchor` and `1e-4`
  (`std_floor`) for the joint and end-effector spaces. States are clipped to their training
  q01/q99; actions are not.

`rps prepare --max-samples` caps the number of seeded anchors sampled for `ee6d20_anchor`
normalization (default 100,000); the other spaces use every anchor. `xr1_arms_delta14` always uses
XR1's statistics: per-horizon action mean/std over every complete window (std + `1e-6`) and state
q01/q99 over every frame. Upstream trainers compute their own statistics. The LingBot launcher sets
every `data.norm_type` entry of the recipe from the task's `data.normalization` (`q01_q99` by
default), mapping `q01_q99` to `bounds_99` and `mean_std` to `meanstd`. See
[LingBot](upstream-trainers.md#lingbot).

## Instructions

`data.prompt_source` selects the instruction for each episode:

- `task` (default) trains every episode with the task prompt.
- `field` reads the string at `prompt_key`.
- `xr1` reads the episode's `instruction`, either `{"general": {"instruction": [text]}}` or XR1's
  conversation layout, with exactly one whole-episode instruction. The value is named after XR1's
  layout.

`data.source_episode_key` optionally names a dotted path that holds a nonempty source ID in every
episode, such as `meta.source` for the output of the ARX converter. Segments with the same ID must
share an instruction.

## What `rps prepare` writes

`rps prepare --task T --policy P --output DIR` is the single entry point for data preparation. It
writes `PREPARED.json` and the data the selected trainer reads:

| Trainer | Prepared data |
| --- | --- |
| RPS training loop | `manifest.json`, `normalize.json` |
| OpenPI JAX, `ee6d20_anchor` / `xr1_arms_delta14` | `manifest.json` of [N, 112] arrays |
| OpenPI JAX or PyTorch, joint/end-effector spaces | `manifest.json` of [N, 68] arrays |
| OpenPI PyTorch, `ee6d20_anchor` | `lerobot/` |
| GR00T | `groot/` |
| WALL, LingBot | `wall/` or `lingbot/` (`ee6d20_anchor`: converted from `lerobot/`) |
| XR1 | `xr1/` (XR1's JSON layout, statistics and data configs) |

Pass this directory to `rps train --data DIR`. `data.min_frames` filters out short episodes. By
default, complete-window RPS training with `ee6d20_anchor` uses episodes with at least
`policy.horizon` frames. A different dataset must be prepared into a new output directory.

`rps export` runs individual exports; see [upstream trainers](upstream-trainers.md).
