# XR1

[XR1](https://github.com/XiaomiRobotics/Xiaomi-Robotics-1) is trained with its upstream trainer
(`tools/train.py`, DeepSpeed) and served through `rps serve`. This page covers the environment,
data preparation, action spaces, training and serving.

## Environment

```bash
bash envs/setup.sh xr1 ~/rps-envs/xr1
source ~/rps-envs/xr1/venv/bin/activate
```

Set `backends.xr1.repo` to the nested `~/rps-envs/xr1/src/xr1/xr1` directory printed by setup.
Training and serving require the `Qwen/Qwen3-VL-4B-Instruct` processor. For pretrained
initialization, set `XR1_PRETRAINED` to `model_states.pt` from
[Xiaomi-Robotics-1-5B](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-5B). For
random initialization, set `policy.init: scratch` and leave `policy.pretrained` unset.

## Prepare

Copy [task.example.yaml](../configs/tasks/task.example.yaml) to `configs/tasks/my_task.yaml`, set
`DATA_ROOT` to the converter output and `PREPARED` to a new output directory. A task for XR1's
native action space looks as follows:

```yaml
task: my_task
prompt: put the object into the box
data:
  action_schema: xr1_arms_delta14
  roots: ["${DATA_ROOT}/data"]
  # exclude_files: ["${DATA_ROOT}/holdout.txt"]
  cameras: [ego, wrist_left, wrist_right]
  fps: 30  # Set to the recorded frame rate.
  native_image_size: [720, 960]  # Set to the recorded height and width.
  rectify: false
  client_distortion_mode: calibrated_fisheye
```

To hold out episodes, list one episode JSON path per line in `$DATA_ROOT/holdout.txt`.

```bash
rps prepare --task configs/tasks/my_task.yaml --policy configs/policies/xr1.yaml --output "$PREPARED"
```

`rps prepare` writes `$PREPARED/xr1/` with `data/*.json` (referencing the source videos),
`frame_counts.json`, `normalize.json` or `normalize_<space>.json`, `configs/<schema>.yaml` and
`report.json`. The task must satisfy the following:

- `data.roots` is the `data/` directory of one converter output. Held-out paths match by file name.
- `data.cameras` is `[ego, wrist_left, wrist_right]`, `data.native_image_size` is the recorded
  `[height, width]`, and `data.fps` is the recorded frame rate.
- `data.format` is `mibot_json` and `data.rectify` is `false`. XR1 reads the task's
  [instruction settings](data.md#instructions).
- Both `proprios` and `actions` include arm joints, end-effector poses and grippers. Arms-only
  episodes are recorded with a zero or absent waist and zero or absent base commands.

Alternatively, XR1 data configs can be generated directly from the episodes. Export `XR1_DATA`
with the path to a new output directory;
`python -m robot_policy_suite.data.xr1_native --source "$DATA_ROOT" --output "$XR1_DATA"` generates
XR1 data configs for all schemas from the instruction embedded in each episode. For a task with
`data.action_schema: xr1_arms_delta14`, for example, set the following in the policy YAML and run
the training command below without `--data`:

```yaml
upstream:
  xr1:
    data_config: "${XR1_DATA}/configs/xr1_arms_delta14.yaml"
```

When run with XR1's Python and `--xr1-repo "$XR1_REPO"` pointing to the XR1 code directory, the
command also recomputes the `xr1_arms_delta14` statistics with XR1's `tools/compute_normalize.py`
and loads one sample per schema through the data modules.

## Action spaces

XR1 trains on its native action space and on the six shared spaces:

| Schema | XR1 support |
|---|---|
| `xr1_arms_delta14` | XR1's own action: local-frame xyz and axis-angle deltas plus delta gripper, relative to the observation. |
| `joint_abs`, `joint_delta`, `joint_rel`, `ee_abs`, `ee_delta`, `ee_rel` | The [RPS action spaces](data.md), placed in XR1's 60D state and action vectors. |

Use `policy.n_obs_steps: 1` and `policy.horizon: 30`, and set `policy.execution_horizon` between
1 and 30 (default 30).

## Train

Create the site directory, copy [site.example.yaml](../configs/sites/site.example.yaml), fill in
`training` and `backends.xr1`, and set `RUN` to the training output directory before launching:

```bash
mkdir -p configs/sites/local
cp configs/sites/site.example.yaml configs/sites/local/site.yaml
# Edit site.yaml before training.
rps train --task configs/tasks/my_task.yaml --policy configs/policies/xr1.yaml \
  --site configs/sites/local/site.yaml --data "$PREPARED" --output "$RUN"
```

`train.batch_size` is per GPU, and `train.global_batch_size` must equal nodes × GPUs per node ×
batch size × `gradient_accumulation`. `train.learning_rate` is the peak of XR1's cosine schedule
(`min_learning_rate` defaults to half of it); `save_interval` is in steps. `--dry-run` prints the
command. To use an existing XR1 data config, set `upstream.xr1.data_config` in the policy YAML and
omit `--data`; the data config must match the task's action schema.

XR1 runs from a source snapshot at `$RUN/code` and saves its resolved `config.py` and checkpoints
(`epoch=0-step=N.ckpt`, `last.ckpt`) in `$RUN/outputs/project_rps/<run name>/`, where
`<run name>` is the last component of `$RUN`. Rerunning the command resumes from the newest
checkpoint with `COMPLETED.json`. Metrics are written to `$RUN/outputs/metrics/metrics.csv` and
caches to `$RUN/cache/`. Setting `HF_HOME` under `backends.xr1.env` reuses an existing Hugging Face
download.

## Serve

Run the server in XR1's environment:

```bash
rps serve --checkpoint "$RUN/outputs/project_rps/$(basename "$RUN")/last.ckpt" --transport zmq
```

`rps serve` finds `$RUN/experiment.json` above the checkpoint and reproduces XR1's own
preprocessing: the image resize, the three-view prompt, and the statistics, action mask and
excluded dimensions of the checkpoint's data config.

When moving a checkpoint, keep its saved `config.py` beside the checkpoint directory and
`COMPLETED.json` inside it, also when `experiment.json` is loaded through `--experiment-dir`. For
automatic discovery, keep `experiment.json` in an ancestor directory. If an absolute
`normalize_path` no longer resolves, copy the training statistics beside `config.py` under the
original file name; for a relative `normalize_path`, copy them to that path relative to the
directory of `config.py`. The serving execution horizon must not exceed the trained action length
of the checkpoint, as read from its saved config.

Serve end-effector checkpoints (including `xr1_arms_delta14`) with `--transport zmq`; the
`committed_prefix` of the controller SDK conditions each plan on the committed steps of the running
one ([controller SDK](controllers.md#the-controller-sdk)). Joint-space checkpoints can also be
served with `--transport openpi`, which takes committed prefixes through its real-time chunking
fields ([OpenPI transport](controllers.md#joint-space-clients-over-openpi)). For open-loop replay,
pass a held-out RPS manifest in the checkpoint's action space to
[the evaluation command](upstream-trainers.md#serving-and-evaluation).
