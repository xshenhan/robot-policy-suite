# Upstream trainers

For methods with an upstream trainer, RPS prepares the episodes, writes the trainer's
configuration and launches the trainer on the allocation. This page covers OpenPI, WALL and
LingBot; the other upstream trainers are described in [GR00T](act-groot.md#gr00t-n17-3b) and
[XR1](xr1.md).

## Setup

Build the OpenPI or LingBot environment with `bash envs/setup.sh openpi DIR` or
`bash envs/setup.sh lingbot DIR`. For WALL, first export the CUDA 12.8 toolkit path and the GPU
build target. The example below targets Hopper; use `8.0` for Ampere or Ada. See the
[build requirements](../envs/README.md#requirements).

```bash
export CUDA_HOME=/path/to/cuda-12.8
export RPS_CUDA_ARCH=9.0
bash envs/setup.sh wall DIR
```

Run `envs/setup.sh` from the RPS source checkout, then activate `DIR/venv/bin/activate`. Setup
checks out the pinned trainer and prints the `backends:` entry for your copy of
[site.example.yaml](../configs/sites/site.example.yaml). Set `training.nodes` and
`training.gpus_per_node` to match the allocation and the policy's global batch size, and set the
required `backends.<method>.python` to the interpreter printed by setup. Relative backend paths
(`repo`, `python`, `tmp_dir`, `library_paths` and `pythonpath`) are resolved from the directory of
the site YAML.

Copy [task.example.yaml](../configs/tasks/task.example.yaml) to `my_task.yaml` and configure the
[episode roots, cameras, prompt, action space and recorded frame rate](data.md). When using
`DATA_ROOT`, write the list as `roots: ["${DATA_ROOT}"]`.

## Training

From the repository root, set `POLICY` to the policy YAML path, export the asset variables listed
in the method's section below, and run:

```bash
mkdir -p configs/sites/local
cp configs/sites/site.example.yaml configs/sites/local/my_site.yaml
# Edit my_site.yaml before training.
rps prepare --task my_task.yaml --policy "$POLICY" --output outputs/prepared
rps train --task my_task.yaml --policy "$POLICY" --data outputs/prepared \
  --site configs/sites/local/my_site.yaml --output outputs/run
```

For multi-node trainers, prepare the data once on shared storage and launch training on every
node with `RPS_NODE_RANK` and `RPS_MASTER_ADDR` set. `--dry-run` on `rps train` prints the launch
without running it. Batch settings and resuming are described in [training](training.md).

Both OpenPI trainers read the cameras `ego`, `wrist_left` and `wrist_right`, in any order. Relative
OpenPI manifest and dataset paths are resolved from the working directory of the training command.
`backends.<method>.pythonpath` prepends paths to `PYTHONPATH`; a value in
`backends.<method>.env.PYTHONPATH` comes after the RPS and OpenPI paths.

## OpenPI PyTorch π0.5

Use [pi05_openpi_pytorch.yaml](../configs/policies/pi05_openpi_pytorch.yaml)
(`policy.engine: openpi_pytorch`, site entry `backends.pi05`). Convert the official JAX base
checkpoint from the OpenPI checkout, in the OpenPI environment. The checkpoint path must contain
`pi05` so that the [conversion script](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/convert_jax_model_to_pytorch.py#L265)
selects the π0.5 weight mappings.

```bash
JAX_PLATFORMS=cpu python examples/convert_jax_model_to_pytorch.py \
  --checkpoint-dir /path/to/pi05_base --config-name pi05_libero \
  --output-path /path/to/pi05_pytorch
```

Set `PI05_PRETRAINED` to the output directory containing the converted `model.safetensors`.

The OpenPI DDP trainer reads the prepared LeRobot export (`upstream.pi05.dataset`) for
`ee6d20_anchor`, or the compiled manifest (`upstream.pi05.manifest`) for the six shared spaces. For
`ee6d20_anchor`, RPS makes positions relative to the observation anchor and keeps rotations and
grippers absolute; the statistics pass stays within episode boundaries. OpenPI handles quantile
normalization and tokenization. Gradient accumulation must be 1.

Master weights default to bfloat16; `train.precision: float32` keeps full-precision weights.
`train.ema_decay: 0.99` enables the float32 parameter EMA added by RPS. Checkpoints then hold the
averaged weights in `model.safetensors` and the raw weights in `train_model.safetensors`.

## OpenPI JAX π0 and π0.5

Use [pi0_openpi_jax.yaml](../configs/policies/pi0_openpi_jax.yaml) or
[pi05_openpi_jax.yaml](../configs/policies/pi05_openpi_jax.yaml) (`policy.engine: openpi_jax`).
Set `PI0_JAX_BASE` or `PI05_JAX_BASE`, respectively, to the official base checkpoint directory
containing `params/`. Use the matching `backends.pi0` or `backends.pi05` site entry.

For `ee6d20_anchor` and `xr1_arms_delta14`, `rps prepare` writes a manifest of `[N, 112]`
XR1-layout arrays directly from the episodes. If `data.reference` is set instead, it prepares a
frozen XR1 subset (`data.source_manifest`) and checks it against XR1's own conversion; the module
docstring of `data/prepare_aligned.py` lists the settings. For `xr1_arms_delta14`, set
`policy.horizon: 30` in a copy of the policy YAML; the shipped JAX policies use 50. The six joint
and end-effector spaces use a manifest of `[N, 68]` arrays. Training reads the manifest through
`upstream.pi0.manifest` or `upstream.pi05.manifest`.

RPS runs a statistics pass before OpenPI's `scripts/train.py`, which handles weight loading, EMA,
FSDP and Orbax checkpoints. Use one node, a gradient accumulation of 1 and a `train.fsdp_devices`
value that divides the GPU count. The JAX device count must match `training.gpus_per_node`; set
`CUDA_VISIBLE_DEVICES` to the allocated GPUs when needed. Checkpoint labels use zero-based steps
and end at `max_steps - 1`.

## WALL

Use [wall.yaml](../configs/policies/wall.yaml) with `backends.wall`. Set `WALL_PRETRAINED`
to the WALL-OSS checkpoint directory containing `config.json` and `model.safetensors`, and
`WALL_VLM` to the Qwen2.5-VL processor and weights directory.

Preparation writes `wall/`. RPS fills in the batch size, schedule, save interval and data paths
of the [WALL recipe](../configs/upstream/wall.yaml) selected by `upstream.wall.config`. Set the
recipe's `data.key_mappings.camera` keys to `observation.images.<camera>`, in `data.cameras` order.
RPS writes `recipe-node<rank>.yaml` and computes run-local statistics in `RUN/normalize.json`.
`upstream.wall.video_decode_threads` defaults to 1 per data worker.

For `ee6d20_anchor`, WALL stores rotation-matrix rows and computes relative rotations as
`R_action @ R_state.T`. Checkpoint retention keeps saves at multiples of
`train.keep_checkpoint_every` and the `train.keep_last_checkpoints` newest of the remaining saves.
[Training](training.md) lists the defaults and how to disable a retention rule.

## LingBot

Use [lingbot.yaml](../configs/policies/lingbot.yaml) with `backends.lingbot`. Set
`LINGBOT_PRETRAINED` to the LingBot-VLA checkpoint directory, including the `depth/` and
`dino_video/` teacher assets, `LINGBOT_TOKENIZER` to the Qwen3-VL configuration and tokenizer
directory, and `LINGBOT_DEPTH` to the MoGe weights directory containing `model.pt`.

Preparation writes `lingbot/` with a `robot_configs/rps.yaml` mapping template. At launch, RPS
fills the `norm_stats` placeholder in the run-local copy with the path to `RUN/normalize.json`.
End-effector vectors store xyz and an XYZW quaternion per arm, followed by both grippers. RPS fills
in the batch size, training budget, save interval and data paths of the
[LingBot recipe](../configs/upstream/lingbot.yaml) selected by `upstream.lingbot.config`; the
recipe supplies the optimizer schedule and the teachers. RPS writes `recipe-node<rank>.yaml` and
sets the recipe's normalization modes from [`data.normalization`](data.md#normalization). The
recipe's chunk size follows `policy.horizon`. The launcher binds `data_name: rps` to the run's
`robot_configs/rps.yaml` and computes `RUN/normalize.json` before training.

## Joint and end-effector action spaces

With `data.action_schema` set to one of the six shared spaces
([action spaces](data.md#action-spaces)), `rps prepare` exports the space directly from its
manifest. States are absolute measured vectors, and grippers are always absolute. Each loader
represents the spaces as follows:

| Space | WALL | LingBot |
| --- | --- | --- |
| `*_abs` | absolute targets, no `_relative` keys | absolute targets, `subtract_state: false` |
| `*_rel` | absolute targets; `*_relative` keys subtract the state | absolute targets; `subtract_state: true` |
| `*_delta` | per-frame steps, no transform by the trainer | per-frame steps, no transform by the trainer |

- Joint spaces store six joints and a gripper per arm (14D). WALL uses
  `follow_{side}_arm_joint_pos[_relative]` keys; LingBot maps `arm.position` and
  `effector.position`, with `relative_type: null` so joint subtraction is a plain difference.
- End-effector spaces: WALL keeps the RPS rotation 6D (first two matrix columns) and reads it as
  rows of `R^T`, so its relative rotation equals RPS's `R_s^T R_a` ([data](data.md)). LingBot uses
  `q_s^-1 q_a`. Both reproduce `ee_rel` exactly.
- `*_delta` cannot be expressed by either loader, since both subtract only the observation state.
  The export stores `a[i]` relative to `a[i-1]` (with `a[-1] := s[0]`). Chunk entries `k >= 1` match
  RPS exactly; entry `k = 0` for an anchor `t > 0` is relative to the previous target `a[t-1]`
  instead of the measured state `s[t]`. `rps serve` decodes from the measured state and returns
  absolute targets, so the plan carries the tracking error `s[t] ⊖ a[t-1]` at those anchors.
  Use `*_abs` or `*_rel` for deployment.
- WALL pads actions and states to its 26D pretraining width. At episode ends LeRobot repeats the
  last frame; LingBot masks the padded steps, whereas WALL trains on them.

## Scratch initialization

`policy.init: scratch` starts from random weights. OpenPI keeps the architecture, and WALL keeps
its model config and processor. LingBot builds the model from the recipe and the Qwen3-VL
configuration at `tokenizer_path`, and still loads its depth and video teachers for distillation.

## Serving and evaluation

To serve, activate the trainer's environment and run
`rps serve --checkpoint "$CHECKPOINT" --transport zmq`. The run's `experiment.json` must stay with
the checkpoint. Each trainer has its own checkpoint layout:

- OpenPI saves numbered checkpoint directories under `RUN/checkpoints/rps/train/`. JAX serves
  Orbax checkpoints with `params/_METADATA`. PyTorch serves checkpoints with `model.safetensors`.
  Keep `assets/rps/norm_stats.json` in the checkpoint.
- WALL loads a completed `RUN/<epoch>_<step>/` (or `RUN/<epoch>/` for step zero), the run's
  `recipe-node0.yaml` and the checkpoint's `norm_stats.json`.
- LingBot requires a completed Hugging Face export for serving. Export and serve with the original
  run's recipe (`lingbotvla_cli.yaml`), robot mapping (`robot_configs/rps.yaml`) and statistics
  (`normalize.json`). Serving also opens the Qwen3-VL config and processor directory recorded in
  the recipe as `model.tokenizer_path`; keep that path accessible or set
  `upstream.lingbot.base_model` in the serving experiment to a local copy. For a separate serving
  copy of `experiment.json`, use `rps serve --experiment-dir` and keep the paths of the run files
  resolvable from that directory.

To export a LingBot checkpoint, set `RUN` to the run directory and `N` to an existing checkpoint
step:

```bash
DCP="$RUN/checkpoints/global_step_${N}"
CHECKPOINT="$RUN/serve/global_step_${N}"
python -m robot_policy_suite.methods.lingbot.export --checkpoint "$DCP" \
  --assets "$RUN/model_assets" --output "$CHECKPOINT"
```

The robot connects through the [controller SDK](controllers.md). For open-loop evaluation on
held-out episodes, replay a manifest in the checkpoint's action space:

```bash
python -m robot_policy_suite.evaluation.open_loop --checkpoint "$CHECKPOINT" \
  --manifest outputs/heldout/manifest.json --output outputs/evaluation
```

For `ee6d20_anchor`, `--dataset` can read a held-out RPS LeRobot export in place of `--manifest`;
both inputs replay complete training-horizon windows for this space. The results compare the policy
with a baseline that holds the measured pose. `--episodes` samples a subset of episodes, and
`--stride` changes the spacing between replay anchors.
