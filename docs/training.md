# Training

`rps train` runs either the RPS training loop (`training/loop.py`) or the method's upstream
trainer, as selected by the policy YAML. Each trainer reads a different set of `train:` keys, and
`rps` rejects keys that the selected trainer would ignore (`training/options.py`).

## Distributed runs

Create `configs/sites/local` with `mkdir -p configs/sites/local`, copy
[site.example.yaml](../configs/sites/site.example.yaml) to `configs/sites/local/my_site.yaml`, and
set `training.nodes` and `training.gpus_per_node`. Upstream trainers also require the `backends:`
entry printed by `envs/setup.sh`. Run `rps train --site configs/sites/local/my_site.yaml` with the
same task, policy, prepared data and output on each node. For more than one node, set
`RPS_NODE_RANK` on each node (starting at 0), the shared `RPS_MASTER_ADDR`, and `RPS_MASTER_PORT`
if the port differs from 29500. The launcher also accepts `NODE_RANK` or `RANK`, `MASTER_ADDR` and
`MASTER_PORT`.

For the RPS training loop, `rps prepare` adds `--site` to the printed training command when the
batch settings require multiple devices.

## Allocations for the shipped policies

The shipped policy configs in `configs/policies/` set their batch sizes for the following
allocations:

| Policy YAML | Nodes × GPUs per node | Global batch size |
| --- | --- | --- |
| `act.yaml` | 4 × 8 | 384 |
| `openvla.yaml` | 1 × 1 | 32 |
| `pi0_rps.yaml` | 1 × 8 | 128 |
| `pi0_openpi_jax.yaml` | 1 × 8 | 256 |
| `pi05_rps.yaml` | 1 × 8 | 256 |
| `pi05_openpi_jax.yaml` | 1 × 8 | 256 |
| `pi05_openpi_pytorch.yaml` | 4 × 8 | 256 |
| `smolvla.yaml` | 1 × 8 | 512 |
| `groot.yaml` | 4 × 8 | 384 |
| `wall.yaml` | 4 × 8 | 128 |
| `lingbot.yaml` | 4 × 8 | 256 |
| `xr1.yaml` | 4 × 8 | 384 |

For a different allocation with equal batches across GPUs, set `train.global_batch_size` in a
copy of the policy YAML to `nodes × gpus_per_node × train.batch_size × train.gradient_accumulation`.
For example, one 8-GPU node with the shipped WALL per-GPU batch settings gives 32. Both OpenPI
engines require a gradient accumulation of 1. OpenPI JAX additionally requires a single node and a
`train.fsdp_devices` value that divides the GPU count.

## Train keys per trainer

All trainers read `max_steps`, `batch_size`, `gradient_accumulation`, `global_batch_size`,
`save_interval` and `log_interval` (XR1 does not read `log_interval`). The table lists the
additional `train:` keys of each trainer, with default values where they apply.

| Trainer | Also required | Optional |
| --- | --- | --- |
| RPS training loop (act, openvla, smolvla, π `engine: rps`) | `learning_rate`, `weight_decay`, `workers`, `seed` | `max_grad_norm`, `allow_tf32`, `rank_batch_sizes`, `sampling` (`uniform`/`epochs`), `scheduler` (`cosine`: `cosine_min_ratio`=0.1; `multistep`: `decay_milestones`, `decay_gamma`=0.1), `Backend.use_ema`: `ema_power`=0.75, `ema_max_decay`=0.9999 |
| GR00T | `learning_rate`, `weight_decay`, `warmup_steps`, `workers` | `seed` (must be 42), `max_grad_norm` (must be 1.0); `log_interval` must be 10 |
| WALL | `learning_rate`, `warmup_steps`, `seed` | `weight_decay`, `workers`, `max_grad_norm`, `keep_checkpoint_every`=10000, `keep_last_checkpoints`=3 |
| LingBot | `learning_rate`, `seed` | `workers`; optimizer, warmup and schedule live in the recipe |
| OpenPI JAX | `learning_rate`, `weight_decay`, `warmup_steps`, `workers`, `seed`, `max_grad_norm` | `min_learning_rate`, `decay_steps`, `ema_decay`, `fsdp_devices` |
| OpenPI PyTorch | as OpenPI JAX | `min_learning_rate`, `decay_steps`, `ema_decay` (RPS-added EMA), `precision` |
| XR1 | `learning_rate` | `min_learning_rate` |

The cosine schedule uses `train.warmup_steps` with `0 <= warmup_steps < max_steps`. The
multistep schedule uses `decay_milestones`.

For backends of the RPS training loop with `Backend.use_ema`, the EMA decay after `step` updates is
`min(ema_max_decay, 1 - (1 + step) ** -ema_power)`.
WALL reads steps from checkpoint markers. It keeps checkpoints at multiples of
`keep_checkpoint_every` and the `keep_last_checkpoints` newest of the others, and deletes the rest
after each save; `null` disables a rule (`keep_last_checkpoints: null` keeps all checkpoints).
GR00T keeps `upstream.groot.save_total_limit` (5) checkpoints.

## What each trainer reads from `rps prepare`

Each trainer locates its prepared input through the setting below:

| Trainer | Setting | Prepared output |
| --- | --- | --- |
| RPS training loop | `--data` | `manifest.json`, `normalize.json` |
| GR00T | `upstream.groot.dataset` | `groot/` (LeRobot layout, `RPS_EXPORT.json`) |
| WALL, LingBot | `upstream.<method>.dataset` | `wall/`, `lingbot/` (`RPS_NATIVE_EXPORT.json`) |
| OpenPI PyTorch | `upstream.pi05.dataset` / `.manifest` | `lerobot/` for ee6d20_anchor; `manifest.json` for joint/end-effector spaces |
| OpenPI JAX | `upstream.<model>.manifest` | `manifest.json` (compiled arrays; for ee6d20_anchor and xr1_arms_delta14 XR1-layout arrays) |
| XR1 | `upstream.xr1.data_config` | `xr1/configs/<space>.yaml` |

Pass `--data DIR` to use the prepared directory, or set the upstream input in the policy YAML.

## Resuming

The table lists how each trainer resumes and which file marks a complete checkpoint:

| Trainer | How it resumes | Complete-checkpoint marker |
| --- | --- | --- |
| RPS training loop | explicitly with `--resume DIR` or `--resume-latest` | `step_N/COMPLETED.json` |
| GR00T | with `upstream.groot.resume_from_checkpoint: true` | `checkpoint-N/COMPLETED.json` |
| WALL | automatically from the newest resumable checkpoint | `COMPLETED.json` (older runs: `RPS_CHECKPOINT_COMPLETE.json`) |
| LingBot | automatically (`train.enable_resume` in the recipe) | upstream `checkpoints/global_step_N` |
| OpenPI PyTorch | automatically when a complete `<step>/` exists | upstream atomic rename of `tmp_<step>` |
| OpenPI JAX | always (upstream `resume=True`) | upstream Orbax |
| XR1 | from the newest checkpoint with `COMPLETED.json` | `COMPLETED.json` |

For the RPS training loop, `COMPLETED.json` marks a finished checkpoint. `--resume-latest`
selects the newest completed checkpoint under `--output`, or starts a new run if none exists.
`--resume DIR` selects a checkpoint explicitly. Without either option, `rps train` refuses an
output directory that already holds a completed checkpoint.

Training logs are written to `metrics.jsonl` and `progress.json`; XR1 logs to
`outputs/metrics/metrics.csv`.

## Batches in the RPS training loop

The loop counts scheduled global batches toward `train.max_steps`. With a uniform allocation,
`global_batch_size` must equal `world_size * batch_size * gradient_accumulation`; with
`rank_batch_sizes`, it must equal the sum of the per-rank sizes times `gradient_accumulation`.
`sampling: uniform` (default) draws every global batch uniformly *with replacement*,
independently of other updates (there are no epochs). With `sampling: epochs`, the loop shuffles
the samples once per epoch and repeats the shuffled order as needed to fill the final global batch.

If the global batch is not divisible by the device count, set `rank_batch_sizes` to one positive
integer per rank; `batch_size` must then be their maximum (the largest per-rank share). For
example, 24 ranks with `[3]*16 + [2]*8` and an accumulation of 2 give `(48 + 16) * 2 = 128`. With
either allocation, the loop weights micro-batches across ranks and accumulation steps by their
number of supervised action elements. This weighting is exact for OpenVLA-OFT and the ACT
reconstruction loss, and approximate for the ACT KL term. The LeRobot π models and SmolVLA instead
weight by the number of complete chunks, which matches their loss reduction; they require at least
one prepared episode with `policy.horizon` frames or more.

A global batch with zero supervised weight across all ranks and accumulation steps skips the
optimizer update. If such a batch falls on a logging step, its row reports `loss: null`.

## Initialization and image augmentation

`policy.init` selects how the weights are initialized:

- `pretrained` (default): start from a robot-pretrained policy checkpoint (`policy.pretrained`).
- `vlm`: start from the base VLM checkpoint in `policy.vlm`, with all action heads, action experts
  and proprioception projectors randomly initialized (no robot pretraining). Supported for OpenPI
  JAX and PyTorch, the LeRobot models of π0, π0.5 and SmolVLA, OpenVLA-OFT (after converting its
  Prismatic base with `python -m robot_policy_suite.methods.openvla.vlm_init`), GR00T N1.7, WALL,
  LingBot and XR1.
- `scratch`: initialize all weights randomly.

For policies trained by the RPS training loop (ACT, OpenVLA-OFT, π0, π0.5 and SmolVLA),
`policy.augmentation` selects the training-time image augmentation:

- `openpi`: random 95% crop and resize and ±5° rotation on non-wrist cameras, plus per-image
  brightness, contrast and saturation jitter. This setting is recommended and was verified across
  the [real-robot matrix](verification.md).
- `official`: the ACT augmentation recipe of Re3Sim (also enabled by the legacy setting
  `official_augmentation: true`).
- `none` (default).
