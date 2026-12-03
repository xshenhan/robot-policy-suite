# Language-conditioned ACT and GR00T

This guide trains language-conditioned ACT and GR00T on a task with per-episode instructions.
Both backends use the same RPS manifest, episode instructions and robot transport, and the source
data is never modified. ACT reads the prepared manifest; for GR00T, `rps prepare` additionally
writes a GR00T LeRobot v2 dataset from the RPS episodes. Data in other formats must first be
converted to the [episode format](data.md).

## Data

Export `RPS_DATA_ROOT` with the path to the episode directory. The commands below use
[instruction_task.example.yaml](../configs/tasks/instruction_task.example.yaml), which describes
the `pack_fruits` task; copy it to customize the task. `data.prompt_source: xr1` reads one
whole-episode instruction from each episode ([instruction formats](data.md#instructions)). For a
plain string field, use `prompt_source: field` and `prompt_key: prompt`. Setting
`data.source_episode_key: meta.source` groups ARX clips by recording; keep the clips of each
recording together when holding out data.

The example requires RGB videos that are already rectified. Live cameras use the recorded
calibration (`data.client_distortion_mode: calibrated_fisheye`), which must be configured on the
robot. Training and serving resize frames to `data.image_size`; ACT then interpolates them to
224 × 308 (height × width) inside the model for DINOv2.

Both policy examples set a global batch size of 384, which a site with `training.nodes: 4` and
`training.gpus_per_node: 8` matches at the supplied per-GPU batch size of 12. For other
allocations, adjust the batch settings of the policy. Run `mkdir -p configs/sites/local`, copy
[site.example.yaml](../configs/sites/site.example.yaml) to `configs/sites/local/my_site.yaml`, and
set the allocation. Prepare the data once on shared storage. Distributed launch variables and ACT
resume options are described in [training](training.md).

## ACT (Re3Sim)

The Re3Sim model is vendored in RPS (`third_party/re3sim_act`). Build and activate its
environment, then prepare the data and train:

```bash
bash envs/setup.sh act ~/rps-envs/act && source ~/rps-envs/act/venv/bin/activate

rps prepare --task configs/tasks/instruction_task.example.yaml \
  --policy configs/policies/act.yaml --output outputs/act_data

rps train --task configs/tasks/instruction_task.example.yaml --policy configs/policies/act.yaml \
  --data outputs/act_data --site configs/sites/local/my_site.yaml --output outputs/act
```

RPS uses the language-conditioned CVAE/transformer of Re3Sim with a frozen 512D CLIP text encoder.
`policy.backbone` selects the pretrained DINOv2 model. ACT looks for
`facebookresearch_dinov2_main/` and `checkpoints/<backbone>_pretrain.pth` under
`torch.hub.get_dir()` (`rps train` sets `TORCH_HOME` to `<output>/cache/torch`). For offline
training, set the paths to the DINOv2 checkout and weights and to a local CLIP model directory that
contains the tokenizer. Instructions must fit within the CLIP token limit.

```yaml
policy:
  backbone_repo: ${DINOV2_REPO}
  backbone_weights: ${DINOV2_WEIGHTS}
  text_encoder: ${CLIP_MODEL_DIR}
```

The DINOv2 checkout and weights must match `policy.backbone`. When either backbone path is set,
both assets must exist at their configured or default Torch Hub paths.

## GR00T N1.7-3B

`bash envs/setup.sh groot DIR` installs the official trainer. The policy uses
`nvidia/GR00T-N1.7-3B` and requires access to the upstream Cosmos backbone. Copy the printed
`backends.groot` entry into the site YAML.

```bash
bash envs/setup.sh groot ~/rps-envs/groot && source ~/rps-envs/groot/venv/bin/activate
rps prepare --task configs/tasks/instruction_task.example.yaml \
  --policy configs/policies/groot.yaml --output outputs/groot_data

rps train --task configs/tasks/instruction_task.example.yaml \
  --policy configs/policies/groot.yaml --data outputs/groot_data \
  --site configs/sites/local/my_site.yaml --output outputs/groot
```

For either trainer, run `rps train` on every allocated node with `RPS_NODE_RANK`,
`RPS_MASTER_ADDR` and, if needed, `RPS_MASTER_PORT` (default 29500) set. The launcher also accepts
`NODE_RANK` or `RANK`, and `MASTER_ADDR` and `MASTER_PORT`. `--dry-run` prints the launch without
running it. RPS counts the global batch after accumulation and translates it to GR00T's
pre-accumulation batch size.

TorchCodec requires the FFmpeg 4–7 shared libraries. Install them, or set
`backends.groot.library_paths` in the site YAML to their directories; RPS prepends those
directories to the `LD_LIBRARY_PATH` of the child processes.

When the output path is deeply nested, set `backends.groot.tmp_dir` to a short shared scratch
path, because multiprocessing Unix socket names must fit within 108 bytes.

GR00T training uses the official launcher with an added rank-zero callback that writes
`metrics.jsonl` (including seconds per optimizer update) and `progress.json`.

GR00T computes statistics before training. Use seed 42, a logging interval of 10 and a gradient
norm of 1. To resume in the same output directory, set
`upstream.groot.resume_from_checkpoint: true`. `checkpoint-N/COMPLETED.json` marks a finished save.

N1.7 keeps its 40-frame prediction horizon; the example executes 30 frames per request. Absolute
physical actions are exported with separate position, rotation and gripper groups for each arm. For
`ee6d20_anchor`, GR00T preprocessing makes positions relative to the observation anchor and
performs normalization, and the saved processor reverses both operations at inference. GR00T also
handles sampling and episode tails.

### Joint/end-effector action spaces and scratch initialization

`rps prepare` also writes GR00T data for a task in one of the six shared
[action spaces](data.md#action-spaces). The export writes the measured state of the space's kind
(joint or end-effector) and the following per-key GR00T action representations:

| Space | GR00T action keys and representation | Difference from the RPS action space |
|---|---|---|
| `joint_abs` | arms, grippers ABSOLUTE | none |
| `joint_rel` | arms RELATIVE (joint), grippers ABSOLUTE | none |
| `ee_abs` | xyz, rotation 6D, grippers ABSOLUTE | none |
| `ee_rel` | xyz RELATIVE (joint-style difference), rotation 9D `[0,0,0,rows-6D]` RELATIVE EEF, grippers ABSOLUTE | rotation regressed as the first two rows of `R_state^T R_target` instead of its first two columns |
| `joint_delta`, `ee_delta` | precomputed per-frame deltas, ABSOLUTE | chunk step 0 is `a[t] ⊖ a[t-1]` instead of `a[t] ⊖ s[t]` |

The pinned GR00T processor never applies its DELTA representation, so the delta spaces are
exported as per-frame differences of consecutive commanded targets. `rps serve` decodes them from
the measured state and returns absolute targets; after the first frame, the plan therefore carries
the tracking error `s[t] ⊖ a[t-1]`. Use `*_abs` or `*_rel` for deployment. GR00T samples only
anchors with a complete 40-frame window. The module docstring of `data/export/groot.py` gives the
exact mapping.

`policy.init: scratch` keeps `policy.pretrained` as the source of the architecture and processor,
re-initializes every weight (including the VLM backbone) with its module's own initializer, and
trains the whole model (`--tune-llm --tune-visual`). The upstream `--skip-weight-loading` option is
not used, because it builds the launcher's default architecture, which differs from the released
checkpoint.

## Deploy

```bash
# In the selected backend environment. Keep experiment.json
# alongside GR00T's checkpoint directories when transferring a run.
rps serve --checkpoint outputs/act/step_010000 --transport zmq --port 7009
# GR00T uses outputs/groot/checkpoint-10000.
```

For GR00T, `rps serve --site` runs the RPS server inside the GR00T environment. It requires
`--task`, `--policy`, `--checkpoint` and `--output` (for the download and compiler caches). The
temporary directory is taken from `backends.groot.tmp_dir`, then `RPS_TMPDIR`, then `cache/tmp`
under `--output`. The command forwards `--host`, `--port`, `--device`, `--transport`,
`--experiment-dir`, `--record-dir`, `--client-tool-rotation` and `--max-joint-step` to the server.

The robot connects through the [ZMQ controller SDK](controllers.md#the-controller-sdk).
