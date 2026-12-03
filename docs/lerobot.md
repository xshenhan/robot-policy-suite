# π0, π0.5 and SmolVLA

The RPS training loop fine-tunes the LeRobot implementations of π0, π0.5 and SmolVLA
(`policy.engine: rps` for π0 and π0.5), and `rps serve` serves the result. The model code and its
flow-matching loss come from upstream [LeRobot](https://github.com/huggingface/lerobot) (tested
with 0.4.3). As for ACT and OpenVLA-OFT, RPS provides the data pipeline, normalization, DDP,
learning-rate schedule and checkpoints. π0 and π0.5 can also be trained with OpenPI's own trainers
([upstream trainers](upstream-trainers.md)).

The models, their policy YAMLs and the pretrained assets they load are:

| Model | Policy YAML | Base model (`policy.pretrained`) | Tokenizer (`policy.tokenizer`) |
|---|---|---|---|
| π0 | `pi0_rps.yaml` | LeRobot `pi0_base` | `paligemma-3b-pt-224` |
| π0.5 | `pi05_rps.yaml` | LeRobot `pi05_base` | `paligemma-3b-pt-224` |
| SmolVLA | `smolvla.yaml` | LeRobot `smolvla_base` | `SmolVLM2-500M-Video-Instruct` |

A base directory holds `config.json`, `model.safetensors` and `policy_preprocessor.json`. Set
`PI0_BASE` or `PI05_BASE` to the corresponding π base directory and `PALIGEMMA_TOKENIZER` to the
local PaliGemma tokenizer files. For SmolVLA, set `SMOLVLA_BASE` and `SMOLVLA_VLM` as shown below.
All action spaces are supported; with `xr1_arms_delta14`, the models receive six joints and a
gripper per arm as state.

## Train

Preparation, training and serving all run in the `lerobot` environment. Keep the base model and
tokenizer on local disk and run offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`). Create the
site directory with `mkdir -p configs/sites/local`, copy
[site.example.yaml](../configs/sites/site.example.yaml) to `configs/sites/local/my_site.yaml`, and
set the training allocation. The following example trains SmolVLA:

```bash
bash envs/setup.sh lerobot ~/rps-envs/lerobot && source ~/rps-envs/lerobot/venv/bin/activate
cp configs/tasks/task.example.yaml task.yaml
export DATA_ROOT=/path/to/episodes
# Set data.roots to ["${DATA_ROOT}"] in task.yaml.
# Set data.cameras, prompt, data.action_schema and data.fps for your recordings.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SMOLVLA_BASE=/path/to/smolvla_base SMOLVLA_VLM=/path/to/SmolVLM2-500M-Video-Instruct
rps prepare --task task.yaml --policy configs/policies/smolvla.yaml --output outputs/data
rps train --task task.yaml --policy configs/policies/smolvla.yaml --data outputs/data \
  --site configs/sites/local/my_site.yaml --output outputs/smolvla --resume-latest
```

The policy files assume 8 GPUs (`training.nodes: 1` and `gpus_per_node: 8` in the site YAML);
for another allocation, change `train` in a copy of the policy YAML
([global batch size](concepts.md#training)). `policy.config` sets fields supported by the selected
LeRobot model, such as `freeze_vision_encoder`, `train_expert_only` or `gradient_checkpointing`
where available. RPS derives the feature names and shapes from the task, sets the chunk size from
`policy.horizon` and applies `data.normalization`.

The base processor determines `tokenizer_max_length` for all three models, `max_state_dim` for
π0.5, and `pad_language_to` and `vlm_model_name` for SmolVLA, so `policy.pretrained` must point to
a base model with matching processor settings. `policy.tokenizer` selects the VLM path of SmolVLA.

Each `step_NNNNNN/` checkpoint holds `model.safetensors`, the optimizer state, the experiment, the
manifest and the normalization statistics. Chunks that run past the end of an episode are excluded
from the loss.

## Serve

```bash
rps serve --checkpoint outputs/smolvla/step_030000 --transport zmq --port 7009
```

The robot connects as described in [controllers](controllers.md). The server builds each request
with the training normalization and the base model's processor. Serving uses the paths in the
checkpoint's `experiment.json` to load `config.json` and the processor files from
`policy.pretrained`, and the tokenizer files from `policy.tokenizer` when it is set. If the
recorded absolute paths have changed, map the keys to the new paths in a deployment YAML:

```yaml
server:
  transport: zmq
models:
  smolvla:
    checkpoint: ${CHECKPOINT}
    relocate:
      policy.pretrained: ${SMOLVLA_BASE}
      policy.tokenizer: ${SMOLVLA_VLM}
```

This model is then served with `rps serve --config deploy.yaml --model smolvla`.
