# Robot Policy Suite (RPS)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%2B-76B900.svg)](envs/README.md#requirements)
[![Real-Robot Verified](https://img.shields.io/badge/Real--Robot-811_Trials_Verified-brightgreen.svg)](docs/verification.md)

Robot Policy Suite is a codebase for training, evaluating and deploying robot policies from 9
method families on your own demonstrations. A policy is trained either by the RPS PyTorch training
loop or by the method's official upstream trainer; in both cases it uses the same data format,
action spaces, command-line interface and serving protocol:

```text
envs/setup.sh  ──▶  rps prepare  ──▶  rps train  ──▶  rps serve  ◀──▶  robot controller
```

All 12 shipped policy configs were evaluated end-to-end on a bimanual robot over 811 closed-loop
trials ([verification matrix](docs/verification.md)).

## Overview

- **Methods.** Re3Sim ACT, OpenVLA-OFT, π0, π0.5 (on the RPS training loop with the LeRobot
  model, OpenPI JAX or OpenPI PyTorch), SmolVLA, GR00T N1.7, WALL-OSS-0.5, LingBot-VLA 2.0 and XR1.
- **Per-method environments.** Each method installs from its own locked `uv` environment in
  [`envs/`](envs/README.md), which keeps the PyTorch, JAX, Transformers and FlashAttention
  dependency stacks separate.
- **Shared action spaces and defaults.** Six action spaces, `{joint, ee} × {abs, delta, rel}`, are
  available to every method. Defaults include clipped `q01_q99` normalization (which prevents
  out-of-range inputs from an idle arm), base-VLM initialization (`policy.init: vlm`), OpenPI-style
  image augmentation and float32 action integration for GR00T.
- **Policy server and client SDK.** `rps serve` supports `torch.compile` and episode recording. It
  exposes a vendor-independent ZMQ transport, used through the `RemotePolicy` client (which does
  not require PyTorch on the robot), and an OpenPI WebSocket transport, with `sync`, `async` and
  `rtc` execution.

## Supported Methods

The table lists each shipped policy config with its trainer and environment. Build an environment
with `bash envs/setup.sh <environment> DIR` ([environment guide](envs/README.md)), and run
`rps backends` to list the registered methods and plugins.

| Method | Policy YAML | Trainer | Environment | Tested on a real robot |
|---|---|---|---|---|
| Re3Sim ACT | `act.yaml` | RPS training loop | `act` | Yes |
| OpenVLA-OFT | `openvla.yaml` | RPS training loop | `openvla` | Yes |
| π0 | `pi0_rps.yaml` | RPS training loop (LeRobot model) | `lerobot` | Yes |
| π0 | `pi0_openpi_jax.yaml` | OpenPI JAX (upstream) | `openpi` | Yes |
| π0.5 | `pi05_rps.yaml` | RPS training loop (LeRobot model) | `lerobot` | Yes |
| π0.5 | `pi05_openpi_jax.yaml` | OpenPI JAX (upstream) | `openpi` | Yes |
| π0.5 | `pi05_openpi_pytorch.yaml` | OpenPI PyTorch (upstream) | `openpi` | Yes |
| SmolVLA | `smolvla.yaml` | RPS training loop (LeRobot model) | `lerobot` | Yes |
| GR00T N1.7-3B | `groot.yaml` | GR00T (upstream) | `groot` | Yes |
| WALL-OSS-0.5 | `wall.yaml` | WALL (upstream) | `wall` | Yes |
| LingBot-VLA 2.0 | `lingbot.yaml` | LingBot (upstream) | `lingbot` | Yes |
| XR1 | `xr1.yaml` | XR1 (upstream) | `xr1` | Yes |

## Installation

RPS requires Linux x86_64, an NVIDIA GPU with a CUDA 12.8 driver (R570+), `git`, `python3` and
[uv](https://docs.astral.sh/uv/). Each method runs in its own environment, built with
`bash envs/setup.sh <environment> DIR`; the environments cannot be combined. The
[environment guide](envs/README.md) lists the environments, their build requirements and the
Docker images.

Training data are demonstrations in the RPS episode format: one JSON file and one MP4 video per
camera for each episode ([data format](docs/data.md)).

## Quick Start

The following example fine-tunes π0.5 on the RPS training loop and serves the resulting checkpoint:

```bash
# 1. Build and activate the method environment
bash envs/setup.sh lerobot ~/rps-envs/lerobot
source ~/rps-envs/lerobot/venv/bin/activate

# 2. Configure your task (set roots, cameras, prompt, fps, and action_schema)
cp configs/tasks/task.example.yaml my_task.yaml
export DATA_ROOT=/path/to/episodes
export PI05_BASE=/path/to/pi05_base PALIGEMMA_TOKENIZER=/path/to/paligemma-3b-pt-224

# 3. Prepare data, train (match train.global_batch_size to your GPU count), and serve
rps prepare --task my_task.yaml --policy configs/policies/pi05_rps.yaml --output outputs/data
rps train   --task my_task.yaml --policy configs/policies/pi05_rps.yaml --data outputs/data --output outputs/pi05
rps serve   --checkpoint outputs/pi05/step_030000 --transport zmq --port 7009
```

`--dry-run` on `rps train` or `rps serve` prints the resolved command without running it. See
[π0, π0.5 and SmolVLA](docs/lerobot.md) for setting up the pretrained assets and
[training](docs/training.md#allocations-for-the-shipped-policies) for matching the batch size to
the allocation.

## Training on Your Data

An experiment combines a **task YAML** (data, cameras, action space) with a **policy YAML** (model
and training budget); where both set a key, the policy YAML takes precedence
([concepts](docs/concepts.md)). Multi-GPU runs and upstream trainers (OpenPI, GR00T, WALL, LingBot,
XR1) also take a **site YAML** that describes the allocation and points to the checkout and Python
interpreter printed by `envs/setup.sh`:

```bash
mkdir -p configs/sites/local
cp configs/sites/site.example.yaml configs/sites/local/my_site.yaml
# Edit my_site.yaml to match your GPU allocation and environment paths.

export PI05_JAX_BASE=/path/to/pi05_base
POLICY=configs/policies/pi05_openpi_jax.yaml
rps prepare --task my_task.yaml --policy "$POLICY" --output outputs/data
rps train   --task my_task.yaml --policy "$POLICY" --data outputs/data \
  --site configs/sites/local/my_site.yaml --output outputs/run
```

- **Pretrained assets and base VLMs** are described in the method guides for
  [LeRobot models](docs/lerobot.md), [OpenPI, WALL and LingBot](docs/upstream-trainers.md),
  [ACT and GR00T](docs/act-groot.md), and [XR1](docs/xr1.md).
- **Batch sizes, multi-node runs (`RPS_NODE_RANK` / `RPS_MASTER_ADDR`), resuming and
  `policy.init: vlm`** are covered in [training](docs/training.md).

## Deployment

Start `rps serve` on the GPU host, in the environment of the method:

```bash
rps serve --checkpoint "$CHECKPOINT" --transport zmq --port 7009
```

A robot controller connects through the client SDK, which installs with
`pip install -e '.[client]'` and does not require PyTorch:

```python
from robot_policy_suite.client import RemotePolicy

policy = RemotePolicy("tcp://POLICY_SERVER_IP:7009")
spec = policy.describe()          # expected cameras, state layout, and action schema
chunk = policy.predict(observation)
```

[Controllers](docs/controllers.md) covers joint control over the OpenPI WebSocket transport,
asynchronous execution with committed prefixes, and deployment profiles. An existing robot script
can be launched with `rps client --script`
([your own robot script](docs/controllers.md#your-own-robot-script)):

```bash
rps serve  --checkpoint "$CHECKPOINT" --transport openpi
rps client --script /path/to/run_task.sh --server-host POLICY_SERVER_IP
```

## Real-Robot Verification

All training loops, upstream trainer adapters, action-space transforms and serving transports were
evaluated on a bimanual robot on the `pick_anything` task (100 demonstrations), with up to 10
trials per cell over 10 fixed evaluation placements.

- **All 12 shipped policy configs** across 9 method families reach **7/10–10/10** closed-loop
  real-robot success in their pretrained or best-performing action space; per-space results are in
  the [verification matrix](docs/verification.md).
- The shipped defaults (clipped `q01_q99` normalization, static-frame trimming, fisheye
  rectification, `policy.init: vlm` and float32 action integration for GR00T) were chosen on the
  basis of these closed-loop evaluations.

[docs/verification.md](docs/verification.md) contains the full 12-config × 6-action-space results
table and the engineering findings behind these defaults.

## Documentation

| Guide | Contents |
|---|---|
| [Verification](docs/verification.md) | Real-robot verification matrix across all methods and action spaces |
| [Concepts](docs/concepts.md) | Task, policy and site YAMLs, action spaces, engines and batching |
| [Data](docs/data.md) | Episode format, action spaces, normalization and `rps prepare` outputs |
| [Training](docs/training.md) | RPS training loop, distributed runs, resuming, `policy.init: vlm` and augmentation |
| [Upstream trainers](docs/upstream-trainers.md) | OpenPI (JAX and PyTorch), WALL and LingBot through `rps train --site` |
| [π0, π0.5 and SmolVLA](docs/lerobot.md) | Fine-tuning LeRobot models on the RPS training loop |
| [ACT and GR00T](docs/act-groot.md) | Worked example with ordered episode instructions |
| [XR1](docs/xr1.md) | XR1 data preparation, training and serving |
| [Controllers](docs/controllers.md) | `rps serve` transports, ZMQ SDK, recording, compilation and robot scripts |
| [Environments](envs/README.md) | Lockfiles, requirements and per-method setup |
| [Extending](docs/extending.md) | Adding a new method or backend plugin |

[`tools/clip_browser`](tools/clip_browser/README.md) is a local web page for inspecting recorded
episodes.

## Repository Structure

```text
src/robot_policy_suite/
├── cli.py / config.py / backends.py   # CLI (prepare, train, serve, client), YAML merge & method registry
├── data/                              # episode format, 6 action spaces, q01_q99 normalization & exporters
├── methods/                           # self-contained packages per method (act, openvla, pi, smolvla, groot, wall, lingbot, xr1)
├── training/ & upstream/              # RPS training loop (DDP, EMA, augmentation) & upstream trainer launchers
├── serve/                             # unified policy server (ZMQ, OpenPI WS) with torch.compile & recording
└── client/                            # vendor-independent ZMQ SDK and robot-script launcher
```

## Development

```bash
pip install -e '.[dev]'
pytest -q
ruff check src tests
```

## License and Acknowledgements

Robot Policy Suite is released under the [Apache 2.0 License](LICENSE); see also [NOTICE](NOTICE).
The pinned upstream repositories, model revisions, third-party licenses and protocol attributions
are recorded in [`third_party/sources.json`](third_party/sources.json).
