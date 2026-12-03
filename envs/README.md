# Environments

Each method trains and serves in its own Python environment, and the environments are mutually
incompatible. `envs/setup.sh` builds an environment from a complete lock (`envs/<environment>.txt`,
with every distribution pinned), checks out the upstream trainer at the commit pinned in
[`third_party/sources.json`](../third_party/sources.json), applies the RPS patches and installs
RPS:

```bash
bash envs/setup.sh lerobot ~/rps-envs/lerobot
source ~/rps-envs/lerobot/venv/bin/activate
```

Alternatively, build a Docker image from the repository root:

```bash
docker build -f envs/Dockerfile --build-arg ENV=lerobot -t rps-lerobot .
```

For serving only, `envs/Dockerfile.serve` builds a smaller image that contains a serving
environment (`xr1-serve` by default) on a CUDA base image without the toolkit:

```bash
docker build -f envs/Dockerfile.serve -t rps-xr1-serve .
docker run --gpus all -p 80:80 -v "$RUN:$RUN" -v "$HF_HOME:/hf" -e HF_HOME=/hf rps-xr1-serve \
  rps serve --checkpoint "$CHECKPOINT" --host 0.0.0.0 --port 80 --transport zmq
```

Mount the checkpoint, with its `config.py` and `experiment.json`, at the same path inside the
container, together with a Hugging Face cache that holds the `Qwen/Qwen3-VL-4B-Instruct` processor.

## Requirements

All environments require Linux x86_64, an NVIDIA driver for CUDA 12.8 (R570+), git, python3 and
[uv](https://docs.astral.sh/uv/). Only the `wall` setup additionally requires `CUDA_HOME` pointing
to a CUDA 12.8 toolkit and `RPS_CUDA_ARCH` selecting the GPU build target (`9.0` for Hopper, `8.0`
for Ampere or Ada). The WALL source builds also need a CUDA-compatible host C++ compiler and build
tools (`apt-get install build-essential` on Ubuntu).

The environments, the methods they serve and their upstream checkouts are:

| Environment | Methods (policy YAML) | Python | Upstream checkout |
|---|---|---|---|
| `act` | Re3Sim ACT (`act.yaml`) | 3.10 | — (vendored) |
| `openvla` | OpenVLA-OFT (`openvla.yaml`) | 3.10 | — (vendored) |
| `lerobot` | π0, π0.5 and SmolVLA on the RPS training loop (`pi0_rps.yaml`, `pi05_rps.yaml`, `smolvla.yaml`) | 3.10 | — (LeRobot 0.4.3 from PyPI) |
| `openpi` | π0, π0.5 on OpenPI's trainers (`*_openpi_jax.yaml`, `pi05_openpi_pytorch.yaml`) | 3.12 | openpi |
| `groot` | GR00T N1.7 (`groot.yaml`) | 3.12 | Isaac-GR00T |
| `wall` | WALL-OSS-0.5 (`wall.yaml`) | 3.12 | wall-x |
| `lingbot` | LingBot-VLA 2.0 (`lingbot.yaml`) | 3.12 | lingbot-vla-v2 (+ resume patch) |
| `xr1` | XR1 (`xr1.yaml`) | 3.12 | Xiaomi-Robotics-1 |
| `xr1-serve` | XR1 serving only (`rps serve`) | 3.12 | Xiaomi-Robotics-1 |

For an upstream trainer, `setup.sh` prints the site YAML snippet for `rps train --site`. It also
prints the serving command for the selected environment, which must be activated before serving.
The ZMQ controller SDK installs into the robot's existing Python environment with
`pip install -e '.[client]'`.

## Locks

Every environment lock includes `pyzmq` for the ZMQ transport and `websockets` for the `openpi`
transport; both are base RPS dependencies.

The `act`, `groot`, `openpi`, `wall` and `lingbot` locks were exported on 2026-10-27 from the
environments used for training and serving. The `openvla`, `lerobot` and `xr1` locks are resolved
from `envs/<environment>.in` (and the RPS `pyproject.toml`) by the `uv pip compile` command in the
header of each file; rerun it after changing `envs/<environment>.in`. The XR1 inputs are the pins
of its `xr1/assets/requirements.txt`. `xr1-serve` holds the packages on XR1's inference import path
at the versions in `xr1.txt`, compiled with `xr1.txt` as constraints. It omits `opencv-python`,
since `opencv-python-headless` provides `cv2` without libGL.

`setup.sh` installs both the lock and RPS with `--no-deps` to preserve the pins. The ACT extra
requires `transformers<5`, while the WALL lock pins `transformers==5.2.0`.

RPS also installs the upstream code it vendors under `third_party/` (listed in
`third_party/sources.json`). The vendored OpenVLA-OFT code keeps the upstream package name
`prismatic`, so its absolute imports work unchanged; do not install upstream OpenVLA-OFT into the
same environment. The vendored ACT model is `re3sim_act`.

## Runtime libraries

- FFmpeg 4 shared libraries for `torchcodec` (ACT, GR00T, OpenPI, LingBot):
  `apt-get install ffmpeg` on Ubuntu 22.04 (for GR00T, `backends.groot.library_paths` in the
  site YAML can point at another copy). PyAV (`av`) wheels bundle their own FFmpeg.

## Notes per environment

- **openpi**: `setup.sh` copies `src/openpi/models_pytorch/transformers_replace/` over the
  installed `transformers` (patched Gemma, PaliGemma and SigLIP); repeat this step if
  `transformers` is reinstalled. JAX runs with `JAX_PLATFORMS=cpu` for checkpoint conversion.
  Smoke test:
  `python -c "from transformers.models.siglip import check; assert check.check_whether_transformers_replace_is_installed_correctly()"`.
- **groot**: torchvision `0.24.0+cu128` is installed separately from the PyTorch index. The lock
  excludes that index, because its torchcodec build requires the NVIDIA NPP libraries. Keep
  `transformers==4.57.1` (4.57.3 breaks offline tokenizer loading). DeepSpeed ops are
  JIT-compiled on first use.
- **wall**: flash-attn 2.8.3 has no wheel for torch 2.10, so it is compiled for
  `RPS_CUDA_ARCH`. Each compile job takes about 8 GB of RAM; `MAX_JOBS` defaults to 4. wall-x
  compiles its own CUDA extension in the same way. If the toolkit has only `lib/`, add a
  `lib64 -> lib` link.
- **lingbot**: setup applies `patches/lingbot-full-state-resume.patch` and installs the depth
  teachers (`lingbot-depth`, `MoGe`) from the checkout.
- **xr1**: the model requires `Qwen/Qwen3-VL-4B-Instruct` from Hugging Face or the local cache.
  `rps train` runs XR1's `tools/train.py` through `methods.xr1.upstream_entry`, which marks
  completed checkpoints so that a resubmitted job resumes, and writes metrics to a CSV file instead
  of Weights & Biases. `rps prepare` writes XR1 data configs for the RPS data modules, which build
  on XR1's public `JsonDataset`; robots connect to `rps serve` ([XR1](../docs/xr1.md)).

## Smoke tests

Each command checks the key imports of the environment named in its comment:

```bash
python -c "import torch, flash_attn, transformers, torchcodec, gr00t"                 # groot
python -c "import torch, flash_attn, wall_x, wall_x.model.core.ops._cuda_ext_bin"     # wall
python -c "import torch, flash_attn, torchcodec, utils3d, moge, mdm, lingbotvla"      # lingbot
python -c "import torch, flash_attn, mibot.models, robot_policy_suite.methods.xr1.datamodule"  # xr1
python -c "import torch, openpi, openpi_client"                                       # openpi
```

Environments are not relocatable, because interpreters, console scripts and editable installs
use absolute paths. Rebuild an environment with `setup.sh` instead of copying it.
