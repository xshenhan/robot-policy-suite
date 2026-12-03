#!/usr/bin/env bash
# Builds the environment in which a method trains and serves (envs/README.md maps methods to environments):
#
#   bash envs/setup.sh ENV DIR
#
# ENV: act, openvla, lerobot, openpi, groot, wall, lingbot or xr1; xr1-serve is XR1's
# serving-only subset (rps serve, no training).
# DIR receives the virtual environment (DIR/venv) and, for upstream trainers, the checkout pinned in
# third_party/sources.json (DIR/src/<name>). Packages are installed from the lock envs/ENV.txt.
# Requires git, python3 and uv. wall compiles CUDA code: set CUDA_HOME (CUDA 12.8) and
# RPS_CUDA_ARCH (9.0 for Hopper; 8.0 also covers Ampere and Ada).
set -euo pipefail

usage="usage: bash envs/setup.sh act|openvla|lerobot|openpi|groot|wall|lingbot|xr1|xr1-serve DIR"
ENV=${1:?$usage}
case "$ENV" in act|openvla|lerobot|openpi|groot|wall|lingbot|xr1|xr1-serve) ;; *) echo "$usage" >&2; exit 2 ;; esac
mkdir -p "${2:?$usage}"
DIR=$(cd "$2" && pwd)
RPS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=$DIR/venv/bin/python
# RPS_FLASH_ATTN_BASE overrides the download location of the flash-attn wheel (a mirror or a local file server).
FLASH_ATTN=${RPS_FLASH_ATTN_BASE:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3}

venv() { uv venv --seed --python "$1" "$DIR/venv"; }
lock() { uv pip install --python "$PY" --no-deps -r "$RPS/envs/$ENV.txt"; }
install() { uv pip install --python "$PY" "$@"; }
checkout() { python3 "$RPS/envs/checkout.py" "$1" "$DIR/src/$1"; }

repo=""
case "$ENV" in
  act|openvla|lerobot)
    venv 3.10
    lock ;;
  openpi)
    venv 3.12
    lock
    repo=$(checkout openpi)
    install --no-deps -e "$repo" -e "$repo/packages/openpi-client"
    # OpenPI's PyTorch models replace Gemma, PaliGemma and SigLIP files inside transformers.
    cp -r "$repo/src/openpi/models_pytorch/transformers_replace/." \
      "$("$PY" -c 'import os, transformers; print(os.path.dirname(transformers.__file__))')/" ;;
  groot)
    venv 3.12
    lock
    # Only torchvision is installed from the PyTorch index; its torchcodec build would require NVIDIA NPP.
    install --no-deps --index-url https://download.pytorch.org/whl/cu128 torchvision==0.24.0+cu128
    install --no-deps "$FLASH_ATTN/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
    repo=$(checkout groot)
    install --no-deps -e "$repo" ;;
  wall)
    : "${CUDA_HOME:?wall compiles flash-attn and wall-x; set CUDA_HOME to a CUDA 12.8 toolkit}"
    : "${RPS_CUDA_ARCH:?set RPS_CUDA_ARCH to the GPU architecture, e.g. 9.0 (Hopper) or 8.0 (Ampere, Ada)}"
    venv 3.12
    lock
    export PATH=$CUDA_HOME/bin:$PATH TORCH_CUDA_ARCH_LIST=$RPS_CUDA_ARCH FLASH_ATTN_CUDA_ARCHS=${RPS_CUDA_ARCH//./}
    # No flash-attn wheel exists for torch 2.10. Each compile job needs about 8 GB of RAM.
    FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=${MAX_JOBS:-4} \
      install --no-deps --no-build-isolation flash-attn==2.8.3
    repo=$(checkout wall)
    install --no-deps --no-build-isolation -e "$repo" ;;
  lingbot)
    venv 3.12
    lock
    install --no-deps "$FLASH_ATTN/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
    repo=$(checkout lingbot)
    teachers=$repo/lingbotvla/models/vla/vision_models
    install --no-deps -e "$teachers/lingbot-depth" -e "$teachers/MoGe" -e "$repo" ;;
  xr1|xr1-serve)
    venv 3.12
    lock
    install --no-deps "$FLASH_ATTN/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
    repo=$(checkout xr1)
    install --no-deps -e "$repo" ;;
esac
install --no-deps -e "$RPS"

echo
printf 'Built %s in %s. Activate it with: source %q\n' "$ENV" "$DIR/venv" "$DIR/venv/bin/activate"
if [ -n "$repo" ]; then
  case "$ENV" in openpi) names="pi0 pi05" ;; xr1-serve) names=xr1 ;; *) names=$ENV ;; esac
  echo "Site YAML for rps train --site:"
  echo "backends:"
  for name in $names; do
    python3 -c 'import json, sys
name, repo, python = sys.argv[1:]
print(f"  {name}:\n    repo: {json.dumps(repo, ensure_ascii=False)}\n    python: {json.dumps(python, ensure_ascii=False)}")
' "$name" "$repo" "$PY"
  done
fi
case "$ENV" in
  groot) echo "Serve with: rps serve --site SITE.yaml --task TASK.yaml --policy POLICY.yaml --checkpoint CHECKPOINT --transport zmq --output CACHE_DIR" ;;
  *) echo "Serve with: rps serve --checkpoint CHECKPOINT --transport zmq" ;;
esac
