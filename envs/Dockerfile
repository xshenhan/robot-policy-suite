# Builds one image per environment. Build from the repository root:
#
#   docker build -f envs/Dockerfile --build-arg ENV=lerobot -t rps-lerobot .
#
# ENV is one of the environments in envs/README.md. wall compiles CUDA code for one GPU
# architecture: add --build-arg RPS_CUDA_ARCH=8.0 for Ampere or Ada (default 9.0, Hopper).
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ARG ENV
ARG RPS_CUDA_ARCH=9.0

# torchcodec loads the FFmpeg 4.4 shared libraries; python3 runs envs/checkout.py.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git ffmpeg build-essential python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.8.22 /uv /uvx /usr/local/bin/
ENV UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/python CUDA_HOME=/usr/local/cuda

WORKDIR /opt/robot-policy-suite
COPY pyproject.toml LICENSE NOTICE ./
COPY src/ ./src/
COPY third_party/ ./third_party/
COPY patches/ ./patches/
COPY envs/ ./envs/
COPY configs/ ./configs/
RUN RPS_CUDA_ARCH=$RPS_CUDA_ARCH bash /opt/robot-policy-suite/envs/setup.sh "$ENV" /opt/rps

ENV PATH=/opt/rps/venv/bin:$PATH
