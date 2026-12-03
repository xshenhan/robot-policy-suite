# Concepts

This page defines the configuration files and the terms used throughout the documentation.

## Configuration files

RPS is configured with four kinds of YAML file, listed below. Environment variables such as
`${NAME}` are expanded in the YAML text before it is parsed; quote such paths in YAML lists, for
example `roots: ["${DATA_ROOT}"]`.

| File | Describes | Examples |
|---|---|---|
| Task YAML | your data: where the episodes are, cameras and image size, the prompt, the action space | `configs/tasks/task.example.yaml` |
| Policy YAML | the method, its model settings, which trainer runs it and the training budget (`train:`) | `configs/policies/*.yaml` |
| Site YAML | a machine: the allocation (`training.nodes`, `gpus_per_node`) and each upstream trainer's checkout and interpreter (`backends.<method>`) | `configs/sites/site.example.yaml` |
| Deployment YAML | models to serve by name, server settings and robot-client settings | `configs/deploy/example.yaml` |

An **experiment** is a task YAML merged with a policy YAML; where both set a key, the policy
YAML takes precedence (a policy may, for example, set `data.normalization`). Every run writes its
experiment to `experiment.json`, from which `rps serve` recovers how the checkpoint was trained.
Machine-specific files belong in `configs/sites/local/` and `configs/deploy/local/`, which git
ignores.

## Methods and trainers

A **method** is a policy family such as π0.5 or Re3Sim ACT. Each method registers a `Backend`
(`methods/<name>/__init__.py`) that defines how RPS trains, launches and serves it.

- The **RPS training loop** (`training/loop.py`) trains ACT, OpenVLA-OFT, and the LeRobot models
  of π0, π0.5 and SmolVLA. It is a single PyTorch DDP loop that uses the RPS data pipeline,
  normalization, learning-rate schedule and checkpoint format.
- An **upstream trainer** is a method's official training code (OpenPI, GR00T, WALL, LingBot,
  XR1), checked out at a pinned commit (`third_party/sources.json`). `rps train --site` verifies
  that commit, writes the trainer's configuration from the experiment and launches the trainer on
  the site's allocation.
- **`policy.engine`** selects the trainer for π0 (`rps` or `openpi_jax`) and π0.5 (`rps`,
  `openpi_jax` or `openpi_pytorch`). The policy YAMLs are named after the engine.
- Settings that only an upstream trainer reads live under **`upstream.<method>`** in the policy
  YAML (for example WALL's training recipe).

## Data

- An **episode** is one demonstration: a JSON file with per-frame state and actions, plus a video
  per camera ([data format](data.md)).
- The **action space** (`data.action_schema`) defines what a model predicts: joint or end-effector
  targets, absolute or relative to the current state, and for which arms
  ([action spaces](data.md#action-spaces)).
- **`rps prepare`** reads the episodes once and writes what the selected trainer reads into one
  directory, with a `PREPARED.json` index; `rps train --data` finds its inputs there.
- The **horizon** (`policy.horizon`) is how many future actions a model predicts at once (a
  chunk); the **execution horizon** (`policy.execution_horizon`) is how many of them the robot
  executes before asking for the next chunk.

## Training

- The **global batch size** (GBS, `train.global_batch_size`) is the number of samples per
  optimizer update. With equal per-rank batches it is
  `nodes × gpus_per_node × train.batch_size × train.gradient_accumulation`; see
  [training](training.md#batches-in-the-rps-training-loop) for unequal batches. `train.max_steps`
  and `save_interval` count scheduled global batches. In the RPS training loop, a batch without
  supervised targets skips its optimizer update.
- A **checkpoint** of the RPS training loop is a `step_NNNNNN/` directory; `COMPLETED.json` marks a
  checkpoint that every rank has finished writing. Upstream trainers write their own formats, which `rps serve`
  loads through the method's upstream runtime ([training](training.md)).

## Serving

- **`rps serve`** loads a checkpoint and answers observations with action chunks over one
  **transport**: `zmq` (the vendor-independent controller SDK for two-arm layouts, the default)
  or `openpi` (MiBot's joint-space client)
  ([controllers](controllers.md)).
- **Asynchronous execution** lets a client request the next chunk while the current one runs. The
  steps the client will still execute form the **committed prefix**, which a model that supports it
  (XR1) keeps fixed in the next chunk.
