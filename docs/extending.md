# Adding a method

A method is a policy family that RPS can train or serve. Each method is described by a `Backend`
(`src/robot_policy_suite/backends.py`) whose entry points are lazy `"module:function"` strings, so
listing the methods never imports a model library.

A method inside RPS is a package `src/robot_policy_suite/methods/<name>/`. Its `__init__.py`
defines `BACKEND` (or a tuple `BACKENDS`) and imports no heavy dependencies. Packages whose name
starts with an underscore (`_lerobot_vla`, `_wall_lingbot`) hold code shared by several methods and
register nothing. An external package registers its backend through an entry point:

```toml
[project.entry-points."robot_policy_suite.backends"]
my_policy = "my_package.rps:backend"
```

```python
from robot_policy_suite.backends import Backend

backend = Backend(
    name="my_policy",
    description="My policy",
    build_training="my_package.rps.model:build_training",
    load_runtime="my_package.rps.model:load_runtime",
    validate="my_package.rps:validate",
)
```

## Backend fields and file roles

The `Backend` fields below name the functions that RPS calls and the contract each must meet:

| Backend field | Module:function | Called by | Contract |
| --- | --- | --- | --- |
| `build_training` | `model.py:build_training(cfg, normalizer)` | RPS training loop | returns `(module, collator)` |
| `load_runtime` | `model.py:load_runtime(cfg, normalizer, checkpoint)` | `rps serve`, RPS-loop checkpoints | restored `(module, collator)` |
| `load_upstream_runtime` | `runtime.py:load_upstream_runtime(cfg, checkpoint, experiment_dir, device)` | `rps serve`, upstream checkpoints | object with `predict_sample(sample)` |
| `upstream_launcher` | `launch.py:render(cfg, site, mode, output, checkpoint, host, port, *, runtime_args=())` | `rps train/serve --site` | launch plan |
| `validate` | `__init__.py:validate(cfg)` | `config.experiment(task, policy)` | raises on an unsupported experiment |

A backend that provides `load_runtime` or `load_upstream_runtime` but neither `build_training` nor
`upstream_launcher` is serving-only; `rps backends` lists it as `serving only`.

Upstream trainer plugins handle their own data preparation: put the data paths in the experiment
config and run `rps train` without `--data`.

A method package uses the following file names:

| File | Role |
| --- | --- |
| `__init__.py` | the Backend and `validate`; no heavy imports |
| `model.py` | the model the RPS training loop trains, and its two factories |
| `runtime.py` | `rps serve` for checkpoints written by the upstream trainer |
| `launch.py` | the upstream trainer's launch plan |
| `upstream_entry.py` | code that runs inside the upstream trainer's process |
| other names (`stats.py`, `export.py`) | named by what they do |

π0 and π0.5 have one subpackage per OpenPI engine (`pi/openpi_jax/`, `pi/openpi_pytorch/`) with the
same `launch.py` and `upstream_entry.py` roles; `pi/__init__.py:ENGINES` defines the trainer and
inputs of each `policy.engine`. SmolVLA consists of a descriptor only; its model is
`_lerobot_vla/model.py`.

## Contracts

A module returned by `build_training` implements `forward(batch)`, which returns a scalar loss,
as well as `predict(batch)`, `save_modules(directory)` and `load_modules(directory)`. The collator
consumes `RobotDataset.raw()` samples, and predictions are normalized actions in the action space.
Set `use_ema`, `autocast_bf16` and `find_unused_parameters` when needed. The training loop is
responsible for DDP, batching, the optimizer, checkpoints and the `train:` keys it reads
(`training/options.py`).

`predict_sample` of an upstream runtime returns physical actions in the task's action space; the
server is responsible for the robot transport.

`rps serve --site` forwards explicitly supplied RPS runtime flags as `runtime_args` flag/value
pairs; the [GR00T server](act-groot.md#deploy) is an example.

A launch plan is a dict `{argv, cwd, env}` with optional `prepare` (writes files),
`before`/`before_lock` and `distributed_before` entries (`upstream/launch.py`). Rendering a plan
must not write anything: every file write belongs in `prepare`, which runs only when the plan is
executed, so that `--dry-run` writes nothing. A launcher rejects unsupported modes and checks the
global batch. Add the upstream trainer's `train:` keys to `training/options.py` and record its
source pin in `third_party/sources.json`.

`validate` checks the task and policy settings read by `config.experiment`. Model dependencies
belong in the method's environment. Set `robot_verified` after the method has been evaluated on a
real robot.
