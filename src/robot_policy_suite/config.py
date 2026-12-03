"""YAML configuration: loading and merging task, policy and site files, and per-run caches.

An experiment is a task YAML (data, cameras, prompt, action space) merged with a policy YAML
(model, trainer, training budget); keys in the policy YAML win. A site YAML describes a machine
(GPU allocation, upstream checkouts) and a deployment YAML names the models to serve.
"""
from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from pathlib import Path

import yaml

# `${NAME}` placeholders left in configuration strings: `load` expands set variables, so any that
# remain name unset ones.
UNSET_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def load(path: str | Path) -> dict:
    """Load a YAML file, expanding `~` in its path and environment variables in its text."""
    return yaml.safe_load(os.path.expandvars(Path(path).expanduser().read_text()))


def require(value, key: str):
    """Return `value` of the configuration key `key`.

    Raises:
        ValueError: If `value` is empty or still names an unset environment variable.
    """
    if value is None or value == "":
        raise ValueError(f"Set {key}")
    names = UNSET_VARIABLE.findall(str(value))
    if names:
        raise ValueError(f"{key} is {value!r}; set the environment variable {', '.join(names)}")
    return value


def policy_name(cfg: dict) -> str:
    return cfg["policy"]["name"]


def migrate(cfg: dict) -> dict:
    """Convert an experiment in the legacy `native` layout to the `upstream` layout.

    Legacy experiment.json files keep upstream-trainer settings under `native.<method>` and the π
    engine as `native.<method>.engine`, where `openpi` names the PyTorch trainer. Returns a
    converted copy, or `cfg` itself when it has no `native` section.
    """
    if "native" not in cfg:
        return cfg
    cfg = copy.deepcopy(cfg)

    for method, settings in cfg.pop("native").items():
        settings = dict(settings)
        engine = settings.pop("engine", None)
        if engine and method == policy_name(cfg):
            cfg["policy"].setdefault("engine", "openpi_pytorch" if engine == "openpi" else engine)
        if settings:
            upstream = cfg.setdefault("upstream", {})
            upstream[method] = merge(settings, upstream.get(method, {}))
    return cfg


def merge(base: dict, updates: dict) -> dict:
    """Return a deep copy of `base` with `updates` merged in recursively; `updates` wins."""
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def experiment(task: str | Path, policy: str | Path) -> dict:
    """Load a task YAML and a policy YAML and return the merged, validated experiment.

    Keys in the policy YAML win. The method's `Backend.validate` checks the result.

    Raises:
        ValueError: If `task`, `prompt`, `data` or `train` is missing, or validation fails.
    """
    cfg = merge(load(task), load(policy))
    name = policy_name(cfg)
    cfg = migrate(cfg)
    for key in ["task", "prompt", "data", "train"]:
        if key not in cfg:
            raise ValueError(f"Missing {key}")
    from robot_policy_suite.backends import get, resolve
    backend = get(name)
    if backend.validate:
        resolve(backend.validate)(cfg)
    return cfg


def write_json(path: str | Path, value) -> None:
    """Write `value` as JSON atomically: to a temporary file beside `path`, fsynced, then renamed.

    Raises:
        ValueError: If `value` contains NaN or infinite numbers.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


# Environment variable of each download or compiler cache -> its folder under `<output>/cache`.
CACHE_DIRS = {"XDG_CACHE_HOME": "xdg", "HF_HOME": "huggingface", "PIP_CACHE_DIR": "pip",
              "TORCH_HOME": "torch", "TORCH_EXTENSIONS_DIR": "extensions", "TRITON_CACHE_DIR": "triton",
              "TORCHINDUCTOR_CACHE_DIR": "inductor", "OPENPI_DATA_HOME": "openpi", "UV_CACHE_DIR": "uv",
              "TMPDIR": "tmp"}


def cache_env(output: str | Path, keep_existing: bool = False) -> dict[str, str]:
    """Return the current environment with every cache and temporary directory under `<output>/cache`.

    Creates nothing: `use_cache_env` (for this process) and `upstream.launch.launch` (for a
    launched command) create the directories before anything runs. Training pins every cache to
    its run. Serving passes `keep_existing=True` so that a deployment can point a cache at shared,
    pre-downloaded assets (e.g. `HF_HOME` holding a model's processor); only the variables it
    leaves unset move under the run.
    """
    root = Path(output).resolve() / "cache"
    env = dict(os.environ)
    for key, folder in CACHE_DIRS.items():
        if not (keep_existing and os.environ.get(key)):
            env[key] = str(root / folder)
    # Unix sockets (torch, DeepSpeed, multiprocessing) live under TMPDIR, and their paths must stay
    # under the 108-byte limit. RPS_TMPDIR supplies a short path unless serving already has a TMPDIR.
    if os.environ.get("RPS_TMPDIR") and not (keep_existing and os.environ.get("TMPDIR")):
        env["TMPDIR"] = os.environ["RPS_TMPDIR"]
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def create_cache_dirs(env: dict[str, str]) -> None:
    """Create the directories `cache_env` placed in `env`; caches it kept or never set are left alone."""
    for key, folder in CACHE_DIRS.items():
        path = Path(env.get(key, ""))
        if path.name == folder and path.parent.name == "cache":
            path.mkdir(parents=True, exist_ok=True)
    if env.get("TMPDIR") and env.get("TMPDIR") == os.environ.get("RPS_TMPDIR"):
        Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)


def use_cache_env(output: str | Path, keep_existing: bool = False) -> None:
    """Point this process's caches at `<output>/cache`; call before importing torch or model libraries."""
    env = cache_env(output, keep_existing)
    create_cache_dirs(env)
    os.environ.update(env)
