"""Registry of policy methods, shared by configuration, training and serving.

Each method describes itself with a `Backend` in `robot_policy_suite/methods/<name>/__init__.py`
(as `BACKEND`, or `BACKENDS` for several). Entry points are ``"module:function"`` strings that are
imported only when used, so listing methods never loads a model library. Third-party packages
register methods through the ``robot_policy_suite.backends`` entry-point group, with a `Backend`
or a zero-argument factory that returns one. docs/extending.md describes each field.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module, metadata
from typing import Callable


@dataclass(frozen=True)
class Backend:
    """How `rps` trains, launches and serves one method.

    Every entry point is optional and is either a callable or a ``"module:function"`` string
    resolved on first use (`resolve`).
    """

    name: str  # Matches `policy.name` in the policy YAML.
    description: str  # One-line summary printed by `rps backends`.
    # RPS training loop: `build_training(cfg, normalizer) -> (model, collate)`; training/loop.py
    # trains the model.
    build_training: str | Callable | None = None
    # `rps serve` for RPS training-loop checkpoints:
    # `load_runtime(cfg, normalizer, checkpoint) -> (model, collate)`.
    load_runtime: str | Callable | None = None
    # `rps serve` for checkpoints written by the upstream trainer:
    # `load_upstream_runtime(cfg, checkpoint, experiment_dir, device)`. The returned runtime owns
    # its preprocessing (normalization, image resizing, action decoding).
    load_upstream_runtime: str | Callable | None = None
    # `rps train` and `rps serve --site` with the upstream trainer:
    # `upstream_launcher(cfg, site, mode, output, checkpoint, host, port)` returns a launch plan
    # (upstream/launch.py). When serving with runtime flags set, `runtime_args` is also passed:
    # flag/value pairs, with experiment and recording directories resolved against the caller's
    # working directory.
    upstream_launcher: str | Callable | None = None
    # `validate(cfg)` checks the merged task + policy configuration before anything runs.
    validate: str | Callable | None = None
    robot_verified: str = ""  # What was tested on a real robot; empty when nothing was.
    use_ema: bool = False  # RPS training loop: keep and serve an EMA copy of the weights.
    autocast_bf16: bool = False  # RPS training loop: run the forward pass under bf16 autocast.
    find_unused_parameters: bool = False  # RPS training loop: passed to DDP's find_unused_parameters.
    notes: str = ""  # Free-form remarks printed by `rps backends`.


def resolve(value):
    """Return `value` if it is callable, else import the ``"module:function"`` it names."""
    if callable(value):
        return value
    module, name = value.split(":", 1)
    return getattr(import_module(module), name)


_REGISTRY: dict[str, Backend] = {}
_DISCOVERED = False


def _register(registry, backend: Backend):
    registry[backend.name] = backend
    return backend


def register(backend: Backend):
    """Register `backend` under its name and return it."""
    return _register(_REGISTRY, backend)


def _discover():
    """Import the built-in method packages and entry-point plugins, once per process."""
    global _DISCOVERED, _REGISTRY
    if _DISCOVERED:
        return
    registry = _REGISTRY.copy()
    import pkgutil

    from robot_policy_suite import methods
    for info in pkgutil.iter_modules(methods.__path__):
        if not info.ispkg or info.name.startswith("_"):  # `_*` packages hold code shared by methods.
            continue
        module = import_module(f"{methods.__name__}.{info.name}")
        for backend in getattr(module, "BACKENDS", ()) + ((module.BACKEND,) if hasattr(module, "BACKEND") else ()):
            _register(registry, backend)
    entries = metadata.entry_points()
    for ep in entries.select(group="robot_policy_suite.backends"):
        value = ep.load()
        backend = value if isinstance(value, Backend) else value()
        _register(registry, backend)
    _REGISTRY = registry
    _DISCOVERED = True


def get(name: str) -> Backend:
    """Return the backend registered as `name`.

    Raises:
        ValueError: If no method has that name.
    """
    _discover()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown policy {name!r}; available: {', '.join(sorted(_REGISTRY))}") from None


def available():
    """Return every registered backend, sorted by name."""
    _discover()
    return tuple(_REGISTRY[k] for k in sorted(_REGISTRY))


def upstream_trainer(cfg) -> bool:
    """Return whether `rps train` runs the method's upstream trainer instead of the RPS training loop.

    A method with both trainers uses its upstream trainer unless `policy.engine` is ``rps``.
    """
    backend = get(cfg["policy"]["name"])
    if backend.upstream_launcher is None:
        return False
    if backend.build_training is None:
        return True
    return cfg["policy"].get("engine") != "rps"
