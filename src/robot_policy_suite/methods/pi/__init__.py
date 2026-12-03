"""Method registration for π0 and π0.5, with a choice of trainer per experiment.

`policy.engine` selects the trainer, and with it the checkpoint format and the data `rps prepare`
writes. `ENGINES` is the single place that defines what each engine does:

    rps             the RPS training loop fine-tunes LeRobot's model (`methods._lerobot_vla.model`)
    openpi_jax      the official OpenPI JAX trainer (`openpi_jax/launch.py`, `openpi_jax/upstream_entry.py`)
    openpi_pytorch  the official OpenPI PyTorch trainer, π0.5 only (`openpi_pytorch/`)

`rps serve` loads checkpoints of the RPS training loop with `_lerobot_vla.model.load_runtime`, and
checkpoints of either OpenPI trainer with `runtime.load_upstream_runtime`.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module

from robot_policy_suite.backends import Backend


@dataclass(frozen=True)
class Engine:
    """A trainer that `policy.engine` can select for π0 and π0.5."""

    models: tuple[str, ...]  # The π models this engine trains.
    trainer: str  # Name in training/options.TRAINERS that defines the accepted `train:` keys.
    launch: str | None  # Module whose render() builds the launch plan; None for the RPS training loop.


# prepared_inputs() lists the prepared data each engine's trainer reads.
ENGINES = {
    "rps": Engine(("pi0", "pi05"), "rps", None),
    "openpi_jax": Engine(("pi0", "pi05"), "openpi_jax", f"{__name__}.openpi_jax.launch"),
    "openpi_pytorch": Engine(("pi05",), "openpi_pytorch", f"{__name__}.openpi_pytorch.launch"),
}


def engine(cfg):
    """Return the experiment's `policy.engine` after checking that the π model supports it.

    Raises:
        ValueError: If the engine is unset or does not train `policy.name`.
    """
    name, selected = cfg["policy"]["name"], cfg["policy"].get("engine")
    supported = [key for key, value in ENGINES.items() if name in value.models]
    if selected not in supported:
        raise ValueError(f"Set policy.engine to one of {', '.join(supported)} (now {selected!r}); "
                         f"configs/policies/{name}_*.yaml show each")
    return selected


def prepared_inputs(cfg):
    """List what the selected engine's trainer reads from the output of `rps prepare`.

    Returns:
        list[tuple[str, str]]: `(setting, prepared kind)` pairs. The setting is an argument of the RPS
        training loop or an `upstream.<model>` key (see `data/prepared.py`).
    """
    from robot_policy_suite.data import spaces
    selected = engine(cfg)
    if selected == "rps":
        return [("manifest", "manifest"), ("normalize", "normalize")]
    if selected == "openpi_pytorch" and not spaces.is_space(cfg["data"]["action_schema"]):
        return [("dataset", "lerobot")]
    return [("manifest", "manifest")]


def validate(cfg):
    """Check a π0/π0.5 experiment for the trainer that `policy.engine` selects."""
    from robot_policy_suite.methods.validation import upstream
    selected = engine(cfg)
    if selected == "rps":
        from robot_policy_suite.methods._lerobot_vla import validate as lerobot_vla
        return lerobot_vla(cfg)
    from robot_policy_suite.data.openpi import CAMERAS

    upstream(cfg, ENGINES[selected].trainer)
    cameras = cfg["data"]["cameras"]
    if len(cameras) != len(CAMERAS) or set(cameras) != set(CAMERAS):
        raise ValueError(f"Set data.cameras to the OpenPI cameras {', '.join(CAMERAS)}, once each")
    if selected == "openpi_pytorch":
        from robot_policy_suite.data import spaces
        from robot_policy_suite.data.actions import SCHEMA
        if cfg["data"]["action_schema"] != SCHEMA and not spaces.is_space(cfg["data"]["action_schema"]):
            raise ValueError("The OpenPI PyTorch trainer reads ee6d20_anchor or a joint/end-effector space")


def render(cfg, site, mode, output, checkpoint=None, host="0.0.0.0", port=7009, *, runtime_args=()):
    """Build the launch plan of the upstream trainer that `policy.engine` selects.

    Only training is launched here; `rps serve` loads OpenPI checkpoints itself.

    Raises:
        ValueError: If `mode` is not "train" or the engine is the RPS training loop.
    """
    if mode != "train":
        raise ValueError("Serve OpenPI checkpoints with `rps serve --checkpoint` (without --site)")
    selected = engine(cfg)
    if ENGINES[selected].launch is None:
        raise ValueError("Use `rps train` for policy.engine rps. It dispatches the RPS training loop outside "
                         "the upstream launcher.")
    return import_module(ENGINES[selected].launch).render(
        cfg, site, mode, output, checkpoint, host, port, runtime_args=runtime_args)


# LeRobot's π0/π0.5 keep parameters that never reach the loss (e.g. π0.5's unused state projection),
# hence find_unused_parameters for DDP.
COMMON = dict(
    build_training="robot_policy_suite.methods._lerobot_vla.model:build_training",
    load_runtime="robot_policy_suite.methods._lerobot_vla.model:load_runtime",
    load_upstream_runtime=f"{__name__}.runtime:load_upstream_runtime",
    upstream_launcher=f"{__name__}:render",
    validate=validate, find_unused_parameters=True,
    )
BACKENDS = (
    Backend("pi05", "Physical Intelligence pi0.5", **COMMON,
            robot_verified="engine openpi_jax, engine openpi_pytorch, engine rps; served by rps serve across all six spaces"),
    Backend("pi0", "Physical Intelligence pi0", **COMMON,
            robot_verified="engine openpi_jax, engine rps; served by rps serve across all six spaces"),
)
