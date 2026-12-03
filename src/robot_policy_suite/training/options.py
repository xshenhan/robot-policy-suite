"""The `train:` keys each trainer reads.

The same `train:` block configures every trainer, but each reads a different set of keys. Each method's
`validate` checks the block against its trainer's set below, so a key that trainer would ignore is an
error rather than a silent no-op. docs/training.md explains every key. No heavyweight imports: `rps`
validates before any model library loads.
"""
from __future__ import annotations

from dataclasses import dataclass

# Budget keys that every trainer `rps` launches reads.
BUDGET = frozenset({"max_steps", "batch_size", "gradient_accumulation", "global_batch_size", "save_interval",
                    "log_interval"})


@dataclass(frozen=True)
class TrainKeys:
    """The `train:` keys one trainer reads."""

    trainer: str  # how error messages name the trainer
    required: frozenset
    optional: frozenset = frozenset()
    elsewhere: str = ""  # where the trainer's other settings live


TRAINERS = {
    # training/loop.py. EMA_KEYS are added for methods whose Backend sets use_ema.
    "rps": TrainKeys(
        "The RPS training loop",
        BUDGET | {"learning_rate", "weight_decay", "workers", "seed"},
        frozenset({"warmup_steps", "max_grad_norm", "allow_tf32", "rank_batch_sizes", "sampling", "scheduler", "cosine_min_ratio",
                   "decay_milestones", "decay_gamma"})),
    # methods/groot/launch.py; the pinned launcher fixes seed, log_interval and max_grad_norm.
    "groot": TrainKeys(
        "GR00T's trainer",
        BUDGET | {"learning_rate", "weight_decay", "warmup_steps", "workers"},
        frozenset({"seed", "max_grad_norm"}),
        "GR00T resumes with upstream.groot.resume_from_checkpoint and keeps upstream.groot.save_total_limit "
        "checkpoints"),
    # methods/_wall_lingbot/launch.py writes these into the WALL recipe.
    "wall": TrainKeys(
        "WALL's trainer",
        BUDGET | {"learning_rate", "warmup_steps", "seed"},
        frozenset({"weight_decay", "workers", "max_grad_norm", "keep_checkpoint_every", "keep_last_checkpoints"}),
        "WALL's other optimizer settings are in the recipe's hyperparams (upstream.wall.config)"),
    # methods/_wall_lingbot/launch.py writes these into the LingBot recipe.
    "lingbot": TrainKeys(
        "LingBot's trainer",
        BUDGET | {"learning_rate", "seed"},
        frozenset({"workers"}),
        "LingBot's optimizer, warmup and schedule are in the recipe's train section (upstream.lingbot.config)"),
    # methods/pi/openpi_jax: OpenPI's TrainConfig.
    "openpi_jax": TrainKeys(
        "The OpenPI JAX trainer",
        BUDGET | {"learning_rate", "weight_decay", "warmup_steps", "workers", "seed", "max_grad_norm"},
        frozenset({"min_learning_rate", "decay_steps", "ema_decay", "fsdp_devices"})),
    # methods/pi/openpi_pytorch: OpenPI's TrainConfig, plus the EMA that RPS adds (ema_decay).
    "openpi_pytorch": TrainKeys(
        "The OpenPI PyTorch trainer",
        BUDGET | {"learning_rate", "weight_decay", "warmup_steps", "workers", "seed", "max_grad_norm"},
        frozenset({"min_learning_rate", "decay_steps", "ema_decay", "precision"})),
    # methods/xr1/launch.py turns these into XR1's Hydra overrides.
    "xr1": TrainKeys(
        "XR1's trainer",
        frozenset({"max_steps", "batch_size", "gradient_accumulation", "global_batch_size", "learning_rate",
                   "save_interval"}),
        frozenset({"min_learning_rate"}),
        "XR1's other settings are in its Hydra configs"),
}
# RPS training loop with Backend.use_ema: decay = min(ema_max_decay, 1 - (1 + step) ** -ema_power).
EMA_KEYS = frozenset({"ema_power", "ema_max_decay"})


def check(train, trainer, extra=frozenset()):
    """Check a `train:` block against the keys `trainer` (a `TRAINERS` name) reads.

    `extra` lists further keys to accept. The RPS training loop also requires `warmup_steps` with
    its cosine scheduler.

    Raises:
        ValueError: If a required key is missing or a key is not read by the trainer.
    """
    keys = TRAINERS[trainer]
    required = keys.required
    cosine = trainer == "rps" and (train.get("scheduler") or "cosine") == "cosine"
    if cosine:
        required = required | {"warmup_steps"}
    missing = sorted(required - set(train))
    if missing:
        raise ValueError(f"Set train.{', train.'.join(missing)} ({keys.trainer} reads them)")
    unknown = sorted(set(train) - keys.required - keys.optional - set(extra))
    if unknown:
        where = f"; {keys.elsewhere}" if keys.elsewhere else ""
        raise ValueError(f"{keys.trainer} does not read train.{', train.'.join(unknown)}: remove "
                         f"{'it' if len(unknown) == 1 else 'them'}{where} (docs/training.md lists the keys of "
                         "each trainer)")
