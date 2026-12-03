"""Training entry point inside OpenPI's JAX process: scripts/train.py (π0 or π0.5) on RPS data.

Reads `upstream.<model>.manifest` from `rps prepare`: compiled arrays of a joint/end-effector space, or,
for ee6d20_anchor and xr1_arms_delta14, the frozen XR1-layout subset. The model, weight loading,
optimizer, EMA, FSDP and Orbax checkpoints are OpenPI's own; the run always resumes when a checkpoint
exists (resume=True).

Patches to OpenPI at the commit pinned in third_party/sources.json:
  - `data_loader.create_torch_dataset` returns `data.openpi.OpenPIDataset` over the manifest.
  - On resume, the data iterator starts at the saved optimizer-update count.
  - `_checkpoints.restore_state` also sets the progress timing baseline at the restored step.
  - The trainer's `init_wandb` additionally wraps `wandb.log` to mirror the loss into metrics.jsonl and
    progress.json (Weights & Biases stays disabled).
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
from pathlib import Path

from robot_policy_suite.config import require
from robot_policy_suite.data.openpi import Inputs, OpenPIDataset, chunk_statistics
from robot_policy_suite.methods.pi.batches import iter_epochs


def settings(cfg):
    """Return the experiment's `upstream.<policy.name>` settings."""
    return cfg["upstream"][cfg["policy"]["name"]]


def compute_stats(cfg, output):
    """Write OpenPI normalization statistics for the manifest to `<output>/assets/rps`, once per run.

    State statistics count each frame once; action statistics cover every chunk offset up to
    `policy.horizon`, in the action space that training feeds to OpenPI.
    """
    manifest = Path(settings(cfg)["manifest"]).resolve()
    import numpy as np
    from openpi.shared import normalize
    schema, horizon = cfg["data"]["action_schema"], cfg["policy"]["horizon"]
    path = output / "assets/rps"
    if (path / "norm_stats.json").is_file():
        return
    stats = {k: normalize.RunningStats() for k in ("state", "actions")}
    rows = json.loads(manifest.read_text())["episodes"]
    for index, row in enumerate(rows):
        array = np.load(row["array_path"], mmap_mode="r", allow_pickle=False)
        for offset, (state, actions) in enumerate(chunk_statistics(array, schema, horizon)):
            if offset == 0:
                stats["state"].update(state)
            # Updating one offset at a time bounds memory regardless of trajectory length and horizon.
            stats["actions"].update(actions)
        if (index + 1) % 50 == 0:
            print(f"OpenPI statistics: {index + 1}/{len(rows)} trajectories", flush=True)
    normalize.save(path, {k: v.get_statistics() for k, v in stats.items()})


def model_config(cfg):
    """Return OpenPI's Pi0Config for `policy.name` and `policy.horizon`."""
    from openpi.models import pi0_config
    pi05 = cfg["policy"]["name"] == "pi05"
    # π0.5 base checkpoints are trained with the discretized state in the prompt.
    return pi0_config.Pi0Config(pi05=pi05, action_horizon=cfg["policy"]["horizon"], discrete_state_input=pi05)


def data_factory(cfg, assets):
    """Return an OpenPI data config factory: RPS input transforms, quantile normalization (assets/rps)."""
    from openpi import transforms
    from openpi.shared import normalize
    from openpi.training import config as config_module

    @dataclasses.dataclass(frozen=True)
    class DataFactory(config_module.DataConfigFactory):
        def create(self, assets_dirs, model_config):
            return config_module.DataConfig(
                # OpenPI requires a repo_id, but only create_torch_dataset (replaced in main) reads it.
                repo_id="rps-prepared", asset_id="rps", norm_stats=normalize.load(assets / "rps"),
                prompt_from_task=False, use_quantile_norm=True, action_sequence_keys=("action",),
                data_transforms=transforms.Group(inputs=[Inputs(tuple(cfg["data"]["cameras"]), cfg["data"]["action_schema"])]),
                model_transforms=config_module.ModelTransformFactory()(model_config))

    return DataFactory(repo_id="rps-prepared")


def weight_loader(policy):
    """Return OpenPI's weight loader for `policy.init`.

    `pretrained` restores the full π0/π0.5 base checkpoint, `vlm` loads only PaliGemma from
    `policy.vlm`, and `scratch` trains the same architecture from random initialization.

    Raises:
        ValueError: If `policy.init` is unknown.
    """
    from openpi.training import weight_loaders
    init = policy.get("init", "pretrained")
    if init == "scratch":
        return weight_loaders.NoOpWeightLoader()
    if init == "vlm":
        from robot_policy_suite.methods.pi.openpi_jax import paligemma
        return paligemma.PaliGemmaWeightLoader(str(paligemma.resolve(policy["vlm"])))
    if init == "pretrained":
        base = Path(require(policy.get("pretrained"), "policy.pretrained")).expanduser()
        return weight_loaders.CheckpointWeightLoader(str(base / "params"))
    raise ValueError("policy.init must be pretrained, vlm or scratch")


def make_config(cfg, output):
    """Translate the experiment's `train` and `policy` settings into OpenPI's TrainConfig.

    The cosine schedule decays over `train.decay_steps` (default `max_steps`) to
    `train.min_learning_rate` (default a tenth of the peak).
    """
    from openpi.training import config as config_module
    from openpi.training import optimizer

    t, p = cfg["train"], cfg["policy"]
    return config_module.TrainConfig(
        name="rps", exp_name="train", project_name="robot-policy-suite", model=model_config(cfg),
        weight_loader=weight_loader(p),
        data=data_factory(cfg, output / "assets"), assets_base_dir=str(output / "assets"),
        checkpoint_base_dir=str(output / "checkpoints"),
        batch_size=t["global_batch_size"], num_workers=t["workers"], num_train_steps=t["max_steps"],
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=t["warmup_steps"], peak_lr=t["learning_rate"],
            decay_steps=t.get("decay_steps", t["max_steps"]), decay_lr=t.get("min_learning_rate", t["learning_rate"] / 10)),
        optimizer=optimizer.AdamW(weight_decay=t["weight_decay"], clip_gradient_norm=t["max_grad_norm"]),
        ema_decay=t.get("ema_decay"), fsdp_devices=t.get("fsdp_devices", 1),
        # Keep every save; OpenPI otherwise retains only the latest checkpoint.
        save_interval=t["save_interval"], keep_period=t["save_interval"], log_interval=t["log_interval"],
        seed=t["seed"], wandb_enabled=False, overwrite=False, resume=True)


def install_resume_batches(checkpoints, loader_class, seed):
    """Patch OpenPI so that a resumed run continues the batch order where the checkpoint left it.

    Args:
        checkpoints: OpenPI's `_checkpoints` module as imported by scripts/train.py.
        loader_class: OpenPI's TorchDataLoader class.
        seed: The training seed, passed to `batches.iter_epochs`.
    """
    initialize = checkpoints.initialize_checkpoint_dir
    original_iter = loader_class.__iter__
    completed_steps = 0

    def initialize_and_position(*args, **kwargs):
        nonlocal completed_steps
        manager, resuming = initialize(*args, **kwargs)
        # The JAX loop saves under its zero-based loop index after performing that update.
        completed_steps = int(manager.latest_step()) + 1 if resuming else 0
        return manager, resuming

    def training_batches(self):
        return iter_epochs(self, original_iter, completed_steps, seed)

    checkpoints.initialize_checkpoint_dir = initialize_and_position
    loader_class.__iter__ = training_batches


def main():
    """Command-line entry point: compute statistics (`--stats-only`) or run OpenPI's patched trainer."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stats-only", action="store_true")
    args = parser.parse_args()
    cfg, output = json.loads(Path(args.experiment).read_text()), Path(args.output).resolve()
    if args.stats_only:
        return compute_stats(cfg, output)
    import jax

    manifest = Path(settings(cfg)["manifest"]).resolve()
    config = make_config(cfg, output)
    from openpi.training import data_loader
    image_size = tuple(cfg["data"]["image_size"])
    data_loader.create_torch_dataset = lambda data_config, action_horizon, model_config: OpenPIDataset(
        manifest, cfg["data"]["action_schema"], action_horizon, image_size)
    # scripts/train.py is not a package module; load it by path so that its globals can be patched.
    spec = importlib.util.spec_from_file_location("rps_openpi_upstream_jax_trainer", Path(args.repo) / "scripts/train.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    install_resume_batches(upstream._checkpoints, data_loader.TorchDataLoader, config.seed)
    # OpenPI reports reduced metrics through wandb.log(info, step=<zero-based step>); mirror them locally
    # on the first process, recording the one-based count of completed updates.
    from robot_policy_suite.training.progress import ProgressWriter
    writer = ProgressWriter(output, cfg["train"]["global_batch_size"]) if jax.process_index() == 0 else None
    restore = upstream._checkpoints.restore_state
    # Set the progress timing baseline at the restored step; a fresh run (step 0) also clears old metrics.
    def restore_and_time(checkpoint_manager, state, data_loader, step=None):
        state = restore(checkpoint_manager, state, data_loader, step=step)
        if writer:
            writer.begin(int(state.step))
        return state
    upstream._checkpoints.restore_state = restore_and_time
    init_wandb = upstream.init_wandb
    def init_and_mirror(*args, **kwargs):
        init_wandb(*args, **kwargs)
        # wandb.init rebinds wandb.log, so wrap it only afterwards.
        log = upstream.wandb.log
        def mirrored(data, step=None, **kw):
            if writer and step is not None and "loss" in data:
                writer.log(int(step) + 1, {"loss": float(data["loss"])})
            return log(data, step=step, **kw)
        upstream.wandb.log = mirrored
    upstream.init_wandb = init_and_mirror
    upstream.main(config)


if __name__ == "__main__":
    main()
