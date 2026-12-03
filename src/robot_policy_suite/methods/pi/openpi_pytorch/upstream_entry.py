"""Training entry point inside OpenPI's PyTorch processes: scripts/train_pytorch.py with RPS data and patches.

`openpi_pytorch/launch.py` builds the command; a first `--stats-only` pass computes the normalization
statistics without crossing episode boundaries. The model, loss, optimizer, DDP setup and checkpoint
format are OpenPI's own. Training resumes when a complete `<step>` checkpoint exists (OpenPI publishes
one by renaming `tmp_<step>`).

Patches to OpenPI at the commit pinned in third_party/sources.json:
  - `data_loader.create_torch_dataset` (joint/end-effector spaces): `data.openpi.OpenPIDataset` over the
    `rps prepare` manifest instead of a LeRobot dataset.
  - The trainer module's `safetensors`: a shim (`Weights`) that, with train.ema_decay, saves EMA weights
    as model.safetensors and raw weights as train_model.safetensors, and resumes both. OpenPI's PyTorch
    trainer has no EMA; this adds the JAX trainer's EMA through optimizer step hooks.
  - `data_loader.TorchDataLoader.__iter__`: one pass per epoch, calling the sampler's set_epoch; OpenPI's
    infinite loader repeats a single distributed permutation.
  - The trainer's `save_checkpoint`: saves after every save_interval completed updates and at the last
    step (OpenPI's predicate treats the step as zero-based).
  - `PI0Pytorch` (policy.init: vlm): loads PaliGemma's original weights after OpenPI's initialization.
  - A logging handler that parses OpenPI's "step=N loss=L" lines into metrics.jsonl and progress.json.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib.util
import json
import logging
from pathlib import Path

import numpy as np

from robot_policy_suite.config import require
from robot_policy_suite.data.openpi import Inputs, relative_actions
from robot_policy_suite.methods.pi.batches import iter_epochs

# With an EMA, model.safetensors holds the averaged weights (what inference loads, as OpenPI JAX
# checkpoints "params" from ema_params) and this file holds the raw weights that training resumes from.
TRAIN_WEIGHTS = "train_model.safetensors"


def space_manifest(cfg):
    """Return the `rps prepare` manifest (upstream.pi05.manifest) for joint/end-effector spaces, else None.

    As with OpenPI JAX, these spaces read the manifest instead of a LeRobot export.
    """
    from robot_policy_suite.data import spaces
    if not spaces.is_space(cfg["data"]["action_schema"]):
        return None
    manifest = Path(cfg["upstream"]["pi05"]["manifest"]).resolve()
    return manifest


def compute_space_stats(cfg, output, manifest):
    """Write OpenPI normalization statistics for a joint/end-effector space to `output/assets/rps`.

    State statistics count each frame once; action statistics cover every chunk offset. Existing
    statistics are kept.
    """
    from openpi.shared import normalize

    from robot_policy_suite.data.openpi import chunk_statistics
    path = output / "assets/rps"
    if (path / "norm_stats.json").is_file():
        return
    stats = {k: normalize.RunningStats() for k in ("state", "actions")}
    for row in json.loads(manifest.read_text())["episodes"]:
        array = np.load(row["array_path"], mmap_mode="r", allow_pickle=False)
        for offset, (state, actions) in enumerate(chunk_statistics(array, cfg["data"]["action_schema"], cfg["policy"]["horizon"])):
            if offset == 0:
                stats["state"].update(state)
            stats["actions"].update(actions)
    normalize.save(path, {k: v.get_statistics() for k, v in stats.items()})


def compute_stats(cfg, output):
    """Prepare the training data and its normalization statistics (`--stats-only`).

    Joint/end-effector spaces use the `rps prepare` manifest. Otherwise the dataset is exported to a
    LeRobot v2.1 copy under `output/lerobot`, and the statistics cover states and relative actions at
    every chunk offset, without crossing episode boundaries. Existing statistics are kept.

    Raises:
        ValueError: If a parquet file holds more than one episode, or there are no frames.
    """
    import pyarrow.parquet as pq
    from openpi.shared import normalize
    manifest = space_manifest(cfg)
    if manifest:
        return compute_space_stats(cfg, output, manifest)
    from robot_policy_suite.data.export.wall_lingbot import export
    # The GR00T-format source dataset lacks the v2.1 episode statistics that LeRobot expects, so build an
    # OpenPI copy with unchanged absolute vectors and shared videos; the source is never modified.
    root = export(cfg["upstream"]["pi05"]["dataset"], output / "lerobot", "openpi",
                  cfg=cfg)
    path = output / "assets/rps"
    if (path / "norm_stats.json").is_file():
        return
    stats = {k: normalize.RunningStats() for k in ("state", "actions")}
    frames = 0
    for file in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(file, columns=["observation.state", "action", "episode_index"])
        if len(set(table["episode_index"].to_pylist())) != 1:
            raise ValueError(f"Expected one episode per parquet: {file}")
        state = np.asarray(table["observation.state"].to_pylist(), np.float32)
        action = np.asarray(table["action"].to_pylist(), np.float32)
        stats["state"].update(state)
        anchors = np.arange(len(state))
        for offset in range(cfg["policy"]["horizon"]):
            # One offset at a time keeps memory bounded regardless of episode length and horizon.
            # Indices past the episode end repeat its last action.
            values = relative_actions(action[np.minimum(anchors + offset, len(action) - 1)], state)
            stats["actions"].update(values)
        frames += len(state)
    if frames == 0:
        raise ValueError("No OpenPI training frames found")
    normalize.save(path, {k: v.get_statistics() for k, v in stats.items()})
    print(f"OpenPI statistics ready: {frames} anchors, {path}", flush=True)


class ParameterEMA:
    """Float32 exponential moving average of the trainable weights, kept on the saving rank only.

    Args:
        decay: EMA decay per optimizer step.
        is_main: Callable returning whether this rank saves checkpoints.
    """

    def __init__(self, decay, is_main):
        self.decay, self.is_main, self.shadow = decay, is_main, {}

    def before_step(self, optimizer, args, kwargs):
        """Optimizer pre-step hook: start tracking any trainable parameter not yet tracked."""
        # Start from the weights before the first update, as OpenPI JAX initializes ema_params.
        if self.is_main():
            for group in optimizer.param_groups:
                for p in group["params"]:
                    if p.requires_grad and id(p) not in self.shadow:
                        self.shadow[id(p)] = (p, p.detach().float().clone())

    def after_step(self, optimizer, args, kwargs):
        """Optimizer post-step hook: move every average toward the updated weights."""
        import torch
        with torch.no_grad():
            for p, average in self.shadow.values():
                average.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)

    @contextlib.contextmanager
    def swapped(self, model):
        """Expose the averages as the module weights while a checkpoint is written."""
        raw = []
        for p in model.parameters():
            if id(p) in self.shadow:
                raw.append((p, p.data))
                p.data = self.shadow[id(p)][1]
        try:
            yield
        finally:
            for p, data in raw:
                p.data = data

    def restore(self, model, saved):
        """Resume the averages from `saved`, the EMA weights of a checkpoint (name -> tensor)."""
        import torch
        # Tied weights are saved under one alias; whichever alias was written restores the shared parameter.
        for name, p in model.named_parameters(remove_duplicate=False):
            if p.requires_grad and id(p) not in self.shadow and name in saved:
                self.shadow[id(p)] = (p, saved[name].to(p.device, torch.float32).clone())


class Weights:
    """Stand-in for the trainer's `safetensors.torch`: EMA-aware checkpoint save and resume.

    Args:
        real: The `safetensors.torch` module; other attributes are delegated to it.
        checkpoint_dir: This run's checkpoint directory; only checkpoints inside it are resumed.
        ema: The run's ParameterEMA, or None without EMA.
    """

    def __init__(self, real, checkpoint_dir, ema):
        self.real, self.checkpoint_dir, self.ema = real, Path(checkpoint_dir).resolve(), ema

    def __getattr__(self, name):
        return getattr(self.real, name)

    def save_model(self, model, filename, *args, **kwargs):
        """Save the weights; with EMA, the averages go to `filename` and raw weights to TRAIN_WEIGHTS."""
        if self.ema is None:
            return self.real.save_model(model, filename, *args, **kwargs)
        self.real.save_model(model, Path(filename).with_name(TRAIN_WEIGHTS), *args, **kwargs)
        with self.ema.swapped(model):
            self.real.save_model(model, filename, *args, **kwargs)

    def load_model(self, model, filename, *args, **kwargs):
        """Load weights; when resuming this run, load the raw weights and restore the averages."""
        path = Path(filename).resolve()
        train = path.with_name(TRAIN_WEIGHTS)
        # Only a resume reads raw weights; fine-tuning from an EMA checkpoint starts from its averages.
        if path.parent.parent != self.checkpoint_dir or not train.is_file():
            return self.real.load_model(model, filename, *args, **kwargs)
        if self.ema is not None and self.ema.is_main():
            self.ema.restore(model, self.real.load_file(str(path)))
        return self.real.load_model(model, train, *args, **kwargs)



def patient_process_group(minutes=60):
    """Default the timeout of `torch.distributed.init_process_group` to `minutes` (one hour).

    OpenPI creates its NCCL group with the 10-minute default timeout, so a rank that stalls on shared
    storage would otherwise kill the run at the next all-reduce.
    """
    import datetime
    import torch.distributed as dist
    original = dist.init_process_group

    def init_process_group(*args, **kwargs):
        kwargs.setdefault("timeout", datetime.timedelta(minutes=minutes))
        return original(*args, **kwargs)

    dist.init_process_group = init_process_group
    return init_process_group


def install_ema(trainer, decay, checkpoint_dir):
    """Install the `Weights` shim and, if `decay` is set, an EMA like the JAX trainer's.

    OpenPI's PyTorch trainer has no EMA; optimizer step hooks add one around its unchanged loop.

    Returns:
        ParameterEMA | None: The EMA, or None when `decay` is None.
    """
    import torch.distributed as dist
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook
    ema = None
    if decay is not None:
        ema = ParameterEMA(float(decay), lambda: not dist.is_initialized() or dist.get_rank() == 0)
        ema.hooks = (register_optimizer_step_pre_hook(ema.before_step), register_optimizer_step_post_hook(ema.after_step))
    trainer.safetensors = type("SafetensorsShim", (), {"torch": Weights(trainer.safetensors.torch, checkpoint_dir, ema)})
    return ema


class EMALogging(logging.Filter):
    """Replace OpenPI's "EMA is not supported" log message with what this entry point actually does."""

    def __init__(self, ema):
        super().__init__()
        self.ema = ema

    def filter(self, record):
        if record.getMessage() == "EMA is not supported for PyTorch training":
            if self.ema is None:
                record.msg = "EMA disabled. model.safetensors holds the training weights."
                record.args = ()
            else:
                record.msg = ("EMA enabled (decay %s). model.safetensors holds EMA weights and "
                              "%s holds the training weights.")
                record.args = (self.ema.decay, TRAIN_WEIGHTS)
        return True



def install_vlm_init(path):
    """Copy PaliGemma's original weights into every π0/π0.5 model the trainer builds (policy.init: vlm).

    OpenPI builds the model with `openpi.models_pytorch.pi0_pytorch.PI0Pytorch(config)`, looked up at
    call time, so a subclass in its place loads the VLM after OpenPI's own initialization and dtype setup.

    Returns:
        type: The installed subclass.
    """
    from openpi.models_pytorch import pi0_pytorch
    from robot_policy_suite.methods.vlm_init import load_paligemma
    base = pi0_pytorch.PI0Pytorch

    class VLMInitialized(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            load_paligemma(self.paligemma_with_expert.paligemma, path)

    pi0_pytorch.PI0Pytorch = VLMInitialized
    return VLMInitialized


def make_config(cfg, output):
    """Build OpenPI's π0.5 TrainConfig from the RPS experiment configuration.

    The data, normalization statistics and checkpoints live under `output`; OpenPI's own EMA is disabled
    because `install_ema` provides it.
    """
    from openpi import transforms
    from openpi.models import pi0_config
    from openpi.shared import normalize
    from openpi.training import config as config_module
    from openpi.training import optimizer

    @dataclasses.dataclass(frozen=True)
    class DataFactory(config_module.DataConfigFactory):
        def create(self, assets_dirs, model_config):
            return config_module.DataConfig(
                repo_id=str(output / "lerobot"), asset_id="rps",
                # Prepared-manifest samples already carry their prompt; LeRobot exports map task_index.
                norm_stats=normalize.load(output / "assets/rps"), prompt_from_task=space_manifest(cfg) is None,
                use_quantile_norm=True, action_sequence_keys=("action",),
                data_transforms=transforms.Group(inputs=[Inputs(tuple(cfg["data"]["cameras"]), cfg["data"]["action_schema"])]),
                model_transforms=config_module.ModelTransformFactory()(model_config))

    t, p = cfg["train"], cfg["policy"]
    # policy.init: scratch trains from random initialization; vlm loads PaliGemma through install_vlm_init.
    pretrained = require(p.get("pretrained"), "policy.pretrained") if p.get("init", "pretrained") == "pretrained" else None
    return config_module.TrainConfig(
        name="rps", exp_name="train", project_name="robot-policy-suite",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=p["horizon"], discrete_state_input=True),
        pytorch_weight_path=pretrained,
        # bfloat16 (OpenPI's default) also stores the master weights and AdamW moments in bfloat16;
        # float32 keeps them in full precision as the JAX trainer does, at higher memory and step cost.
        pytorch_training_precision=t.get("precision", "bfloat16"),
        data=DataFactory(repo_id=str(output / "lerobot")), assets_base_dir=str(output / "assets"), checkpoint_base_dir=str(output / "checkpoints"),
        batch_size=t["global_batch_size"], num_workers=t["workers"], num_train_steps=t["max_steps"],
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=t["warmup_steps"], peak_lr=t["learning_rate"],
            decay_steps=t.get("decay_steps", t["max_steps"]), decay_lr=t.get("min_learning_rate", t["learning_rate"] / 10)),
        optimizer=optimizer.AdamW(weight_decay=t["weight_decay"], clip_gradient_norm=t["max_grad_norm"]),
        save_interval=t["save_interval"], log_interval=t["log_interval"], seed=t["seed"],
        wandb_enabled=False, overwrite=False, resume=False, ema_decay=None)


def main():
    """Compute statistics (`--stats-only`), or install the patches and run OpenPI's training loop."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stats-only", action="store_true")
    args = parser.parse_args()
    cfg, output = json.loads(Path(args.experiment).read_text()), Path(args.output).resolve()
    if args.stats_only:
        return compute_stats(cfg, output)
    config = make_config(cfg, output)
    manifest = space_manifest(cfg)
    if manifest:
        from openpi.training import data_loader as loader_module

        from robot_policy_suite.data.openpi import OpenPIDataset
        image_size = tuple(cfg["data"]["image_size"])
        loader_module.create_torch_dataset = lambda data_config, action_horizon, model_config: OpenPIDataset(
            manifest, cfg["data"]["action_schema"], action_horizon, image_size)
    # OpenPI publishes a checkpoint by renaming tmp_<step> to <step>, and its loader resumes the
    # highest numbered directory, so any numbered directory means there is a run to resume.
    if any(p.name.isdigit() for p in config.checkpoint_dir.glob("*")):
        config = dataclasses.replace(config, resume=True)
    spec = importlib.util.spec_from_file_location("rps_openpi_upstream_trainer", Path(args.repo) / "scripts/train_pytorch.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)

    trainer.init_logging()
    patient_process_group()
    ema = install_ema(trainer, cfg["train"].get("ema_decay"), config.checkpoint_dir)
    if cfg["policy"].get("init", "pretrained") == "vlm":
        install_vlm_init(cfg["policy"]["vlm"])
    ema_logging = EMALogging(ema)
    # OpenPI's loader repeats one fixed distributed permutation unless its sampler is advanced per epoch.
    from openpi.training import data_loader

    original_iter = data_loader.TorchDataLoader.__iter__
    resumed_step = 0

    def training_batches(self):
        return iter_epochs(self, original_iter, resumed_step, config.seed)

    data_loader.TorchDataLoader.__iter__ = training_batches
    # OpenPI's save predicate treats the final step as zero-based although callers pass completed updates.
    save = trainer.save_checkpoint
    def save_completed(model, optimizer, step, config, is_main, data_config):
        if step % config.save_interval == 0 or step == config.num_train_steps:
            return save(model, optimizer, step, dataclasses.replace(config, save_interval=1), is_main, data_config)
    trainer.save_checkpoint = save_completed
    import torch.distributed as dist

    from robot_policy_suite.training.progress import ProgressWriter
    writer = ProgressWriter(output, cfg["train"]["global_batch_size"])
    load_checkpoint = trainer.load_checkpoint
    def load_and_position(*args, **kwargs):
        nonlocal resumed_step
        step = resumed_step = load_checkpoint(*args, **kwargs)
        if not dist.is_initialized() or dist.get_rank() == 0:
            writer.begin(step)
        return step
    trainer.load_checkpoint = load_and_position

    class Progress(logging.Handler):
        """Record OpenPI's "step=N loss=L" log lines on rank zero; N is zero-based."""

        def emit(self, record):
            import re
            match = re.match(r"step=(\d+) loss=([\d.eE+-]+)", record.getMessage())
            if match and (not dist.is_initialized() or dist.get_rank() == 0):
                writer.log(int(match[1]) + 1, {"loss": float(match[2])})
    logging.getLogger().addHandler(Progress())
    logger = logging.getLogger()
    logger.addFilter(ema_logging)
    try:
        trainer.train_loop(config)
    finally:
        logger.removeFilter(ema_logging)


if __name__ == "__main__":
    main()
