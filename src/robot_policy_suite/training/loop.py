"""The RPS training loop: DDP training of a method's `build_training` model on `rps prepare` data.

Methods that train with RPS rather than an upstream trainer (ACT, OpenVLA-OFT, LeRobot
π0/π0.5/SmolVLA) train here. The loop owns the batch schedule (training/batches.py), the
learning-rate schedule, optional EMA, DDP and checkpoints; the method's module owns the model, its
loss and the collator. docs/training.md lists the `train:` keys it reads (training/options.py).

A checkpoint is a directory `step_<N>/`, written as `.step_<N>.partial/` and renamed when complete,
with COMPLETED.json as its last file (training/checkpoints.py); latest.json points at the newest one.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from robot_policy_suite.config import use_cache_env, write_json
from robot_policy_suite.data.dataset import RobotDataset
from robot_policy_suite.data.normalize import Normalizer
from robot_policy_suite.training.batches import SCHEDULES, ddp_loss_scale, rank_batches
from robot_policy_suite.training.checkpoints import COMPLETED, EMA_WEIGHTS, LATEST, mark_completed
from robot_policy_suite.training.progress import ProgressWriter
from robot_policy_suite.training.resume import latest_checkpoint

# EMA decay after `step` updates: min(EMA_MAX_DECAY, 1 - (1 + step) ** -EMA_POWER). Early updates average
# little (decay 0.41 after one update) and the decay rises towards the cap (power-law EMA warm-up).
# Override with train.ema_power and train.ema_max_decay.
EMA_POWER, EMA_MAX_DECAY = 0.75, 0.9999


class EMA:
    """Exponential moving average of the weights, for methods whose `Backend` sets `use_ema`."""

    def __init__(self, module, power=EMA_POWER, max_decay=EMA_MAX_DECAY):
        self.shadow = copy.deepcopy(module).eval().requires_grad_(False)
        self.power, self.max_decay = power, max_decay

    def decay(self, step):
        """EMA decay after `step` updates (see `EMA_POWER`)."""
        return min(self.max_decay, 1 - (1 + step) ** -self.power)

    @torch.no_grad()
    def update(self, module, step):
        """Move the averaged parameters towards `module`'s; buffers are copied as they are."""
        decay = self.decay(step)
        for target, value in zip(self.shadow.parameters(), module.parameters(), strict=True):
            target.lerp_(value.detach(), 1 - decay)
        for target, value in zip(self.shadow.buffers(), module.buffers(), strict=True):
            target.copy_(value)


def device_batch(batch, device):
    """Move a tensor, or a nested dict of tensors, to `device`."""
    if isinstance(batch, dict):
        return {k: device_batch(v, device) for k, v in batch.items()}
    return batch.to(device, non_blocking=True)


def action_elements(batch):
    """Default loss denominator: the batch's valid action elements (the mask's sum, else all elements)."""
    return batch["action_mask"].sum() if "action_mask" in batch else batch["action"].numel()


def loss_scales(model, batches, device, world):
    """Return one loss scale per micro-batch that turns DDP's mean over ranks into a weighted mean.

    Weights come from the model's `loss_denominator(batch)`, or `action_elements`. Returns None
    when the whole global batch has zero weight, in which case the update is skipped.
    """
    denominator = getattr(model, "loss_denominator", action_elements)
    weights = [float(denominator(batch)) for batch in batches]
    total = torch.tensor(sum(weights), device=device, dtype=torch.float64)
    if world > 1:
        dist.all_reduce(total)
    global_weight = total.item()
    if global_weight == 0:
        return None
    return [ddp_loss_scale(weight, global_weight, world) for weight in weights]


def check_complete_chunks(policy, episodes):
    """Require at least one episode of `policy.horizon` frames for π0, π0.5 and SmolVLA."""
    horizon = policy["horizon"]
    if (policy["name"] in {"pi0", "pi05", "smolvla"}
            and not any(row["num_frames"] >= horizon for row in episodes)):
        raise ValueError(f"{policy['name']} needs a complete action chunk. Prepare data with at least one "
                         f"episode of {horizon} frames (policy.horizon).")


def learning_rate_factor(train, step):
    """Return the multiplier of `train.learning_rate` for update `step` (zero-based).

    cosine (default): linear warm-up over `warmup_steps`, then cosine decay to `cosine_min_ratio`
    (default 0.1). multistep: multiply by `decay_gamma` (default 0.1) at every step in
    `decay_milestones`; no warm-up.
    """
    if train.get("scheduler") == "multistep":
        return train.get("decay_gamma", .1) ** sum(step >= milestone for milestone in train["decay_milestones"])
    warmup_steps = train["warmup_steps"]
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    floor = train.get("cosine_min_ratio", .1)
    last = train["max_steps"] - 1
    if step >= last:
        return floor
    cosine = .5 * (1 + math.cos(math.pi * (step - warmup_steps) / (last - warmup_steps)))
    return floor + (1 - floor) * cosine


def checkpoint(model, optimizer, ema, output, step, cfg, manifest, normalize, rank, world):
    """Save `step_<N>/` atomically on rank 0 and point latest.json at it; every rank must call it.

    Each rank contributes its RNG states. Rank 0 writes into `.step_<N>.partial/` (moving aside a
    partial directory left by an interrupted save), marks it completed and renames it.
    """
    rng = dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), random=random.getstate(),
               numpy=np.random.get_state())
    states = [None] * world
    if world > 1:
        dist.all_gather_object(states, rng)
    else:
        states = [rng]
    if rank == 0:
        target = output / f"step_{step:06d}"
        partial_dir = output / f".step_{step:06d}.partial"
        if partial_dir.exists():
            partial_dir.rename(output / f".incomplete_{step:06d}_{time.time_ns()}")
        partial_dir.mkdir()
        model.save_modules(partial_dir)
        if ema:
            torch.save(ema.shadow.state_dict(), partial_dir / EMA_WEIGHTS)
        torch.save(dict(optimizer=optimizer.state_dict(), step=step, rng=states, world=world),
                   partial_dir / "training.pt")
        write_json(partial_dir / "experiment.json", cfg)
        shutil.copy2(manifest, partial_dir / "manifest.json")
        shutil.copy2(normalize, partial_dir / "normalize.json")
        mark_completed(partial_dir, step)
        partial_dir.rename(target)
        pointer = output / f".{LATEST}.partial"
        write_json(pointer, dict(checkpoint=str(target), step=step))
        pointer.replace(output / LATEST)
    if world > 1:
        dist.barrier()


def train(cfg, manifest, normalize, output, resume=None):
    """Train the experiment's method with the RPS training loop as one rank.

    torchrun sets RANK, WORLD_SIZE and LOCAL_RANK; without them this is a single-GPU run.

    Args:
        cfg: Merged experiment configuration.
        manifest: Prepared manifest.json.
        normalize: Prepared normalize.json.
        output: Run directory for checkpoints and progress files.
        resume: A completed `step_*` checkpoint to continue from, or None for a fresh run.

    Raises:
        FileExistsError: If `resume` is None and `output` already holds a completed checkpoint.
    """
    output = Path(output).resolve()
    existing = None if resume else latest_checkpoint(output, explicit_resume=True)
    if existing:
        raise FileExistsError(f"{output} already holds {existing}; add --resume-latest to continue, or use a new output")
    use_cache_env(output)
    rank, world, local = int(os.getenv("RANK", 0)), int(os.getenv("WORLD_SIZE", 1)), int(os.getenv("LOCAL_RANK", 0))
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA; on a machine without a GPU, `rps validate` checks the prepared data")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl")
    if "allow_tf32" in cfg["train"]:
        torch.backends.cuda.matmul.allow_tf32 = bool(cfg["train"]["allow_tf32"])
        torch.backends.cudnn.allow_tf32 = bool(cfg["train"]["allow_tf32"])
    seed = int(cfg["train"]["seed"])
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)
    p, t = cfg["policy"], cfg["train"]
    sizes = rank_batches(t, world)
    gbs = t["global_batch_size"]
    n = Normalizer(normalize)
    if cfg["data"].get("rectify", False):
        raise ValueError("The RPS training loop reads rectified (pinhole) videos; prepare them rectified and set "
                         "data.rectify: false")
    check_complete_chunks(p, json.loads(Path(manifest).read_text())["episodes"])
    ds = RobotDataset(manifest, p["horizon"], cfg["data"]["image_size"], p["n_obs_steps"])
    from robot_policy_suite.backends import get, resolve
    backend = get(p["name"])
    if backend.build_training is None:
        raise ValueError(f"{p['name']} has no trainer; it is served only")
    model, collator = resolve(backend.build_training)(cfg, n)
    model.to(device)
    ema = EMA(model, t.get("ema_power", EMA_POWER), t.get("ema_max_decay", EMA_MAX_DECAY)) if backend.use_ema else None
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=t["learning_rate"], weight_decay=t["weight_decay"])
    start = 0
    if resume:
        resume = Path(resume).resolve()
        if not (resume / COMPLETED).is_file():
            raise ValueError(f"{resume} is not a completed checkpoint of the RPS training loop")
        state = torch.load(resume / "training.pt", map_location="cpu", weights_only=False)
        model.load_modules(resume)
        optimizer.load_state_dict(state["optimizer"])
        if ema:
            ema.shadow.load_state_dict(torch.load(resume / EMA_WEIGHTS, map_location="cpu", weights_only=True))
        start = state["step"]
        if rank < state["world"]:
            rng = state["rng"][rank]
            torch.set_rng_state(rng["torch"])
            torch.cuda.set_rng_state(rng["cuda"], device)
            random.setstate(rng["random"])
            np.random.set_state(rng["numpy"])
        else:
            # Ranks beyond the checkpoint's world size have no saved RNG state; derive independent,
            # deterministic streams for them.
            rank_seed = int(np.random.SeedSequence([seed, start, rank]).generate_state(1)[0])
            torch.manual_seed(rank_seed)
            torch.cuda.manual_seed(rank_seed)
            random.seed(rank_seed)
            np.random.seed(rank_seed)
    schedule = SCHEDULES[t.get("sampling") or "uniform"](len(ds), t["batch_size"], world, rank, t["gradient_accumulation"],
                                                        t["max_steps"], start, seed, rank_batch_sizes=sizes)
    loader = iter(DataLoader(ds, batch_sampler=schedule, collate_fn=collator, num_workers=t["workers"], pin_memory=True,
                                 generator=torch.Generator().manual_seed(seed + rank)))
    ddp = DistributedDataParallel(model, device_ids=[local], find_unused_parameters=backend.find_unused_parameters) if world > 1 else model
    ddp.train()
    output.mkdir(parents=True, exist_ok=True)
    progress = ProgressWriter(output, gbs) if rank == 0 else None
    if progress:
        progress.begin(start)
    for step in range(start, t["max_steps"]):
        total_loss = 0.0
        batches = [next(loader) for _ in range(t["gradient_accumulation"])]
        scales = loss_scales(model, batches, device, world)
        if scales is not None:  # None: no valid action in the global batch, so skip the update.
            for group in optimizer.param_groups:
                group["lr"] = t["learning_rate"] * learning_rate_factor(t, step)
            optimizer.zero_grad(set_to_none=True)
            for micro, cpu_batch in enumerate(batches):
                batch = device_batch(cpu_batch, device)
                sync = ddp.no_sync() if world > 1 and micro < t["gradient_accumulation"] - 1 else nullcontext()
                with sync, torch.autocast("cuda", dtype=torch.bfloat16, enabled=backend.autocast_bf16):
                    loss = ddp(batch) * scales[micro]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at step {step}")
                    loss.backward()
                total_loss += loss.detach().float().item()
            if t.get("max_grad_norm") is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["max_grad_norm"])
            optimizer.step()
            if ema:
                ema.update(model, step + 1)
        if (step + 1) % t["log_interval"] == 0 or step + 1 == t["max_steps"]:
            mean_loss = None
            if scales is not None:
                reduced = torch.tensor(total_loss, device=device)
                if world > 1:
                    dist.all_reduce(reduced)
                mean_loss = reduced.item() / world
            row = progress.log(step + 1, dict(loss=mean_loss)) if progress else None
            if row:
                print(json.dumps(row), flush=True)
        if (step + 1) % t["save_interval"] == 0 or step + 1 == t["max_steps"]:
            checkpoint(model, optimizer, ema, output, step + 1, cfg, manifest, normalize, rank, world)
    if world > 1:
        dist.destroy_process_group()
