"""Batch schedules of the RPS training loop: which samples each rank trains on, for every update.

A sample is one anchor frame of the dataset (its observation and the action chunk that follows). The
global batch of an update is the same for any allocation that keeps `global_batch_size`, and a resumed
run continues the same sequence. `train.sampling` picks how anchors are drawn:

    uniform (default)  every update draws its global batch uniformly WITH replacement from all anchors,
                       independently of other updates: no epochs, an anchor can repeat within a batch
    epochs             shuffled passes over all anchors WITHOUT replacement; only the last batch of an
                       epoch repeats anchors, to fill it

With `train.rank_batch_sizes` ranks take different shares of each global batch; `train.batch_size` is
then the largest share (docs/training.md).
"""
import math

import numpy as np


def rank_batches(train, world):
    """Return per-rank micro-batch sizes: `rank_batch_sizes`, or `batch_size` on every rank.

    Raises:
        ValueError: If the sizes do not match `world`, `batch_size` is not their maximum, or
            sizes x `gradient_accumulation` do not add up to `global_batch_size`.
    """
    sizes = train.get("rank_batch_sizes", [train["batch_size"]] * world)
    if (len(sizes) != world or any(type(size) is not int or size < 1 for size in sizes)
            or max(sizes) != train["batch_size"]):
        raise ValueError("rank_batch_sizes must contain one positive size per rank; batch_size is their maximum")
    if sum(sizes) * train["gradient_accumulation"] != train["global_batch_size"]:
        raise ValueError("Allocation and accumulation do not match explicit GBS")
    return tuple(sizes)


class UniformSchedule:
    """Batch sampler drawing anchors uniformly with replacement, seeded by (seed, update).

    Seeding per update makes a resume exact under any allocation. Yields this rank's list of
    dataset indices for each micro-batch: `accumulation` per update, for updates [start, steps).

    Args:
        length: Number of anchors in the dataset.
        batch: Micro-batch size per rank, unless `rank_batch_sizes` is given.
        world: Number of ranks.
        rank: This rank.
        accumulation: Micro-batches per update (gradient accumulation).
        steps: Total number of updates.
        start: First update to yield (the resumed step).
        seed: Base seed (`train.seed`).
        rank_batch_sizes: Optional micro-batch size of each rank.
    """

    def __init__(self, length, batch, world, rank, accumulation, steps, start, seed, rank_batch_sizes=None):
        self.length, self.rank = length, rank
        self.sizes = tuple(rank_batch_sizes) if rank_batch_sizes is not None else (batch,) * world
        self.batch = self.sizes[rank]
        self.accumulation, self.steps, self.start, self.seed = accumulation, steps, start, seed

    def __iter__(self):
        width = sum(self.sizes)
        for update in range(self.start, self.steps):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, update]))
            all_indices = rng.integers(self.length, size=width * self.accumulation)
            for micro in range(self.accumulation):
                offset = micro * width + sum(self.sizes[:self.rank])
                yield all_indices[offset:offset + self.batch].tolist()

    def __len__(self):
        return (self.steps - self.start) * self.accumulation


class EpochSchedule(UniformSchedule):
    """Batch sampler over shuffled epochs seeded by (seed, epoch); only each epoch's final batch repeats anchors."""

    def __iter__(self):
        step_width = sum(self.sizes)
        width = step_width * self.accumulation
        per_epoch = math.ceil(self.length / width)
        prior_epoch, indices = None, None
        for update in range(self.start, self.steps):
            epoch, batch_index = divmod(update, per_epoch)
            if epoch != prior_epoch:
                indices = np.random.default_rng(np.random.SeedSequence([self.seed, epoch])).permutation(self.length)
                indices = np.resize(indices, per_epoch * width)
                prior_epoch = epoch
            for micro in range(self.accumulation):
                offset = batch_index * width + micro * step_width + sum(self.sizes[:self.rank])
                yield indices[offset:offset + self.batch].tolist()


SCHEDULES = {"uniform": UniformSchedule, "epochs": EpochSchedule}  # train.sampling


def ddp_loss_scale(local_weight, global_weight, world):
    """Scale for a rank's loss so DDP's mean over ranks becomes a weighted mean: world * local / global."""
    return world * local_weight / max(global_weight, 1)
