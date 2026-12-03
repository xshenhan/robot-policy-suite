"""Deterministic, resumable batch order for the pinned OpenPI trainers."""
from itertools import islice


def iter_epochs(loader, original_iter, completed_steps, seed):
    """Iterate over OpenPI batches indefinitely, resuming at the batch after `completed_steps`.

    Positions are counted in the rank-local number of full batches per epoch, and each epoch reseeds the
    sampler so that a resumed run sees the same order as an uninterrupted one.

    Args:
        loader: OpenPI's data loader; its `torch_loader` is the underlying PyTorch DataLoader.
        original_iter: The loader's unpatched `__iter__`.
        completed_steps: Optimizer steps already taken (one batch each).
        seed: Base seed; epoch `e` uses `seed + e` when the sampler has no `set_epoch`.

    Yields:
        Batches from `original_iter`, epoch after epoch.

    Raises:
        ValueError: If an epoch holds no full batch.
    """
    batches = len(loader.torch_loader)
    if not batches:
        raise ValueError("OpenPI has no full batches. Reduce train.global_batch_size or use more training data.")
    epoch, offset = divmod(completed_steps, batches)
    sampler = loader.torch_loader.sampler
    if not hasattr(sampler, "set_epoch"):
        import torch

        # Keep the permutation independent of the generator used to start DataLoader workers.
        sampler.generator = torch.Generator()
    while True:
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        else:
            sampler.generator.manual_seed(seed + epoch)
        # Bound one pass of the upstream iterator to a single epoch.
        previous = loader._num_batches
        loader._num_batches = batches
        try:
            yield from islice(original_iter(loader), offset, None)
        finally:
            loader._num_batches = previous
        epoch += 1
        offset = 0
