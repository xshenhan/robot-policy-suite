"""Batch order and EMA logging when resuming openpi training."""

import logging
from itertools import islice
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, DistributedSampler

from robot_policy_suite.methods.pi.batches import iter_epochs
from robot_policy_suite.methods.pi.openpi_jax.upstream_entry import install_resume_batches
from robot_policy_suite.methods.pi.openpi_pytorch.upstream_entry import EMALogging


@pytest.mark.parametrize("distributed", [False, True])
@pytest.mark.parametrize("step", [0, 3, 4, 7])
def test_openpi_resume_restores_epoch_and_batch_offset(distributed, step):
    """Resuming at `step` replays the batches the uninterrupted run drew from that step on, across
    epoch boundaries."""
    # 17 samples give 4 full batches per epoch in both setups, so steps 4 and 7 fall in the second epoch.
    def loader():
        dataset = list(range(17))
        sampler = DistributedSampler(dataset, num_replicas=2, rank=1, drop_last=True) if distributed else None
        torch_loader = DataLoader(dataset, batch_size=2 if distributed else 4, shuffle=not distributed,
                                  sampler=sampler, drop_last=True, generator=torch.Generator())
        return SimpleNamespace(torch_loader=torch_loader, _num_batches=None)

    def upstream_iter(wrapper):
        assert wrapper._num_batches == 4
        for batch in wrapper.torch_loader:
            yield batch.tolist()

    full = list(islice(iter_epochs(loader(), upstream_iter, 0, 42), step + 6))
    resumed = list(islice(iter_epochs(loader(), upstream_iter, step, 42), 6))
    assert resumed == full[step:]
    # Each epoch is shuffled differently.
    assert full[:4] != list(islice(iter_epochs(loader(), upstream_iter, 4, 42), 4))


@pytest.mark.parametrize("decay", [None, 0.99])
def test_openpi_ema_log_reports_effective_setting_and_weight_files(decay):
    record = logging.makeLogRecord(dict(msg="EMA is not supported for PyTorch training"))
    assert EMALogging(None if decay is None else SimpleNamespace(decay=decay)).filter(record)
    message = record.getMessage()
    assert "model.safetensors" in message
    if decay is None:
        assert "EMA disabled" in message and "train_model.safetensors" not in message
    else:
        assert "EMA enabled (decay 0.99)" in message and "train_model.safetensors" in message


def test_openpi_jax_positions_first_batch_before_state_restore():
    class Loader:
        def __init__(self):
            self.torch_loader = DataLoader(list(range(16)), batch_size=4, shuffle=True)
            self._num_batches = None

        def __iter__(self):
            yield from self.torch_loader

    stream = list(islice(iter_epochs(Loader(), Loader.__iter__, 0, 42), 10))
    manager = SimpleNamespace(latest_step=lambda: 4)
    checkpoints = SimpleNamespace(initialize_checkpoint_dir=lambda: (manager, True))
    install_resume_batches(checkpoints, Loader, 42)
    # The JAX loop saves step 4 after its fifth update, so the restored run continues with batch 5.
    assert checkpoints.initialize_checkpoint_dir() == (manager, True)
    assert torch.equal(next(iter(Loader())), stream[5])
