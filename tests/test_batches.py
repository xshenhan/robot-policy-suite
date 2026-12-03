"""Uneven per-rank batch sizes preserve the sampled indices and the global supervised gradient."""
import pytest
import torch

from robot_policy_suite.training.batches import UniformSchedule, ddp_loss_scale, rank_batches


def test_24_rank_exact_gbs_and_resume():
    """Uneven batches on 24 ranks fill the global batch size exactly, draw the same samples as 32 even
    ranks, and resume mid-schedule."""
    # 16 ranks of 3 and 8 ranks of 2 give 64 samples per micro-step, 128 per update with 2 accumulation steps.
    sizes = [3] * 16 + [2] * 8
    train = dict(batch_size=3, rank_batch_sizes=sizes, gradient_accumulation=2, global_batch_size=128)
    assert sum(rank_batches(train, 24)) * 2 == 128

    def batches(sizes, accumulation, start=0):
        ranks = [iter(UniformSchedule(10000, max(sizes), len(sizes), r, accumulation, 4, start, 42,
                                    rank_batch_sizes=sizes)) for r in range(len(sizes))]
        return [[i for _ in range(accumulation) for rank in ranks for i in next(rank)]
                for _ in range(start, 4)]

    assert batches(sizes, 2) == batches([4] * 32, 1)
    assert batches(sizes, 2, start=2) == batches(sizes, 2)[2:]
    with pytest.raises(ValueError, match="GBS"):
        rank_batches(dict(train, global_batch_size=129), 24)
    with pytest.raises(ValueError, match="one positive"):
        rank_batches(train, 23)


def test_uneven_masked_ddp_gradient_equals_full_global_batch():
    """Scaling each rank's masked mean loss makes the averaged DDP gradient equal the full-batch one."""
    sizes = [3] * 16 + [2] * 8
    x = torch.arange(128 * 7, dtype=torch.float64).reshape(128, 7) / 100
    mask = (torch.arange(128 * 7).reshape(128, 7) % 5 != 0).double()
    reference = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    ((reference * x).square() * mask).sum().div(mask.sum()).backward()
    gradients = []
    for rank, size in enumerate(sizes):
        weight = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
        for micro in range(2):
            offset = micro * sum(sizes) + sum(sizes[:rank])
            part, m = x[offset:offset + size], mask[offset:offset + size]
            local_mean = ((weight * part).square() * m).sum() / m.sum()
            (local_mean * ddp_loss_scale(m.sum(), mask.sum(), len(sizes))).backward()
        gradients.append(weight.grad)
    # DDP sums gradients across ranks and divides by world size.
    torch.testing.assert_close(torch.stack(gradients).mean(), reference.grad)
    assert ddp_loss_scale(4, 128, 32) == 1
