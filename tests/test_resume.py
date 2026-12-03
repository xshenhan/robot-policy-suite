"""Resuming on a different number of ranks preserves future global batches and optimizer updates."""
from copy import deepcopy

import torch

from robot_policy_suite.training.batches import UniformSchedule


def test_24_to_48_preserves_next_batches_and_adam_update():
    """24 ranks with 2 accumulation steps and 48 ranks with 1 draw the same batches and reach the same
    AdamW state."""
    def batches(world, accumulation):
        ranks = [iter(UniformSchedule(10000, 3, world, r, accumulation, 10003, 10000, 42))
                 for r in range(world)]
        return [[next(rank) for _ in range(accumulation) for rank in ranks] for _ in range(3)]

    old, new = batches(24, 2), batches(48, 1)
    assert old == new
    # Resumed from the same unsharded optimizer state, both rank layouts must apply identical updates.
    initial = torch.nn.Parameter(torch.tensor([0.7], dtype=torch.float64))
    optimizer = torch.optim.AdamW([initial], lr=0.0005)
    initial.square().backward()
    optimizer.step()
    saved = deepcopy(optimizer.state_dict())
    results = []
    for world, accumulation, updates in [(24, 2, old), (48, 1, new)]:
        value = torch.nn.Parameter(initial.detach().clone())
        opt = torch.optim.AdamW([value], lr=0.0005)
        opt.load_state_dict(deepcopy(saved))
        for parts in updates:
            opt.zero_grad()
            grads = []
            for indices in parts:
                probe = value.detach().clone().requires_grad_()
                x = torch.tensor(indices, dtype=torch.float64) / 10000
                (probe * x - 0.2).square().mean().backward()
                grads.append(probe.grad / accumulation)
            value.grad = torch.stack(grads).sum(0) / world
            opt.step()
        results.append((value.detach(), opt.state[value]["exp_avg"], opt.state[value]["step"]))
    for before, after in zip(*results, strict=True):
        torch.testing.assert_close(before, after)
