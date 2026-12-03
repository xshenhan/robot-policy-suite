"""Float32 integration of GR00T action chunks while the action networks stay in bfloat16."""

import pytest

torch = pytest.importorskip("torch")

from robot_policy_suite.methods.groot.runtime import keep_float32_actions


class TinyActionHead(torch.nn.Module):
    """GR00T N1.7's sampling loop in miniature: bfloat16 networks, chunk started in the backbone dtype."""

    def __init__(self, dim=3, horizon=8, steps=4):
        super().__init__()
        torch.manual_seed(0)
        self.action_encoder = torch.nn.Linear(dim, 16)
        self.action_decoder = torch.nn.Linear(16, dim)
        self.steps, self.shape = steps, (1, horizon, dim)
        self.to(torch.bfloat16)

    def get_action(self):
        actions = torch.randn(self.shape, dtype=torch.bfloat16)
        dt = 1.0 / self.steps
        vel_strength = torch.ones_like(actions)
        for _ in range(self.steps):
            velocity = self.action_decoder(torch.tanh(self.action_encoder(actions))) + 0.37
            actions = actions + dt * velocity * vel_strength
        return actions


def on_bfloat16_grid(values):
    """Return True when every value is exactly representable in bfloat16."""
    return torch.equal(values.float(), values.to(torch.bfloat16).float())


def test_actions_integrate_in_float32_while_networks_stay_bfloat16():
    head = TinyActionHead()
    torch.manual_seed(1)
    before = head.get_action()
    assert before.dtype == torch.bfloat16
    handles = keep_float32_actions(head)
    torch.manual_seed(1)
    after = head.get_action()
    assert after.dtype == torch.float32
    assert not on_bfloat16_grid(after)  # Finer than bfloat16's spacing of 2^-8 just below magnitude 1.
    assert head.action_encoder.weight.dtype == torch.bfloat16
    assert torch.allclose(after, before.float(), atol=0.05)  # Same trajectory, only more precise.
    # Removing the hooks restores the original bfloat16 result exactly.
    for handle in handles:
        handle.remove()
    torch.manual_seed(1)
    assert torch.equal(head.get_action(), before)
