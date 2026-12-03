"""Warmup and cosine decay of the learning-rate multiplier."""

import pytest

from robot_policy_suite.training.loop import learning_rate_factor


@pytest.mark.parametrize("warmup", [0, 2])
def test_cosine_decay_has_inclusive_endpoints(warmup):
    """The first decay step uses the full rate and the last step reaches `cosine_min_ratio` exactly."""
    train = dict(max_steps=warmup + 3, warmup_steps=warmup, cosine_min_ratio=0.2)
    assert learning_rate_factor(train, warmup) == 1.0
    # Midpoint of a cosine from 1.0 to 0.2.
    assert learning_rate_factor(train, warmup + 1) == pytest.approx(0.6)
    assert learning_rate_factor(train, warmup + 2) == 0.2


@pytest.mark.parametrize("warmup", [0, 2])
def test_cosine_one_update_decay_uses_floor(warmup):
    """A decay phase of a single update runs at the floor rather than the full rate."""
    train = dict(max_steps=warmup + 1, warmup_steps=warmup, cosine_min_ratio=0.2)
    assert learning_rate_factor(train, warmup) == 0.2
