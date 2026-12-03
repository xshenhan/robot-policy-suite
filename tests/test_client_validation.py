"""Timing reported by the MiBot client adapter."""

from types import SimpleNamespace

import numpy as np

from robot_policy_suite.client.adapters import mibot


def test_mibot_reports_elapsed_client_call_time(monkeypatch):
    policy = mibot.MibotPolicy("unused", 1)
    # Two clock reads 0.125 s apart; the adapter reports the gap in whole milliseconds.
    clock = iter([1, 1.125])
    monkeypatch.setattr(mibot, "time", SimpleNamespace(monotonic=lambda: next(clock)))

    monkeypatch.setattr(policy.remote, "describe",
                        lambda: {"action": {"execution_horizon": 1}, "observation": {"state": {}}})
    monkeypatch.setattr(policy.remote, "predict", lambda obs: SimpleNamespace(horizon=1, actions={}))
    policy({"state": {f"{side}_arm_joint": np.zeros(6) for side in ("left", "right")}})
    assert policy.last_timing == {"client_call_ms": 125}
