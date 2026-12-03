"""Caching of the server description in `RemotePolicy`."""

import numpy as np
from test_serving_transports import joint_observation, runtime

from robot_policy_suite.client.remote import RemotePolicy
from robot_policy_suite.serve.zmq_server import RuntimePolicy


def test_reset_refreshes_the_cached_description(monkeypatch):
    """After `reset`, the client describes the server again and picks up a changed execution horizon."""
    client = RemotePolicy("tcp://unused:1")
    rt = runtime("joint_abs", np.zeros((4, 14), np.float32))
    policy = RuntimePolicy(rt)
    operations = []

    # Route RPCs straight to an in-process server policy and record their order.
    def rpc(operation, session, **payload):
        operations.append(operation)
        if operation == "describe":
            return policy.describe()
        if operation == "reset":
            return policy.reset(session)
        return policy.predict(payload["observation"], session)

    monkeypatch.setattr(client, "_rpc", rpc)
    observation = joint_observation(np.zeros(14, np.float32))
    assert client.predict(observation).horizon == 4
    client.reset()
    # Shorten the server's horizon behind the client's back.
    rt.cfg["policy"]["execution_horizon"] = 2
    rt.actions = rt.actions[:2]
    assert client.predict(observation).horizon == 2
    assert operations == ["describe", "reset", "predict"] * 2
