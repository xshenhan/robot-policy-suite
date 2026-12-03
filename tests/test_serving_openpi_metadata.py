"""Step numbers and RTC prefixes recorded by the openpi joint-space transport."""

from unittest.mock import Mock

import numpy as np
from test_openpi_joint import FakeRuntime, observation

from robot_policy_suite.serve.openpi_joint import JointPolicy


def test_openpi_counts_missing_synchronous_steps_per_connection():
    """Requests without a `step` field are numbered from 0 on each connection, without starting an episode."""
    runtime = FakeRuntime(actions=np.zeros((4, 14), np.float32))
    recorder = Mock()
    policy = JointPolicy(runtime, recorder)
    obs = observation(np.zeros(14))
    del obs["step"]
    for _ in range(2):
        assert set(policy.infer(obs)) == {"actions", "server_timing"}
    # A new JointPolicy stands for a new client connection.
    JointPolicy(runtime, recorder).infer(obs)

    assert [call.kwargs["step"] for call in recorder.write.call_args_list] == [0, 1, 0]
    recorder.new_episode.assert_not_called()


def test_openpi_async_omits_exhausted_prefix_and_caps_partial_prefix():
    runtime = FakeRuntime(actions=np.zeros((4, 14), np.float32))
    runtime.model.prefix_limit = 3
    recorder = Mock()
    policy = JointPolicy(runtime, recorder)
    state = np.zeros(14)
    policy.infer(observation(state, step=1))
    policy.infer(observation(state, step=2, rtc_enabled=True, executed_steps=2, inference_delay=3))
    assert len(recorder.write.call_args.kwargs["prefix"]) == 1
    policy.infer(observation(state, step=3, rtc_enabled=True, executed_steps=3, inference_delay=3))
    assert recorder.write.call_args.kwargs["prefix"] is None
