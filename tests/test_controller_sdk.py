"""The controller SDK over the real ZeroMQ transport, without models, cameras or robot commands."""
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robot_policy_suite.client import RemotePolicy
from robot_policy_suite.client.adapters.mibot import MibotPolicy, build_observation
from robot_policy_suite.client.wire import pack, unpack
from robot_policy_suite.serve.zmq_server import ZmqPolicyServer


class HoldPolicy:
    """Server policy that holds the current pose; `predict` blocks while `release` is cleared."""

    def __init__(self):
        self.resets = []
        self.observations = []
        self.entered, self.release = threading.Event(), threading.Event()
        self.release.set()

    def describe(self):
        from robot_policy_suite.client.conventions import EEF, EEF_COMPONENTS, UNITS
        return dict(observation=dict(cameras=["ego", "wrist_left", "wrist_right"], color="RGB",
                                     state={k: [w] for k, w in EEF_COMPONENTS.items()},
                                     distortion_mode="calibrated_fisheye"),
                    action=dict(schema="ee_rel", convention=EEF, **UNITS[EEF], components={k: [w] for k, w in EEF_COMPONENTS.items()},
                                active_parts=["left_arm", "right_arm"], horizon=40, execution_horizon=40,
                                dt=1 / 30, committed_prefix_limit=0),
                    task="test", prompt="pick banana banana", fixed_prompt=True)

    def reset(self, session):
        self.resets.append(session)

    def predict(self, observation, session):
        self.observations.append(observation)
        self.entered.set()
        assert self.release.wait(3)
        return dict(sequence=observation["sequence"], dt=1 / 30,
                    actions={name: np.repeat(observation["state"][name][None], 40, axis=0)
                             for name in self.describe()["action"]["components"]})


@contextmanager
def serve(policy):
    """Serve `policy` on a free local port in a background thread and yield its endpoint."""
    stop, ready = threading.Event(), threading.Event()
    server = ZmqPolicyServer(policy, "tcp://127.0.0.1:*")
    thread = threading.Thread(target=server.serve, args=(stop, lambda _: ready.set()), daemon=True)
    thread.start()
    assert ready.wait(3)
    try:
        yield server.endpoint
    finally:
        if hasattr(policy, "release"):
            policy.release.set()
        stop.set()
        thread.join(3)
        assert not thread.is_alive()


def observation(sequence=1):
    """Build a MiBot observation with constant arm states (left 0.2, right 0.6) and three camera frames."""
    status = {f"{side}_{part}": np.full(width, .2 if side == "left" else .6, np.float32)
              for side in ("left", "right") for part, width in
              (("arm_joint", 6), ("ee_pos", 3), ("ee_aa", 3), ("gripper_pos", 1))}
    status.update(mux="src_teleop", waist_pos=None)
    frames = {name: np.full((12, 16, 3), index * 40, np.uint8)
              for index, name in enumerate(("head", "left", "right"))}
    return build_observation(sequence, frames, status, "pick banana banana", "test",
                             ("head", "left", "right"), (None,) * 3, distortion_mode=2)


def test_sdk_import_has_no_model_controller_or_image_dependencies():
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    subprocess.run([sys.executable, "-c", "from robot_policy_suite.client import RemotePolicy; "
                    "import sys; assert not any(x in sys.modules for x in "
                    "['torch', 'cv2', 'vla', 'common', 'scipy'])"], env=env, check=True)


def test_wire_preserves_arrays_and_rejects_objects():
    value = np.arange(24, dtype=np.float32).reshape(4, 6)[:, ::2]
    np.testing.assert_array_equal(unpack(pack(dict(array=value)))["array"], value)
    with pytest.raises(ValueError, match="numeric"):
        pack(dict(array=np.array([object()], object)))


def test_predict_and_step_have_explicit_scheduler_ownership():
    """`predict` hands a chunk to the caller, while `step` keeps its own queue and serves two ticks from
    one chunk; each reset starts a new server session."""
    policy = HoldPolicy()
    with serve(policy) as endpoint:
        client = RemotePolicy(endpoint, execution_horizon=2)
        chunk = client.predict(observation())
        assert chunk.horizon == 40 and chunk.dt == pytest.approx(1 / 30)
        np.testing.assert_allclose(chunk.actions["left_ee_pos"][0], .2)
        client.step(observation(2))
        client.step(observation(3))
        assert len(policy.observations) == 2  # One chunk for both controller ticks.
        client.reset()
        client.step(observation(1))
        assert len(policy.resets) == 2 and policy.resets[0] != policy.resets[1]
        client.close()


def test_reset_discards_inflight_reply_and_clears_queue():
    policy = HoldPolicy()
    policy.release.clear()
    with serve(policy) as endpoint, ThreadPoolExecutor(1) as worker:
        client = RemotePolicy(endpoint, timeout_s=2)
        future = worker.submit(client.step, observation())
        assert policy.entered.wait(2)
        client.reset()
        with pytest.raises(ConnectionAbortedError):
            future.result(timeout=1)
        policy.release.set()
        target = client.step(observation(1))
        np.testing.assert_allclose(target["right_ee_pos"], .6)
        assert len(policy.resets) == 2
        client.close()


def test_mibot_preserves_original_pixels_prompt_arm_order_and_optional_lift():
    policy = HoldPolicy()
    with serve(policy) as endpoint:
        host, port = endpoint.removeprefix("tcp://").split(":")
        client = MibotPolicy(host, int(port), execution_horizon=30)
        obs = observation()
        plan = client(obs)
        assert len(plan["left_ee_pos"]) == 30
        assert "waist_pos" not in plan and np.all(plan["base_vel"] == 0)
        assert "mux" not in obs["state"] and obs["images"]["ego"].shape == (12, 16, 3)
        assert policy.observations[0]["prompt"] == "pick banana banana"
        np.testing.assert_allclose(plan["left_ee_pos"], .2)
        np.testing.assert_allclose(plan["right_ee_pos"], .6)
        obs = observation(2)
        obs["state"]["waist_pos"] = np.array([.35], np.float32)
        np.testing.assert_allclose(client(obs)["waist_pos"], .35)
        client.reset()
        client.close()


def test_cartesian_nonidentity_frame_and_gripper_mapping_roundtrip():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/controllers/cartesian"))
    from rps_policy import CartesianPolicy
    world, tool = np.eye(4), np.eye(4)
    world[:3, :3] = Rotation.from_euler("z", .5).as_matrix()
    world[:3, 3], tool[:3, 3] = [.1, -.2, .3], [0, 0, .1]
    calibration = {side: dict(world_to_arm_base=world, policy_tool_to_controller_tool=tool,
                             gripper_scale=2, gripper_offset=-1) for side in ("left", "right")}
    obs = dict(base_image=np.zeros((12, 16, 3), np.uint8))
    for side in ("left", "right"):
        obs.update({f"{side}_arm_pos": np.array([.4, .2, .5]),
                    f"{side}_arm_quat": Rotation.from_euler("x", .3).as_quat(),
                    f"{side}_gripper_pos": .7,
                    f"{side}_image": np.zeros((12, 16, 3), np.uint8)})
    with serve(HoldPolicy()) as endpoint:
        client = CartesianPolicy(endpoint, "test", "pick banana banana", calibration,
                           dict(ego="base_image", wrist_left="left_image", wrist_right="right_image"),
                           distortion=2)
        result = client.step(obs)
        for side in ("left", "right"):
            np.testing.assert_allclose(result[f"{side}_arm"]["arm_pos"], obs[f"{side}_arm_pos"], atol=1e-6)
            np.testing.assert_allclose(result[f"{side}_arm"]["arm_quat"], obs[f"{side}_arm_quat"], atol=1e-6)
            assert result[f"{side}_arm"]["gripper_pos"] == pytest.approx(.7)
        client.close()


def test_timeout_does_not_replay_old_observation_or_poison_next_request():
    policy = HoldPolicy()
    policy.release.clear()
    with serve(policy) as endpoint:
        client = RemotePolicy(endpoint, timeout_s=.2)
        with pytest.raises(TimeoutError):
            client.predict(observation(1))
        policy.release.set()
        assert client.predict(observation(2)).sequence == 2
        assert [obs["sequence"] for obs in policy.observations] == [1, 2]
        client.close()


def test_mibot_sends_zero_lift_only_to_checkpoints_that_require_it(monkeypatch, caplog):
    """When a checkpoint expects waist_pos and the robot reports none, the client sends zero (logged once
    per session) and returns no waist command."""
    from types import SimpleNamespace

    class Remote:
        calls = []

        def describe(self):
            spec = HoldPolicy().describe()
            spec["observation"]["state"]["waist_pos"] = [1]
            return spec

        def predict(self, obs):
            self.calls.append(obs["state"]["waist_pos"].copy())
            return SimpleNamespace(horizon=1, actions={})

        def reset(self):
            pass

    monkeypatch.setattr("robot_policy_suite.client.adapters.mibot.RemotePolicy", lambda *args, **kwargs: Remote())
    client = MibotPolicy("unused", 1)
    with caplog.at_level("INFO"):
        obs = observation()
        assert "waist_pos" not in client(obs)
        assert "waist_pos" not in client(observation(2))
        assert "waist_pos" not in obs["state"]
        assert caplog.text.count("Sending zero waist_pos") == 1
        client.reset()
        assert "waist_pos" not in client(observation())
        assert caplog.text.count("Sending zero waist_pos") == 2
    obs["state"]["waist_pos"] = np.array([0.35], np.float32)
    np.testing.assert_array_equal(client(obs)["waist_pos"], [[np.float32(0.35)]])
    np.testing.assert_array_equal(client.remote.calls, [[0], [0], [0], [np.float32(0.35)]])
