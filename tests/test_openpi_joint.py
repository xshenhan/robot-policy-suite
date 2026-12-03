"""The openpi-compatible joint-space server: MiBot action layout, validation, msgpack and websocket serving."""
import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("msgpack")

from robot_policy_suite.data import spaces  # noqa: E402
from robot_policy_suite.serve.openpi_joint import IMAGE_KEYS, JointPolicy, mibot_joint_actions, packb, unpackb  # noqa: E402

PROMPT = "pick up the object"


def FakeRuntime(schema="joint_rel", actions=None, horizon=4, execute=3):
    """Return a `Runtime` whose model returns fixed `actions` and records the samples it receives."""
    from concurrent.futures import ThreadPoolExecutor

    import torch

    from robot_policy_suite.serve.runtime import Runtime

    class Model:
        def predict_sample(self, sample, prefix=None):
            runtime.samples.append(sample)
            return runtime.actions

    runtime = Runtime.__new__(Runtime)
    runtime.cfg = dict(task="pick_anything", prompt=PROMPT,
                       policy=dict(name="pi05", horizon=horizon, execution_horizon=execute, n_obs_steps=1),
                       data=dict(action_schema=schema, cameras=["ego", "wrist_left", "wrist_right"], image_size=[8, 8]))
    runtime.checkpoint, runtime.actions, runtime.samples = "ckpt", actions, []
    runtime.model, runtime.upstream_runtime = Model(), True  # No prefix_limit: synchronous clients only.
    runtime.device, runtime.worker = torch.device("cpu"), ThreadPoolExecutor(max_workers=1)
    return runtime


def observation(state, size=8, **extra):
    """Build an openpi client observation with square images of `size`; `extra` adds or overrides keys."""
    obs = {"observation/state": np.asarray(state, np.float32), "prompt": PROMPT, "step": 0}
    for key in IMAGE_KEYS.values():
        obs[key] = np.full((size, size, 3), 7, np.uint8)
    return {**obs, **extra}


def test_mibot_layout_puts_joints_and_grippers_in_the_executed_columns():
    # Columns 12 and 13 hold the grippers, 14:20 the left arm and 20:26 the right arm.
    targets = np.arange(28, dtype=np.float32).reshape(2, 14)
    out = mibot_joint_actions(targets)
    assert out.shape == (2, 26)
    np.testing.assert_array_equal(out[:, 0:12], 0)  # End-effector columns are not executed in joint mode.
    np.testing.assert_array_equal(out[:, 14:20], targets[:, 0:6])
    np.testing.assert_array_equal(out[:, 12], targets[:, 6])
    np.testing.assert_array_equal(out[:, 20:26], targets[:, 7:13])
    np.testing.assert_array_equal(out[:, 13], targets[:, 13])


@pytest.mark.parametrize("schema", ["joint_rel", "joint_delta", "joint_abs"])
def test_plans_are_absolute_joint_targets(schema):
    """Every joint space is decoded into absolute targets in the MiBot layout, cut to the execution horizon."""
    rng = np.random.default_rng(0)
    state = rng.normal(0, .5, 14).astype(np.float32)
    targets = state + rng.normal(0, .02, (4, 14)).astype(np.float32)
    targets[:, [6, 13]] = rng.uniform(-1, 0, (4, 2))
    runtime = FakeRuntime(schema, spaces.encode(schema, state, targets))
    reply = JointPolicy(runtime).infer(observation(state))
    expected = mibot_joint_actions(targets[:3])
    np.testing.assert_allclose(reply["actions"], expected, atol=1e-5)
    sample = runtime.samples[0]
    assert sample["images"]["ego"].shape == (1, 8, 8, 3) and sample["states"].shape == (1, 14)
    assert sample["prompt"] == PROMPT and sample["action"].shape == (4, 14)


def test_images_are_resized_to_the_training_size():
    runtime = FakeRuntime(actions=np.zeros((4, 14), np.float32))
    JointPolicy(runtime).infer(observation(np.zeros(14), size=16))
    assert runtime.samples[0]["images"]["wrist_right"].shape == (1, 8, 8, 3)


def test_end_effector_client_state_is_rejected():
    runtime = FakeRuntime(actions=np.zeros((4, 14), np.float32))
    with pytest.raises(ValueError, match="14D joint state"):
        JointPolicy(runtime).infer(observation(np.zeros(26)))
    assert not runtime.samples


def test_unsupported_rtc_and_large_joint_steps_are_rejected():
    runtime = FakeRuntime(actions=np.zeros((4, 14), np.float32))
    with pytest.raises(ValueError, match="without rtc_enabled"):
        JointPolicy(runtime).infer(observation(np.zeros(14), rtc_enabled=True))
    jump = np.zeros((4, 14), np.float32)
    jump[0, 3] = 0.8  # An arm joint moving 0.8 rad in one step exceeds the limit.
    with pytest.raises(ValueError, match="max-joint-step"):
        JointPolicy(FakeRuntime(actions=jump)).infer(observation(np.zeros(14)))
    gripper = np.zeros((4, 14), np.float32)
    gripper[0, 6] = -0.9  # Grippers are absolute and may open in one step.
    JointPolicy(FakeRuntime(actions=gripper)).infer(observation(np.zeros(14)))


def test_end_effector_checkpoints_are_refused():
    with pytest.raises(ValueError, match="joint-space"):
        JointPolicy(FakeRuntime("ee_rel"))


def test_msgpack_matches_openpi_client_encoding():
    actions = np.arange(52, dtype=np.float32).reshape(2, 26)
    raw = packb({"actions": actions})
    import msgpack
    plain = msgpack.unpackb(raw)
    assert plain["actions"][b"__ndarray__"] and plain["actions"][b"dtype"] == "<f4"
    np.testing.assert_array_equal(unpackb(raw)["actions"], actions)


def test_websocket_round_trip_and_health():
    """The server answers health checks, sends its metadata first, reports bad requests and serves actions."""
    pytest.importorskip("websockets", minversion="13")
    import threading
    import urllib.request

    from websockets.sync.client import connect

    from robot_policy_suite.serve.openpi_joint import serve_openpi

    state = np.full(14, .1, np.float32)
    runtime = FakeRuntime(actions=np.full((4, 14), .01, np.float32))
    servers = []
    ready = threading.Event()
    thread = threading.Thread(target=serve_openpi, args=(runtime, "127.0.0.1", 0),
                              kwargs=dict(ready=lambda server: (servers.append(server), ready.set())), daemon=True)
    thread.start()
    assert ready.wait(10)
    port = servers[0].socket.getsockname()[1]  # Port 0 lets the OS pick a free port.
    try:
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).status == 200
        with connect(f"ws://127.0.0.1:{port}/client", compression=None, max_size=None) as ws:
            assert unpackb(ws.recv())["action_schema"] == "joint_rel"
            ws.send(packb(observation(np.zeros(26))))
            assert isinstance(ws.recv(), str)  # Errors come back as text and keep the connection open.
            ws.send(packb(observation(state)))
            actions = unpackb(ws.recv())["actions"]
        # joint_rel actions of 0.01 move each left-arm joint 0.01 from the state, over 3 executed steps.
        np.testing.assert_allclose(actions[:, 14:20], np.broadcast_to(state[0:6] + .01, (3, 6)), atol=1e-6)
    finally:
        servers[0].shutdown()
        thread.join(5)
