"""Transport-neutral serving: per-space conventions, committed prefixes, rejected requests, error codes, recorders."""
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("msgpack")
torch = pytest.importorskip("torch")

from robot_policy_suite.client.conventions import EEF, EEF_COMPONENTS, JOINT, JOINT_COMPONENTS  # noqa: E402
from robot_policy_suite.data import spaces  # noqa: E402
from robot_policy_suite.serve.runtime import RequestError, Runtime  # noqa: E402
from robot_policy_suite.serve.zmq_server import RuntimePolicy, ZmqPolicyServer  # noqa: E402

PROMPT = "pick up the object"
CAMERAS = ["ego", "wrist_left", "wrist_right"]


def runtime(schema, actions=None, prefix_limit=0, horizon=4, distortion=None, execution_horizon=None):
    """Return a `Runtime` whose fake model predicts `actions`, overwritten by any committed prefix."""
    class Model:
        def predict_sample(self, sample, prefix=None):
            rt.samples.append((sample, prefix))
            result = np.array(rt.actions, np.float32)
            if prefix is not None:
                result[:len(prefix)] = prefix
            return result
    model = Model()
    if prefix_limit:
        model.prefix_limit = prefix_limit
    rt = Runtime.__new__(Runtime)
    data = dict(action_schema=schema, cameras=CAMERAS, image_size=[8, 8], fps=30)
    if distortion is not None:
        data["client_distortion_mode"] = distortion
    rt.cfg = dict(task="pick", prompt=PROMPT, data=data,
                  policy=dict(name="fake", horizon=horizon, execution_horizon=execution_horizon or horizon, n_obs_steps=1))
    rt.model, rt.upstream_runtime, rt.normalizer = model, True, None
    rt.device, rt.worker = torch.device("cpu"), ThreadPoolExecutor(max_workers=1)
    rt.actions, rt.samples = actions, []
    return rt


def joint_observation(state, sequence=1, **extra):
    """Build a joint-space client observation from a 14-D `state`; `extra` overrides top-level fields."""
    measured = {"left_arm_joint": state[0:6], "left_gripper_pos": state[6:7],
                "right_arm_joint": state[7:13], "right_gripper_pos": state[13:14]}
    return {**dict(sequence=sequence, task="pick", prompt=PROMPT, convention=JOINT, distortion_mode="none",
                   state=measured, images={c: np.full((16, 12, 3), 50, np.uint8) for c in CAMERAS}), **extra}


def test_zmq_serves_joint_space_checkpoints_as_joint_targets():
    rng = np.random.default_rng(0)
    state = rng.normal(0, .5, 14).astype(np.float32)
    targets = state + rng.normal(0, .02, (4, 14)).astype(np.float32)
    policy = RuntimePolicy(runtime("joint_rel", spaces.encode("joint_rel", state, targets[:3]), execution_horizon=3))
    spec = policy.describe()
    assert spec["action"]["convention"] == JOINT
    assert spec["observation"]["state"] == {name: [width] for name, width in JOINT_COMPONENTS.items()}
    assert spec["action"]["components"] == spec["observation"]["state"]
    assert (spec["action"]["horizon"], spec["action"]["execution_horizon"]) == (3, 3)
    assert spec["observation"]["distortion_mode"] == "none" and spec["action"]["committed_prefix_limit"] == 0
    policy.reset("s")
    reply = policy.predict(joint_observation(state), "s")
    np.testing.assert_allclose(reply["actions"]["left_arm_joint"], targets[:3, 0:6], atol=1e-6)
    np.testing.assert_allclose(reply["actions"]["right_gripper_pos"], targets[:3, 13:14], atol=1e-6)
    sample, _ = policy.runtime.samples[0]
    np.testing.assert_array_equal(sample["state"], state)  # The model state is the 14D joint vector.
    assert sample["images"]["ego"].shape == (1, 8, 8, 3)  # Raw frames resized on the server, no JPEG.
    # MiBot sends distortion_mode as an integer.
    assert policy.predict(joint_observation(state, 2, distortion_mode=0), "s")["sequence"] == 2
    with pytest.raises(RequestError, match="committed prefix"):
        policy.predict(joint_observation(state, 3, committed_prefix=dict(offset=1, length=2)), "s")


def test_end_effector_checkpoints_declare_only_what_they_use():
    spec = RuntimePolicy(runtime("ee_rel", distortion=2)).describe()
    assert spec["action"]["schema"] == "ee_rel"
    assert spec["action"]["convention"] == EEF and spec["observation"]["distortion_mode"] == "calibrated_fisheye"
    assert spec["observation"]["state"] == {name: [width] for name, width in EEF_COMPONENTS.items()}
    xr1 = RuntimePolicy(runtime("xr1_arms_delta14")).describe()["observation"]["state"]
    assert {"left_arm_joint", "right_arm_joint", "waist_pos"} <= set(xr1)


def test_joint_plans_that_jump_are_refused_on_every_transport():
    jump = np.zeros((4, 14), np.float32)
    jump[1, 3] = .8
    policy = RuntimePolicy(runtime("joint_rel", jump))
    policy.reset("s")
    with pytest.raises(ValueError, match="max-joint-step"):
        policy.predict(joint_observation(np.zeros(14, np.float32)), "s")


def test_zmq_sessions_take_a_committed_prefix_when_the_model_does():
    """A committed prefix reaches a model that accepts one, capped at the model's limit."""
    state = np.zeros(14, np.float32)
    targets = np.tile(np.eye(14, dtype=np.float32)[3] * .01, (4, 1)).cumsum(0)
    policy = RuntimePolicy(runtime("joint_abs", targets, prefix_limit=2))
    assert policy.describe()["action"]["committed_prefix_limit"] == 2
    policy.reset("s")
    policy.predict(joint_observation(state), "s")
    reply = policy.predict(joint_observation(
        state, 2, committed_prefix=dict(offset=1, length=3)), "s")
    assert reply["committed_prefix"] == 2  # At most the model's limit.
    np.testing.assert_allclose(policy.runtime.samples[1][1], targets[1:3])


def test_zmq_error_replies_carry_a_code(caplog):
    from robot_policy_suite.client.wire import PROTOCOL, pack, unpack

    class Broken:
        def describe(self):
            raise RuntimeError("model crashed")
    server = ZmqPolicyServer(Broken())
    reply = unpack(server.reply(pack(dict(protocol=PROTOCOL, session="s", op="describe", request_id=3))))
    assert (reply["ok"], reply["code"], reply["error"], reply["request_id"]) == (False, "internal", "model crashed", 3)


def test_sessions_beyond_the_limit_are_closed_and_logged(caplog):
    policy = RuntimePolicy(runtime("joint_rel"), max_sessions=2)
    for session in ("a", "b", "c"):
        policy.reset(session)
    assert list(policy.sessions) == ["b", "c"] and "Closed session a" in caplog.text


def test_runtime_parses_tool_rotation():
    from robot_policy_suite.serve.runtime import parse_tool_rotation
    assert parse_tool_rotation("[[1,0,0],[0,1,0],[0,0,1]]").shape == (3, 3)


def test_serve_settings_have_explicit_shapes():
    from robot_policy_suite.cli import parser
    from robot_policy_suite.deployment import serve_settings
    server, options = serve_settings(parser().parse_args(
        ["serve", "--checkpoint", "w", "--client-tool-rotation", "[[1,0,0],[0,1,0],[0,0,1]]", "--max-joint-step", ".3"]))
    assert server == "rps" and options["transport"] == "zmq" and options["max_joint_step"] == .3
    assert options["client_tool_rotation"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]] and options["experiment_dir"] is None


@pytest.mark.parametrize("limit", [float("nan"), float("inf"), -float("inf"), 0, -.1])
def test_runtime_rejects_invalid_joint_step_limit(limit):
    with pytest.raises(ValueError, match=r"--max-joint-step \(server.max_joint_step\).*finite and positive"):
        Runtime("unused", "cpu", max_joint_step=limit)


@pytest.mark.parametrize(("transport", "schema", "cameras", "message"), [
    ("openpi", "joint_rel", ["external"], r"external.*--transport zmq"),
    ("openpi", "ee_rel", CAMERAS, r"requires a joint-space checkpoint"),
])
def test_incompatible_transport_fails_before_warm_up(monkeypatch, transport, schema, cameras, message):
    from robot_policy_suite.serve import server

    rt = runtime(schema)
    rt.cfg["data"]["cameras"] = cameras
    monkeypatch.setattr(rt, "warm_up", lambda: pytest.fail("Incompatible runtime reached warm-up"))
    monkeypatch.setattr(server, "Runtime", lambda *args: rt)
    with pytest.raises(ValueError, match=message):
        server.serve("unused", transport=transport)


@pytest.mark.parametrize("reject", ["joint_step", "recording"])
def test_rejected_request_preserves_last_plan(reject):
    """A request rejected for a joint jump or a failed recording leaves the previous plan in place."""
    from types import SimpleNamespace

    rt = runtime("joint_abs", np.zeros((4, 14), np.float32), prefix_limit=2)
    observation = joint_observation(np.zeros(14, np.float32))
    measured, images = observation["state"], observation["images"]
    plan = rt.last_plan()
    rt.infer(measured, images, PROMPT, plan=plan)
    previous = plan.targets
    # A step of 2 trips the joint-step limit; 0.01 passes it, so only the recorder can reject.
    rt.actions[1, 0] = {"joint_step": 2, "recording": .01}[reject]

    def failed_write(*args, **kwargs):
        raise RuntimeError("Recording failed")

    recorder = SimpleNamespace(write=failed_write) if reject == "recording" else None
    message = {"joint_step": "max-joint-step", "recording": "Recording failed"}[reject]
    with pytest.raises((ValueError, RuntimeError), match=message):
        rt.infer(measured, images, PROMPT, plan=plan, recorder=recorder)
    assert plan.targets is previous


def test_zmq_records_envelope_request_id():
    """Recordings take the step from the observation's sequence and the request id from the envelope."""
    from types import SimpleNamespace

    from robot_policy_suite.client.wire import PROTOCOL, pack, unpack

    policy = RuntimePolicy(runtime("joint_abs", np.zeros((4, 14), np.float32)))
    policy.reset("s")
    records = []
    policy.sessions["s"]["recorder"] = SimpleNamespace(write=lambda *args, **kwargs: records.append(kwargs))
    request = dict(protocol=PROTOCOL, session="s", op="predict", request_id=59,
                   observation=joint_observation(np.zeros(14, np.float32), sequence=7, request_id=12))
    assert unpack(ZmqPolicyServer(policy).reply(pack(request)))["ok"]
    assert (records[0]["step"], records[0]["request_id"]) == (7, 59)


def test_zmq_describes_the_tool_frame_on_both_sides():
    from scipy.spatial.transform import Rotation

    rt = runtime("ee_rel")
    policy = RuntimePolicy(rt)
    spec = policy.describe()
    for section in ("observation", "action"):
        assert spec[section]["tool_frame"] == "policy_tool"
        assert spec[section]["client_tool_rotation"] is None
    rt.client_tool_rotation = Rotation.from_euler("z", .5).as_matrix()
    spec = policy.describe()
    for section in ("observation", "action"):
        assert spec[section]["tool_frame"] == "client_tool"
        np.testing.assert_array_equal(spec[section]["client_tool_rotation"], rt.client_tool_rotation)


def test_zmq_shutdown_closes_all_recorders(monkeypatch, caplog):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import zmq

    # A mocked ZeroMQ socket; the stop event is already set, so serve() shuts down at once.
    socket = Mock()
    monkeypatch.setattr(zmq, "Context", SimpleNamespace(instance=lambda: Mock(socket=Mock(return_value=socket))))
    policy = RuntimePolicy(runtime("joint_abs"))
    good = Mock()
    broken = Mock(side_effect=RuntimeError("recording failed"))
    for session, close in (("good", good), ("broken", broken)):
        policy.reset(session)
        policy.sessions[session]["recorder"] = SimpleNamespace(close=close)
    stop = threading.Event()
    stop.set()
    ZmqPolicyServer(policy).serve(stop_event=stop)
    socket.close.assert_called_once()
    good.assert_called_once()
    broken.assert_called_once()
    assert not policy.sessions and "Failed to close recorder for session broken" in caplog.text


def test_recording_contains_the_prefix_the_model_received(tmp_path):
    import json

    from robot_policy_suite.serve.recorder import Recorder

    actions = np.zeros((4, 14), np.float32)
    actions[:, 0] = [.01, .02, .03, .04]
    rt = runtime("joint_rel", actions, prefix_limit=2)
    obs = joint_observation(np.zeros(14, np.float32))
    plan = rt.last_plan()
    recorder = Recorder(tmp_path)
    rt.infer(obs["state"], obs["images"], PROMPT, plan=plan, recorder=recorder)
    obs["state"]["left_arm_joint"][0] = .01
    rt.infer(obs["state"], obs["images"], PROMPT, plan=plan, committed=(1, 2), recorder=recorder)
    recorder.close()
    first, second = map(json.loads, (recorder.directory / "steps.jsonl").read_text().splitlines())
    assert first["prefix"] is None
    np.testing.assert_array_equal(second["prefix"], rt.samples[1][1])
    np.testing.assert_allclose(np.asarray(second["prefix"])[:, 0], [.01, .02])


def test_zmq_preserves_committed_physical_targets_when_model_changes_them(monkeypatch):
    """Committed targets are replayed exactly even when the model alters its prefix, and the following
    delta steps continue from them."""
    state = np.zeros(14, np.float32)
    actions = np.zeros((4, 14), np.float32)
    actions[:, 0] = [.01, .02, .03, .04]
    rt = runtime("joint_delta", actions, prefix_limit=2)
    predict = rt.model.predict_sample

    def rounded(sample, prefix=None):
        result = predict(sample, prefix)
        if prefix is not None:
            result[:len(prefix)] += .015
        return result

    monkeypatch.setattr(rt.model, "predict_sample", rounded)
    policy = RuntimePolicy(rt)
    policy.reset("s")
    first = policy.predict(joint_observation(state), "s")
    moved = state.copy()
    moved[0] = .01
    second = policy.predict(joint_observation(
        moved, 2, committed_prefix=dict(offset=1, length=2)), "s")
    for name, targets in first["actions"].items():
        np.testing.assert_array_equal(second["actions"][name][:2], targets[1:3])
    # Committed 0.03 and 0.06, then deltas of 0.03 and 0.04.
    np.testing.assert_allclose(second["actions"]["left_arm_joint"][2:, 0], [.09, .13])


@pytest.mark.parametrize("session", ["old", "new"])
def test_zmq_reset_succeeds_after_recorder_close_error(session, caplog):
    from unittest.mock import Mock

    from robot_policy_suite.client.wire import PROTOCOL, pack, unpack

    policy = RuntimePolicy(runtime("joint_rel"), max_sessions=1)
    policy.reset("old")
    recorder = Mock()
    recorder.close.side_effect = OSError("disk error")
    policy.sessions["old"]["recorder"] = recorder
    reply = ZmqPolicyServer(policy).reply(pack(dict(protocol=PROTOCOL, session=session, op="reset")))
    assert unpack(reply)["ok"]
    assert list(policy.sessions) == [session]
    assert policy.sessions[session]["recorder"] is None
    recorder.close.assert_called_once()
    assert "Failed to close recorder for session old" in caplog.text
