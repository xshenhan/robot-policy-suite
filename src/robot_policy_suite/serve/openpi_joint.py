"""OpenPI WebSocket transport for joint-space checkpoints (`rps serve --transport openpi`).

The transport speaks the openpi-client WebSocket protocol (MessagePack with NumPy arrays) and
adapts it to the shared `Runtime` for joint-space checkpoints:

- request: `observation/state` = [left 6 joints, left gripper, right 6 joints, right gripper]
  (14D, the joint-space state layout), `observation/image`, `observation/left_wrist_image` and
  `observation/right_wrist_image` (RGB uint8), and `prompt`. `step` is optional; when omitted,
  steps count up from zero on each connection.
- reply: `actions` [T, 26] in a 26-column action layout whose first 12 columns hold end-effector
  poses, T = the checkpoint's `policy.execution_horizon`. Only the gripper columns (12, 13) and
  the arm-joint columns (14:20 left, 20:26 right) carry absolute targets; a client in joint mode
  executes those and must ignore the end-effector columns 0:12, which are left at zero.

Frames are resized to the model's input size, so clients should send them at the recorded size.
A model that takes recorded-size frames (XR1, 960x720) and receives 224x224 views gets them
upscaled: the aspect ratio is restored, but the detail above 224 pixels is lost.

A request whose state is not 14D is rejected before any plan is returned. In particular, a 26D
end-effector state comes from a client in end-effector mode, which would execute the zeroed
end-effector columns.

A client may ask for the next plan while the current one runs (asynchronous execution). With
real-time chunking (request fields `rtc_enabled`, `executed_steps`, `inference_delay` and
`reset_rtc`), a model that conditions on committed actions (XR1; `Runtime.prefix_limit`) starts
the new plan with the steps of the running plan that execute during inference (the committed
prefix). Other models accept only requests without `rtc_enabled`.

    rps serve --checkpoint RUN_DIR/checkpoint --transport openpi --port 8000

`GET /health` on the same port answers 200 once the server accepts connections.
"""
from __future__ import annotations

import functools
import logging
from http import HTTPStatus

import msgpack
import numpy as np

from robot_policy_suite.client.conventions import JOINT
from robot_policy_suite.deployment import DEFAULT_HOST, DEFAULT_PORT
from robot_policy_suite.serve.layouts import joint_vector
from robot_policy_suite.serve.recorder import Recorder
from robot_policy_suite.serve.runtime import RequestError, error_code

log = logging.getLogger(__name__)
# Training camera name -> request key of its frame.
IMAGE_KEYS = {"ego": "observation/image", "wrist_left": "observation/left_wrist_image",
              "wrist_right": "observation/right_wrist_image"}
WIDTH = 26  # Columns of each reply row.
# Joint-space vector index -> column of the 26-column reply layout.
COLUMNS = {**{i: 14 + i for i in range(6)}, 6: 12, **{7 + i: 20 + i for i in range(6)}, 13: 13}


def _pack_array(obj):
    """Encode NumPy arrays and scalars as openpi-client's msgpack_numpy does."""
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack_array(obj):
    """Decode openpi-client's msgpack_numpy arrays and scalars; other maps pass through."""
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


def mibot_joint_actions(targets):
    """Convert absolute joint-space targets [T, 14] to [T, 26] reply rows; only gripper and joint columns are set."""
    targets = np.asarray(targets, np.float32)
    out = np.zeros((len(targets), WIDTH), np.float32)
    for source, column in COLUMNS.items():
        out[:, column] = targets[:, source]
    return out


def check_joint_runtime(runtime):
    """Check that `runtime` is a joint-space checkpoint whose cameras this transport receives.

    Raises:
        ValueError: If the checkpoint is not joint-space or needs another camera.
    """
    if runtime.layout.convention != JOINT:
        raise ValueError(f"The openpi transport requires a joint-space checkpoint; serve {runtime.schema} "
                         "with --transport zmq")
    cameras = runtime.cfg["data"]["cameras"]
    if not set(cameras) <= IMAGE_KEYS.keys():
        raise ValueError(f"MiBot's openpi client sends cameras {sorted(IMAGE_KEYS)}; the checkpoint takes {cameras}. "
                         "Use --transport zmq with a controller that supplies the checkpoint's cameras")


class JointPolicy:
    """Policy state of one connection: openpi joint-mode requests -> absolute joint and gripper targets."""

    def __init__(self, runtime, recorder=None):
        self.runtime = runtime
        check_joint_runtime(runtime)
        self.recorder = recorder
        self.last_step = None
        self.plan = runtime.last_plan()

    def metadata(self):
        """Server metadata, sent once when a connection opens (the openpi-client handshake)."""
        cfg = self.runtime.cfg
        return dict(server="rps", policy=cfg["policy"]["name"], task=cfg["task"], prompt=cfg["prompt"],
                    action_schema=self.runtime.schema, state="joint14", actions="mibot_eef26_absolute_joints",
                    horizon=int(cfg["policy"]["horizon"]), execution_horizon=self.runtime.execution_horizon)

    def measured(self, obs):
        """Return named joint and gripper measurements from the 14D `observation/state`.

        Raises:
            RequestError: If the state is not 14 numeric values.
        """
        try:
            state = np.asarray(obs.get("observation/state"), np.float32).reshape(-1)
        except (TypeError, ValueError, OverflowError) as exc:
            raise RequestError("Send observation/state as 14 numeric joint values for MiBot's joint mode") from exc
        if state.shape != (14,):
            raise RequestError(f"Expected the 14D joint state of MiBot's joint mode, got {list(state.shape)}; "
                               "send the 14D joint state")
        return {"left_arm_joint": state[0:6], "left_gripper_pos": state[6:7],
                "right_arm_joint": state[7:13], "right_gripper_pos": state[13:14]}

    def committed(self, obs):
        """Return (offset, length) of the last plan's committed prefix for an RTC request, or None.

        `offset` is `executed_steps`; `length` is `inference_delay`, or the model's prefix limit
        when the request omits it. Returns None when there is no remembered plan, the offset is
        past its end, or `reset_rtc` asks to forget it.

        Raises:
            RequestError: If the request enables RTC but the model takes no committed prefix.
        """
        if not obs.get("rtc_enabled"):
            return None
        if self.plan is None:
            raise RequestError(f"{self.runtime.cfg['policy']['name']} takes no committed action prefix; "
                               "send requests without rtc_enabled")
        if obs.get("reset_rtc"):
            self.plan.clear()
            return None
        offset, delay = int(obs.get("executed_steps", 0)), obs.get("inference_delay")
        length = self.plan.limit if delay is None else int(delay)
        if self.plan.targets is None or offset >= len(self.plan.targets):
            return None
        return offset, min(length, len(self.plan.targets) - offset)

    def infer(self, obs):
        """Answer one request with the reply map: `actions` [T, 26] and `server_timing`."""
        step = int(obs.get("step", 0 if self.last_step is None else self.last_step + 1))
        # A step that does not increase means the client restarted or reset.
        if self.last_step is not None and step <= self.last_step:
            if self.plan is not None:
                self.plan.clear()
            if self.recorder is not None:
                self.recorder.new_episode()
        images = {camera: obs.get(key) for camera, key in IMAGE_KEYS.items() if key in obs}
        result = self.runtime.infer(self.measured(obs), images, obs.get("prompt"),
                                    plan=self.plan, committed=self.committed(obs), rows=self.runtime.execution_horizon,
                                    recorder=self.recorder, step=step)
        self.last_step = step
        reply = {"actions": mibot_joint_actions(joint_vector(result.targets)),
                 "server_timing": {"infer_ms": result.inference_ms}}
        return reply


def decode(message):
    """Unpack one binary request into an observation map.

    Raises:
        RequestError: If the message is not a msgpack map.
    """
    try:
        obs = unpackb(message)
    except Exception as exc:  # noqa: BLE001 - any malformed message is the client's error
        raise RequestError(f"Cannot decode the observation: {exc}") from None
    if not isinstance(obs, dict):
        raise RequestError("Expected an observation map")
    return obs


def serve_openpi(runtime, host=DEFAULT_HOST, port=DEFAULT_PORT, record_dir=None, ready=None):
    """Serve `runtime` over the openpi WebSocket protocol until the process stops.

    Each connection gets its own `JointPolicy`, and its own `Recorder` when `record_dir` is set.
    Failed requests get a string reply ``"<code>: <message>"`` and the connection stays open.
    `ready`, if given, is called with the server once it listens.
    """
    from websockets.sync.server import serve

    check_joint_runtime(runtime)

    def health(connection, request):
        # Answer HTTP health probes on the WebSocket port; other requests continue to the handshake.
        if request.path.rstrip("/") == "/health":
            return connection.respond(HTTPStatus.OK, "ok\n")
        return None

    def handler(connection):
        peer = "{}-{}".format(*connection.remote_address[:2]) if connection.remote_address else "client"
        recorder = Recorder(record_dir, peer) if record_dir else None
        policy = JointPolicy(runtime, recorder)
        try:
            connection.send(packb(policy.metadata()))
            for message in connection:
                if isinstance(message, str):
                    connection.send("bad_request: expected a binary msgpack observation")
                    continue
                try:
                    reply = packb(policy.infer(decode(message)))
                except Exception as exc:  # noqa: BLE001 - every failed request gets an error reply
                    code = error_code(exc)
                    if code == "internal":
                        log.exception("Inference request from %s failed", peer)
                    else:
                        log.warning("Bad request from %s: %s", peer, exc)
                    # openpi-client raises a string reply as an error; the connection stays open.
                    connection.send(f"{code}: {exc}")
                    continue
                connection.send(reply)
        finally:
            if recorder is not None:
                recorder.close()

    with serve(handler, host, port, compression=None, max_size=None, process_request=health) as server:
        address = "{}:{}".format(*server.socket.getsockname()[:2])
        print(runtime.banner("openpi", f"ws://{address}") + f"\nHealth: http://{address}/health", flush=True)
        if ready:
            ready(server)
        server.serve_forever()
