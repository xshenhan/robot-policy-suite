"""ZMQ policy service for the controller SDK (`rps serve --transport zmq`, `client.RemotePolicy`).

`ZmqPolicyServer` answers `describe`, `reset` and `predict` requests for any object with those
methods, and `RuntimePolicy` provides them for a loaded checkpoint. `describe` declares the
physical convention of the checkpoint's action space (`client.conventions`): which state and
cameras the controller sends and which absolute targets it receives.
"""
import logging
from collections import OrderedDict

import numpy as np

from robot_policy_suite.client.conventions import ACTIVE_PARTS, UNITS
from robot_policy_suite.client.images import distortion_mode
from robot_policy_suite.client.wire import PROTOCOL, pack, unpack
from robot_policy_suite.deployment import DEFAULT_HOST, DEFAULT_PORT
from robot_policy_suite.serve.runtime import RequestError, error_code

log = logging.getLogger(__name__)
MAX_SESSIONS = 32  # Open sessions kept; resetting one more closes the least recently used.
POLL_MS = 100  # Milliseconds between checks of the stop event while `serve` is idle.


class ZmqPolicyServer:
    """REP-socket server that answers `describe`, `reset` and `predict` requests for `policy`.

    Requests are handled one at a time. Every reply echoes `protocol`, `request_id` and `session`
    and carries either `ok=True` and the `result`, or `ok=False` with an error `code` and message.
    """

    def __init__(self, policy, endpoint=f"tcp://{DEFAULT_HOST}:{DEFAULT_PORT}"):
        self.policy = policy
        self.endpoint = endpoint

    def serve(self, stop_event=None, ready=None):
        """Bind, call `ready(endpoint)`, and answer requests until `stop_event` is set.

        The policy's `close`, if any, runs on exit.
        """
        import zmq
        socket = zmq.Context.instance().socket(zmq.REP)
        socket.setsockopt(zmq.LINGER, 0)
        try:
            socket.bind(self.endpoint)
            self.endpoint = socket.getsockopt_string(zmq.LAST_ENDPOINT)
            if ready:
                ready(self.endpoint)
            while stop_event is None or not stop_event.is_set():
                if socket.poll(POLL_MS):
                    socket.send(self.reply(socket.recv()))
        finally:
            socket.close()
            close = getattr(self.policy, "close", None)
            if close is not None:
                close()

    def reply(self, message):
        """Answer one packed request with a packed reply; any exception becomes an error reply."""
        request_id = session = None
        try:
            request = unpack(message)
            request_id, session = request.get("request_id"), request.get("session")
            op = request["op"]
            if op == "describe":
                result = self.policy.describe()
            elif op == "reset":
                self.policy.reset(session)
                result = {}
            elif op == "predict":
                observation = {**request["observation"], "request_id": request_id}
                result = self.policy.predict(observation, session)
            else:
                raise RequestError("Set the policy operation to describe, reset or predict")
            return pack(dict(protocol=PROTOCOL, request_id=request_id, session=session,
                             ok=True, result=result))
        except Exception as exc:
            code = error_code(exc)
            if code == "internal":
                log.exception("Policy request failed")
            return pack(dict(protocol=PROTOCOL, request_id=request_id, session=session,
                             ok=False, code=code, error=str(exc)))


class RuntimePolicy:
    """A loaded `Runtime` behind named physical observations and actions.

    Each session holds its last observation sequence, its recording (one directory per session)
    and, for models that take a committed prefix, its last plan.
    """

    def __init__(self, runtime, max_sessions=MAX_SESSIONS, record_dir=None):
        self.runtime = runtime
        self.max_sessions = max_sessions
        self.record_dir = record_dir
        self.sessions = OrderedDict()

    def describe(self):
        """Describe the checkpoint for controllers: observation, action convention and units, task, prompt."""
        runtime, cfg = self.runtime, self.runtime.cfg
        layout = runtime.layout
        frames = {}
        if layout.end_effector:
            rotation = runtime.client_tool_rotation
            frames = dict(tool_frame="policy_tool" if rotation is None else "client_tool",
                          client_tool_rotation=None if rotation is None else rotation.tolist())
        return dict(
            observation=dict(cameras=list(cfg["data"]["cameras"]),
                             state={name: [width] for name, width in layout.state.items()}, color="RGB",
                             distortion_mode=distortion_mode(cfg["data"].get("client_distortion_mode", 0)),
                             image_size=list(runtime.image_size), **frames),
            action=dict(schema=runtime.schema, convention=layout.convention, **(UNITS[layout.convention] | frames),
                        components={name: [width] for name, width in layout.targets.items()},
                        active_parts=list(ACTIVE_PARTS), horizon=runtime.execution_horizon,
                        execution_horizon=runtime.execution_horizon, dt=1.0 / cfg["data"].get("fps", 30),
                        committed_prefix_limit=runtime.prefix_limit),
            task=cfg["task"], prompt=cfg["prompt"], fixed_prompt=cfg["data"].get("prompt_source", "task") == "task")

    def reset(self, session):
        """Start `session` afresh, closing the least recently used session beyond `max_sessions`."""
        self._close(session, self.sessions.pop(session, None))
        recorder = None
        if self.record_dir:
            from robot_policy_suite.serve.recorder import Recorder
            recorder = Recorder(self.record_dir, f"zmq-{session}")
        self.sessions[session] = dict(recorder=recorder, plan=self.runtime.last_plan())
        while len(self.sessions) > self.max_sessions:
            evicted, state = self.sessions.popitem(last=False)
            log.warning("Closed session %s: more than %d sessions were open", evicted, self.max_sessions)
            self._close(evicted, state)

    def close(self):
        """Close every session's recorder."""
        while self.sessions:
            session, state = self.sessions.popitem()
            self._close(session, state)

    @staticmethod
    def _close(session, state):
        if state and state.get("recorder") is not None:
            try:
                state["recorder"].close()
            except Exception:
                log.exception("Failed to close recorder for session %s", session)

    def predict(self, observation, session):
        """Infer one observation of `session` and return its named absolute targets.

        Raises:
            RequestError: If the session is unknown or the observation does not match the checkpoint.
        """
        state = self.sessions.get(session)
        if state is None:  # e.g. after the server restarted
            raise RequestError(f"Unknown session {session!r}; call reset() to start a new one")
        self.sessions.move_to_end(session)
        sequence = observation["sequence"]
        result = self.runtime.infer(observation.get("state", {}), observation.get("images") or {},
                                    observation.get("prompt"), plan=state["plan"],
                                    committed=self.committed(observation, state), recorder=state["recorder"],
                                    step=sequence, request_id=observation.get("request_id"))
        return dict(actions={name: np.asarray(value, np.float32) for name, value in result.targets.items()},
                    sequence=sequence, dt=1.0 / self.runtime.cfg["data"].get("fps", 30),
                    committed_prefix=result.committed)

    def committed(self, observation, state):
        """(offset, length) of the session's last plan that runs during inference, if asked for."""
        value = observation.get("committed_prefix")
        if value is None:
            return None
        if state["plan"] is None:
            raise RequestError(f"{self.runtime.cfg['policy']['name']} takes no committed prefix "
                               "(committed_prefix_limit is 0); omit committed_prefix")
        return int(value["offset"]), int(value["length"])
