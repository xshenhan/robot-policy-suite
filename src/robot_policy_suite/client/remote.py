"""Controller SDK for the ZMQ transport of `rps serve`.

`RemotePolicy` is a controller-independent synchronous client. Call `predict` to receive whole
action chunks and schedule them yourself, or `step` to let the SDK queue each chunk and return one
target per control tick. Messages use the ``rps/1`` MessagePack format (`client.wire`) over a ZMQ
REQ socket.
"""
import itertools
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass

from .wire import PROTOCOL, pack, unpack

# Seconds to wait for a reply, which includes inference. The server warms up before it listens, so
# replies normally take well under a second; the bound is generous for a model served without
# warm-up (on the CPU) or one that records a new CUDA graph for its first request with a new
# prompt (XR1).
DEFAULT_TIMEOUT_S = 300


class RemoteError(RuntimeError):
    """The server refused or failed a request.

    `code` is the server's error code: ``bad_request`` for a request the client must fix,
    ``internal`` for a failure of the server.
    """

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ActionChunk:
    """An action chunk returned by `RemotePolicy.predict`.

    Attributes:
        actions: Named absolute targets, each [horizon, width].
        dt: Seconds between consecutive targets.
        sequence: `sequence` of the observation this chunk answers.
        session: Client session the chunk belongs to.
        committed_prefix: Leading steps taken over from the session's previous chunk (the
            committed prefix); 0 when none was requested.
    """

    actions: dict
    dt: float
    sequence: int
    session: str
    committed_prefix: int = 0

    @property
    def horizon(self):
        """Number of steps in the chunk."""
        return len(next(iter(self.actions.values())))


class RemotePolicy:
    """Synchronous client for a policy served by `rps serve --transport zmq`.

    Use `predict` with a controller that schedules chunks itself, or `step` to let this SDK
    schedule them. `reset` immediately invalidates in-flight replies and queued actions; the
    server-side session is reset on the next request. Each request creates and closes its ZMQ
    socket on the calling thread.

    Args:
        endpoint: ZMQ endpoint of the server, e.g. ``"tcp://gpu-host:7009"``.
        timeout_s: Seconds to wait for each reply.
        execution_horizon: Targets of each chunk that `step` returns before it requests the next
            chunk; None uses the checkpoint's (``describe()["action"]["execution_horizon"]``).
    """
    def __init__(self, endpoint, *, timeout_s=DEFAULT_TIMEOUT_S, execution_horizon=None):
        self.endpoint = endpoint
        self.timeout_s = timeout_s
        self.execution_horizon = execution_horizon
        self._lock = threading.RLock()
        self._call_lock = threading.Lock()
        self._schedule_lock = threading.Lock()
        self._ids = itertools.count(1)
        self._session = uuid.uuid4().hex
        self._closed = False
        self._needs_reset = True
        self._spec = None
        self._queue = deque()

    def _current(self, session):
        """Raise ConnectionAbortedError if the client was closed or `session` was reset."""
        with self._lock:
            if self._closed or session != self._session:
                raise ConnectionAbortedError("Policy request was cancelled")

    def _rpc(self, operation, session, **payload):
        """Send one request and return its `result`, giving up on timeout or cancellation."""
        import zmq
        self._current(session)
        request = dict(protocol=PROTOCOL, op=operation, request_id=next(self._ids), session=session, **payload)
        # A fresh socket per request, used and closed on this thread (ZMQ sockets are not
        # thread-safe); closing it also drops a reply that arrives after a cancel or timeout.
        socket = zmq.Context.instance().socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        deadline = time.monotonic() + self.timeout_s
        try:
            socket.connect(self.endpoint)
            socket.send(pack(request), flags=zmq.DONTWAIT)
            while True:
                self._current(session)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Policy {operation} timed out")
                # Poll in slices of at most 50 ms so that reset() and close() take effect promptly.
                if socket.poll(max(1, min(50, int(remaining * 1000)))):
                    response = unpack(socket.recv())
                    break
            self._current(session)
            if not response.get("ok"):
                raise RemoteError(response.get("error", "Remote policy failed"), response.get("code"))
            return response["result"]
        finally:
            socket.close()

    def describe(self):
        """Return the server's description of the checkpoint: observation, action, task and prompt."""
        with self._call_lock:
            with self._lock:
                session = self._session
            spec = self._rpc("describe", session)
            with self._lock:
                self._current(session)
                self._spec = spec
            return spec

    def reset(self):
        """Start a new session: drop queued actions and ignore replies to earlier requests.

        The server-side session is reset with the next request.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Policy client is closed")
            self._session = uuid.uuid4().hex
            self._needs_reset = True
            self._spec = None
            self._queue.clear()

    def _predict(self, observation, session):
        # The first request of a session fetches the description and resets the server session.
        with self._call_lock:
            with self._lock:
                self._current(session)
                spec = self._spec
                needs_reset = self._needs_reset
            if spec is None:
                spec = self._rpc("describe", session)
                with self._lock:
                    self._current(session)
                    self._spec = spec
            if needs_reset:
                self._rpc("reset", session)
                with self._lock:
                    self._current(session)
                    self._needs_reset = False
            result = self._rpc("predict", session, observation=observation)
            return ActionChunk(result["actions"], float(result["dt"]), observation["sequence"], session,
                               int(result.get("committed_prefix", 0)))

    def predict(self, observation):
        """Return the action chunk for one observation; the caller schedules its execution.

        Args:
            observation: `sequence`, `state`, `images` and `prompt`, and optionally
                `committed_prefix` (docs/controllers.md describes each field).

        Returns:
            An `ActionChunk` of named absolute targets.

        Raises:
            RemoteError: If the server rejects or fails the request.
            TimeoutError: If no reply arrives within `timeout_s`.
            ConnectionAbortedError: If the client is reset or closed while waiting.
        """
        with self._lock:
            session = self._session
        return self._predict(observation, session)

    def step(self, observation):
        """Return the next single target, requesting a new chunk when the queue is empty.

        Call once per control tick, and do not also schedule `predict` chunks on this client.
        The first `execution_horizon` targets of each chunk are queued.
        """
        with self._schedule_lock:
            with self._lock:
                session = self._session
                self._current(session)
                if self._queue:
                    return self._queue.popleft()
            chunk = self._predict(observation, session)
            with self._lock:
                self._current(session)
                execution_horizon = self.execution_horizon or self._spec["action"].get("execution_horizon")
                count = min(chunk.horizon, execution_horizon or chunk.horizon)
                self._queue.extend({name: value[i].copy() for name, value in chunk.actions.items()}
                                   for i in range(count))
                return self._queue.popleft()

    def close(self):
        """Close the client; pending and later requests raise ConnectionAbortedError."""
        with self._lock:
            self._closed = True
            self._queue.clear()
