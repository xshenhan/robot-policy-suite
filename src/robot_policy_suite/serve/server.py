"""`rps serve`: load a checkpoint, warm it up, and serve it over one transport.

| Transport | Client | Module |
|---|---|---|
| `zmq` (default) | the controller SDK, `robot_policy_suite.client.RemotePolicy` | `serve.zmq_server` |
| `openpi` | an openpi-client in joint mode (WebSocket) | `serve.openpi_joint` |

Each transport decodes its wire format and calls the shared `Runtime.infer`.
"""
from __future__ import annotations

from robot_policy_suite.deployment import (
    DEFAULT_DEVICE,
    DEFAULT_HOST,
    DEFAULT_MAX_JOINT_STEP,
    DEFAULT_PORT,
)
from robot_policy_suite.serve.runtime import Runtime


def serve(checkpoint, host=DEFAULT_HOST, port=DEFAULT_PORT, device=DEFAULT_DEVICE, pretrained=None,
          experiment_dir=None, relocate=None, record_dir=None, transport="zmq", client_tool_rotation=None,
          max_joint_step=DEFAULT_MAX_JOINT_STEP):
    """Load `checkpoint`, warm it up and serve it over `transport` ("zmq" or "openpi") until stopped.

    The arguments mirror the `rps serve` flags (`deployment.serve_settings`); `Runtime` describes
    the checkpoint options.

    Raises:
        ValueError: If `transport` is unknown or the checkpoint cannot use it.
    """
    runtime = Runtime(checkpoint, device, pretrained, experiment_dir, relocate, client_tool_rotation, max_joint_step)
    if transport == "openpi":  # Fail before the slow warm-up if the checkpoint cannot use it.
        from robot_policy_suite.serve.openpi_joint import check_joint_runtime
        check_joint_runtime(runtime)
    # Warm up before listening, so the port opens only once the model is ready. XR1 still records a
    # CUDA graph the first time it sees a new prompt.
    seconds = runtime.warm_up()
    if seconds is not None:
        print(f"Warm-up inference took {seconds:.1f} s", flush=True)
    if record_dir:
        print(f"Recording model inputs to {record_dir}", flush=True)
    if transport == "openpi":
        from robot_policy_suite.serve.openpi_joint import serve_openpi
        return serve_openpi(runtime, host, port, record_dir)
    if transport != "zmq":
        raise ValueError(f"Unknown transport {transport!r}; choose zmq or openpi")
    from robot_policy_suite.serve.zmq_server import RuntimePolicy, ZmqPolicyServer
    server = ZmqPolicyServer(RuntimePolicy(runtime, record_dir=record_dir), f"tcp://{host}:{port}")
    return server.serve(ready=lambda endpoint: print(runtime.banner("zmq", endpoint), flush=True))
