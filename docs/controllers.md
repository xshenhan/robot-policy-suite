# Controllers and transports

`rps serve` runs on the GPU machine and answers observations from a robot controller with action
chunks. Every transport takes RGB frames and returns absolute targets. The two transports compare as
follows:

| | `--transport zmq` (default) | `--transport openpi` |
|---|---|---|
| Client | vendor-independent controller SDK (`RemotePolicy`) for two-arm layouts | an OpenPI WebSocket client in joint mode ([below](#joint-space-clients-over-openpi)) |
| Checkpoints | end-effector and joint spaces, `ee6d20_anchor`, `xr1_arms_delta14` | joint spaces |
| Wire | MessagePack over ZMQ REQ/REP, raw RGB | openpi-client msgpack over WebSocket |
| Plan rows | `policy.execution_horizon` | `policy.execution_horizon` |
| Health | `python -m robot_policy_suite.serve.tcp_health --target-port PORT` | `GET /health` on the server port |
| Asynchronous execution | `committed_prefix` in observations | `rtc_enabled`, `executed_steps`, `inference_delay` in requests |

`tcp_health` exposes an HTTP probe (default port 7008) for the TCP port of the policy server.

## Serving

```bash
rps serve --checkpoint /path/to/checkpoint --transport zmq --port 7009
```

RPS looks for `experiment.json` in the checkpoint directory, then in `--experiment-dir` if given,
and then in the parent directories. Serving through a site is described for
[GR00T](act-groot.md#deploy).

In a deployment YAML, `models.<name>.relocate` maps dotted keys such as `policy.text_encoder` to
local asset paths. Each key must already hold an absolute path in the experiment. For OpenVLA
checkpoints from the RPS training loop, `--pretrained` or `models.<name>.pretrained` sets the
location of the base weights.

`--record-dir DIR` saves the resized frames as `<camera>.mp4` and the model inputs and plans in
`steps.jsonl`. The [ZMQ profile](../configs/deploy/example.yaml) shows the deployment settings.

The `openpi` transport rejects end-effector checkpoints; serve them with `--transport zmq`.

The following server options apply to every transport:

- `--client-tool-rotation '[[0,0,1],[0,-1,0],[1,0,0]]'` (`server.client_tool_rotation`): the
  rotation T with R_client = R_train @ T, for a robot that reports end-effector orientations in a
  different tool frame from the training data. Measured rotations are converted to the training
  frame and planned rotations back to the client frame; positions are unchanged. Leave it unset
  when the frames agree. The server prints T at startup.
- `--max-joint-step` (`server.max_joint_step`, default 0.5 rad): the server rejects a joint-space
  plan whose first target, or any pair of consecutive targets, moves an arm joint further than this
  limit. The limit must be finite and positive. Grippers are exempt.

On a GPU, `rps serve` runs warm-up predictions before it opens the port. `RPS_COMPILE` selects the
`torch.compile` mode for supported policies: `reduce-overhead` (default), `default`,
`max-autotune`, `max-autotune-no-cudagraphs` or `off`. The compiled part of each policy is:

| Policy | Compiled part |
|---|---|
| ACT | the model (CLIP stays eager) |
| π0, π0.5, SmolVLA (LeRobot) | the flow-matching sampler |
| π0.5 (OpenPI PyTorch) | OpenPI's sampler (defaults to `max-autotune`, overridden by `RPS_COMPILE`) |
| GR00T | the action head's DiT |
| XR1 | the DiT, plus one CUDA graph per prompt for the VLM prefill |
| π0, π0.5 (OpenPI JAX) | XLA compiles the whole policy |
| OpenVLA, WALL, LingBot | served eagerly |

## The controller SDK

Install the SDK in the controller's Python environment with `pip install -e '.[client]'`; it does
not require PyTorch.

```python
from robot_policy_suite.client import RemotePolicy

policy = RemotePolicy("tcp://POLICY_SERVER_IP:7009")
policy.reset()
spec = policy.describe()
chunk = policy.predict(observation)   # your controller schedules the chunk
# or: target = policy.step(observation), once per controller tick
policy.close()
```

`describe()` reports what the checkpoint expects and returns:

- `observation`: `cameras` (training camera names), `state` (name -> shape), `color` (RGB),
  `distortion_mode`, and `image_size` (the server resizes frames to this size, so send them at
  camera resolution);
- `action`: `schema` (the checkpoint's action space), `convention`, units and frames,
  `components`, `active_parts`, `horizon` (rows per reply), `execution_horizon` (the same reply row
  count), `dt` and `committed_prefix_limit`. `step()` uses that count by default and accepts a
  client-side override of the execution horizon; callers that schedule their own plans should use
  the returned `ActionChunk.horizon`;
- `task`, `prompt` and `fixed_prompt` (whether training used a single fixed prompt).

For end-effector checkpoints, both `observation` and `action` report `tool_frame` and
`client_tool_rotation`. Measurements and targets use `policy_tool` with a null rotation when
the server rotation is unset, or `client_tool` with the configured 3×3 matrix.

The convention depends on the checkpoint's action space:

| Convention | Action spaces | State and targets |
|---|---|---|
| `dual_arm_eef_rotvec_v1` | `ee_*`, `ee6d20_anchor`, `xr1_arms_delta14` | per arm `{side}_ee_pos` [3] (m), `{side}_ee_aa` [3] (rotation vector, rad) in the arm-base frame, `{side}_gripper_pos` [1]; `xr1_arms_delta14` also needs `{side}_arm_joint` [6] and `waist_pos` [1] |
| `dual_arm_joint_v1` | `joint_*` | per arm `{side}_arm_joint` [6] (rad), `{side}_gripper_pos` [1] |

The ZMQ transport uses protocol `rps/1`. Each observation carries an increasing `sequence`, the
named `state` and `images` (training camera name to RGB uint8), and the `prompt` when an instruction
is selected. Live frames must be prepared according to `data.client_distortion_mode`, which takes
one of the following values:

| Name | Integer code | Meaning |
|---|---|---|
| `none` | 0 | frames as the camera delivers them (pinhole cameras) |
| `empirical` | 1 | MiBot's built-in fisheye rectification |
| `calibrated_fisheye` | 2 | each fisheye camera rectified with its recorded calibration, as `python -m robot_policy_suite.data.arx_rosbag` rectifies training videos |

Call `reset()` on a pause, a takeover, a prompt change or an episode boundary. It clears queued
targets and invalidates in-flight replies. The default request timeout is 300 s (`timeout_s`).
The controller remains responsible for timing, interpolation and hardware I/O.

With XR1, send `committed_prefix: {"offset": o, "length": n}` while the previous chunk is running:
`o` steps had run when the observation was captured, and `n` more will run during inference. The
new chunk starts with those targets, and `ActionChunk.committed_prefix` reports their number.

### Example: a Cartesian controller

[`examples/controllers/cartesian/rps_policy.py`](../examples/controllers/cartesian/rps_policy.py)
is a complete `reset()`/`step(obs)` policy for a dual-arm controller that takes per-arm poses
(position and XYZW quaternion) and gripper targets. It supports `ee_abs`, `ee_delta`, `ee_rel` and
`ee6d20_anchor`, converts between the frames of the controller and those of the training data with
a measured calibration
([calibration.example.yaml](../examples/controllers/cartesian/calibration.example.yaml)), and
checks `describe()` before the first step. To use it, copy the file and adapt `measured()` and
`command()` to the controller's keys. Set `policy_tool_to_controller_tool` for each arm to the 4×4
transform from the tool frame of the training data to the tool frame of the controller. Leave
`server.client_tool_rotation` and `--client-tool-rotation` unset when the example handles the
conversion.

## Joint-space clients over openpi

`rps serve --transport openpi` serves joint-space checkpoints over the openpi-client WebSocket
protocol (`serve/openpi_joint.py`). Requests carry the 14D joint state and three RGB views; replies
use MiBot's 26-column layout with only the gripper and joint columns set. Use the task YAML created
for the checkpoint ([task setup](../README.md#training-on-your-data)).

```bash
rps serve --checkpoint /path/to/checkpoint --transport openpi
```

The server resizes frames to the model's input size and returns absolute plans; send frames at
the recorded size. A client may request the next plan while the current one runs. With real-time
chunking (`rtc_enabled`, `executed_steps` and `inference_delay` in the request), the server passes
the next steps of the running plan to the model as a committed prefix, re-expressed relative to the
new observation. Each connection keeps its own last plan, so a new connection starts without a
prefix. Only models that support a committed prefix (XR1) accept one; for other models the server
rejects such requests.

With the ZMQ SDK, if an arms-only checkpoint requires `waist_pos` and the robot does not supply it,
the MiBot adapter (`robot_policy_suite.client.adapters.mibot`) sends a zero lift measurement for
inference and leaves the lift out of the returned plan.

## Your own robot script

`rps client` can launch an existing robot script against a running policy server:

```bash
rps client --script /path/to/run_task.sh --server-host POLICY_SERVER_IP --port 7009
```

The wrapper sets `MODEL_SERVER_HOST` and `MODEL_SERVER_PORT`, and sets `WEB_CONTROL_HOST` to
`0.0.0.0` if it is unset. The script binds its own web page to `WEB_CONTROL_HOST` and handles camera
processing, action conversion and prompts.
