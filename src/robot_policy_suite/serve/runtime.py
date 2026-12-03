"""Load a checkpoint and turn one robot observation into the checkpoint's action plan.

`Runtime` is the transport-neutral core of `rps serve`. Every transport (ZMQ for the controller
SDK, the OpenPI WebSocket transport for joint-space clients) decodes its own wire format into
named measurements and camera frames keyed by the training camera names, calls `Runtime.infer`,
and encodes the absolute targets it returns. Offline open-loop evaluation calls `Runtime.predict`
with samples read from recorded episodes.

Terms used here:

- experiment directory: the directory holding the run's `experiment.json` (task, data and policy
  settings); `find_experiment_dir` looks for it at and above the checkpoint.
- RPS runtime: a checkpoint of the RPS training loop (a `step_*` directory with COMPLETED.json and
  normalize.json), loaded by the method's `Backend.load_runtime`. RPS normalizes states and
  actions with normalize.json and batches samples with the method's collate function.
- upstream runtime: a checkpoint of the method's upstream trainer (OpenPI, GR00T, WALL, LingBot,
  XR1), loaded by `Backend.load_upstream_runtime`. It owns its preprocessing: normalization,
  image resizing and turning its outputs back into actions of the checkpoint's action space.
- execution horizon: the plan steps a client executes before it asks for the next plan
  (`policy.execution_horizon`, by default `policy.horizon`).
- committed prefix: in asynchronous execution the robot keeps executing the plan it last received
  while the next one is inferred; the steps of that plan which run during inference are the
  committed prefix the next plan must start with. Only models with a `prefix_limit` (XR1) take one.
"""
from __future__ import annotations

import copy
import functools
import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from robot_policy_suite.backends import get, resolve
from robot_policy_suite.client.images import distortion_mode
from robot_policy_suite.config import migrate, policy_name
from robot_policy_suite.data.actions import SCHEMA, dimensions
from robot_policy_suite.data.normalize import Normalizer
from robot_policy_suite.deployment import DEFAULT_MAX_JOINT_STEP
from robot_policy_suite.serve import acceleration
from robot_policy_suite.serve.acceleration import compile_mode
from robot_policy_suite.serve.layouts import Layout, check_joint_steps
from robot_policy_suite.training.checkpoints import COMPLETED, LATEST
from robot_policy_suite.training.resume import latest_checkpoint


class RequestError(ValueError):
    """An observation that does not match what the checkpoint expects.

    Transports report it as the client's error (`bad_request`) and every other exception as the
    server's (`internal`).
    """


def error_code(exc):
    """`bad_request` for a request the client must fix, `internal` for a failure of the server."""
    return "bad_request" if isinstance(exc, RequestError) else "internal"


def relocate_assets(cfg, relocate):
    """Point recorded asset paths (e.g. `policy.text_encoder`) at their copies on this machine.

    Only existing absolute-path entries can change, so model and data settings stay as trained.

    Args:
        cfg: Experiment configuration, modified in place and returned.
        relocate: Dotted configuration key -> new path.

    Raises:
        ValueError: If a key does not hold a recorded absolute path.
    """
    for key, value in relocate.items():
        *parents, leaf = key.split(".")
        node = cfg
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        current = node.get(leaf) if isinstance(node, dict) else None
        if not isinstance(current, str) or not current.startswith("/"):
            raise ValueError(f"relocate only replaces recorded absolute paths; {key} is {current!r}")
        node[leaf] = str(value)
    return cfg


def find_experiment_dir(checkpoint, experiment_dir=None):
    """Return the directory holding the run's experiment.json.

    Looks in the checkpoint itself, then `experiment_dir`, then the nearest parent of the
    checkpoint. RPS training-loop step directories hold their own copy; OpenPI, GR00T, WALL and
    XR1 keep it at the run (or train) root above their checkpoint directories.

    Raises:
        ValueError: If the checkpoint is an RPS training-loop directory without a completion marker.
        FileNotFoundError: If no experiment.json is found.
    """
    checkpoint = Path(checkpoint).resolve()
    if (checkpoint / "experiment.json").is_file():
        return checkpoint
    if experiment_dir:
        return Path(experiment_dir).resolve()
    for directory in checkpoint.parents:
        if (directory / "experiment.json").is_file():
            return directory
    if checkpoint.name.startswith("step_") or (checkpoint / LATEST).is_file() or any(checkpoint.glob("step_*")):
        raise incomplete_checkpoint(checkpoint)
    raise FileNotFoundError(f"No experiment.json at or above {checkpoint}; pass --experiment-dir")


def incomplete_checkpoint(checkpoint):
    """Return the error for a checkpoint without a completion marker, naming the newest completed one."""
    newest = latest_checkpoint(checkpoint, explicit_resume=True)
    hint = f" Newest completed checkpoint: {newest}." if newest else ""
    return ValueError(f"{checkpoint} has no {COMPLETED}. Pass a completed step_* directory as --checkpoint.{hint}")


def serving_sample(cfg, state, images, prompt):
    """Build the sample every runtime predicts from.

    The sample holds the measured model state [D], one RGB frame {camera: [H, W, 3]} per training
    camera at the model's input size, and the instruction. It carries a one-step observation
    history (`states` [1, D], frames [1, H, W, 3]), the layout the training dataset produces for
    `policy.n_obs_steps: 1`, and a zero `action` [horizon, action_dim] in place of recorded actions.
    """
    state = np.asarray(state, np.float32)
    action_dim, _ = dimensions(cfg["data"].get("action_schema", SCHEMA))
    return dict(state=state, states=state[None], images={camera: frame[None] for camera, frame in images.items()},
                prompt=prompt, action=np.zeros((cfg["policy"]["horizon"], action_dim), np.float32))


def parse_tool_rotation(value):
    """Return the client tool rotation T as a 3x3 matrix, from a nested list or a JSON string, or None."""
    if value is None:
        return None
    return np.asarray(json.loads(value) if isinstance(value, str) else value, np.float64)


def to_training_frame(measured, rotation):
    """Rotate measured client end-effector orientations into the training frame (R_train = R_client @ T^T)."""
    from scipy.spatial.transform import Rotation
    out = dict(measured)
    for side in ("left", "right"):
        key = f"{side}_ee_aa"
        if key in out:
            matrix = Rotation.from_rotvec(np.asarray(out[key], np.float64).reshape(3)).as_matrix() @ rotation.T
            out[key] = Rotation.from_matrix(matrix).as_rotvec().astype(np.float32)
    return out


def to_client_frame(plan, rotation):
    """Rotate planned training-frame orientations into the client frame (R_client = R_train @ T), in place."""
    from scipy.spatial.transform import Rotation
    for side in ("left", "right"):
        key = f"{side}_ee_aa"
        if key in plan:
            matrix = Rotation.from_rotvec(np.asarray(plan[key], np.float64).reshape(-1, 3)).as_matrix() @ rotation
            plan[key] = Rotation.from_matrix(matrix).as_rotvec().astype(np.float32)
    return plan


class LastPlan:
    """The plan one connection or session last received, kept as absolute targets.

    Keeping absolute targets lets the committed prefix be re-expressed against a newer observation.

    The client reports how many steps of that plan had run when it captured the new observation
    (`offset`) and how many more will run during inference (`length`); the model receives those
    steps, re-encoded relative to the new observation, as a fixed action prefix and generates only
    the rest of the plan. Targets are anchored at `Layout.anchor`: the measured state, or for
    `xr1_arms_delta14` the measured end-effector poses.
    """

    def __init__(self, layout, limit):
        self.layout, self.limit, self.targets = layout, limit, None

    def clear(self):
        self.targets = None

    def remember(self, anchor, actions):
        """Store `actions`, relative to `anchor`, as absolute targets."""
        self.targets = self.layout.decode(anchor, actions)

    def prefix(self, anchor, offset, length):
        """Actions for steps [offset, offset + length) of the remembered plan (at most `limit`), or None."""
        if self.targets is None:
            return None
        committed = self.targets[offset:offset + min(length, self.limit)]
        return self.layout.encode(anchor, committed) if len(committed) else None


@dataclass
class Inference:
    """What `Runtime.infer` returns for one observation."""
    actions: np.ndarray  # [H, D] model action rows in the checkpoint's action space
    targets: dict        # named absolute targets [H, width], in the client's frame
    state: np.ndarray    # the model state built from the measurements
    images: dict         # the RGB frames the model received, at its input size
    committed: int       # committed prefix steps the plan starts with
    inference_ms: float  # milliseconds spent in `infer` before recording


class Runtime:
    """A loaded checkpoint plus the serving options every transport applies.

    Args:
        checkpoint: A completed `step_*` directory of the RPS training loop, or a checkpoint of
            the method's upstream trainer.
        device: Torch device, e.g. "cuda:0".
        pretrained: OpenVLA only: location of the base weights on this machine.
        experiment_dir: Directory with the run's experiment.json, when it is not at or above the
            checkpoint.
        relocate: Configuration key -> path on this machine (`relocate_assets`).
        client_tool_rotation: T in R_client = R_train @ T, for a robot that reports end-effector
            orientations in another tool frame than the training data (positions are unaffected);
            None means the frames agree. A nested list or a JSON string.
        max_joint_step: Largest arm-joint motion per step of a joint-space plan, in rad
            (`layouts.check_joint_steps`).

    Raises:
        ValueError: If an option does not apply to the checkpoint, or the checkpoint is incomplete.
    """
    client_tool_rotation = None
    max_joint_step = DEFAULT_MAX_JOINT_STEP

    def __init__(self, checkpoint, device, pretrained=None, experiment_dir=None, relocate=None,
                 client_tool_rotation=None, max_joint_step=DEFAULT_MAX_JOINT_STEP):
        self.max_joint_step = float(max_joint_step)
        if not np.isfinite(self.max_joint_step) or self.max_joint_step <= 0:
            raise ValueError("--max-joint-step (server.max_joint_step) must be finite and positive")
        import torch
        # Every model call runs on this one thread: CUDA graphs (torch.compile in OpenPI's PyTorch
        # models) replay only on the thread that captured them, and serving threads vary per client.
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rps-model")
        self.checkpoint = Path(checkpoint).resolve()
        override = Path(experiment_dir).resolve() if experiment_dir else None
        experiment_dir = find_experiment_dir(self.checkpoint, override)
        cfg = migrate(json.loads((experiment_dir / "experiment.json").read_text()))
        name = policy_name(cfg)
        self.cfg = relocate_assets(copy.deepcopy(cfg), relocate or {})
        self.client_tool_rotation = parse_tool_rotation(client_tool_rotation)
        if self.client_tool_rotation is not None and not self.layout.end_effector:
            raise ValueError(f"client_tool_rotation rotates end-effector poses; {self.schema} is a joint space")
        backend = get(name)
        self.device = torch.device(device)
        # A completed RPS step directory uses the RPS runtime even when the method also loads its
        # upstream trainer's checkpoints (OpenPI) through an upstream runtime.
        rps_step = backend.load_runtime is not None and (self.checkpoint / COMPLETED).is_file()
        self.upstream_runtime = (bool(backend.load_upstream_runtime) and not rps_step
                                 and self.cfg["policy"].get("engine") != "rps")
        if pretrained is not None:
            if self.upstream_runtime or backend.load_runtime is None or self.cfg["policy"]["name"] != "openvla":
                raise ValueError("Remove --pretrained. It only relocates OpenVLA base weights for an RPS checkpoint.")
            self.cfg["policy"]["pretrained"] = pretrained
        self.compiled_methods = []
        with acceleration.track_compiled_methods(self.compiled_methods):
            if self.upstream_runtime:
                self.model = resolve(backend.load_upstream_runtime)(self.cfg, self.checkpoint, experiment_dir, device)
                self.normalizer = None  # The upstream runtime normalizes and restores actions itself.
            else:
                self.load_rps_runtime(backend)
        if self.cfg["policy"].get("n_obs_steps", 1) != 1:
            raise ValueError("rps serve gives the model one observation per request (policy.n_obs_steps: 1)")

    def load_rps_runtime(self, backend):
        """Load an RPS training-loop checkpoint: normalizer, model and collate function."""
        name = self.cfg["policy"]["name"]
        if backend.load_runtime is None:
            raise ValueError(f"{name} serves its upstream trainer's checkpoints only; {self.checkpoint} is not one")
        if not (self.checkpoint / COMPLETED).is_file():
            raise incomplete_checkpoint(self.checkpoint)
        self.normalizer = Normalizer(self.checkpoint / "normalize.json")
        self.model, self.collate = resolve(backend.load_runtime)(self.cfg, self.normalizer, self.checkpoint)
        self.model.to(self.device).eval()
        mode = compile_mode(self.device)
        if mode and hasattr(self.model, "compile_for_serving"):
            self.model.compile_for_serving(mode)

    @property
    def schema(self):
        """The checkpoint's action space (`data.action_schema`)."""
        return self.cfg["data"].get("action_schema", SCHEMA)

    @functools.cached_property
    def layout(self):
        """The `Layout` of the checkpoint's action space."""
        return Layout(self.schema)

    @property
    def image_size(self):
        """(height, width) of the frames the model takes.

        An upstream runtime that resizes recorded frames itself (XR1) declares `input_image_size`;
        the others take `data.image_size`.
        """
        return tuple(getattr(self.model, "input_image_size", None) or self.cfg["data"]["image_size"])

    @property
    def execution_horizon(self):
        """Plan steps a client executes before it asks for the next plan (default `policy.horizon`)."""
        return int(self.cfg["policy"].get("execution_horizon", self.cfg["policy"]["horizon"]))

    def banner(self, transport, address):
        """Return the summary a server prints once it listens on `address`."""
        cfg = self.cfg
        lines = [f"Serving {cfg['policy']['name']} ({self.schema}, {self.layout.convention}) over {transport} at "
                 f"{address}; task={cfg['task']}", f"Checkpoint: {self.checkpoint}", f"Prompt: {cfg['prompt']}"]
        data = cfg["data"]
        lines.append(f"Expected client control rate {data.get('fps', 30)} Hz and camera rectification "
                     f"{distortion_mode(data.get('client_distortion_mode', 'none'))}")
        if self.client_tool_rotation is not None:
            lines.append(f"Client end-effector rotations: R_client = R_train @ T, T = {self.client_tool_rotation.tolist()}")
        if self.layout.kind == "joint":
            lines.append(f"Joint plans moving an arm joint more than {self.max_joint_step} rad per step are rejected")
        return "\n".join(lines)

    def warm_up(self, calls=3):
        """Compile the model and capture CUDA graphs on the model thread before serving.

        An upstream runtime with its own warm-up (XR1) runs it with the experiment's prompt. Any
        other model on a GPU predicts `calls` times from a neutral observation (`warm_up_sample`),
        which compiles torch.compile and JAX functions and records CUDA graphs. If a compiled model
        fails there, the methods wrapped by `acceleration.compile_method` are restored and the
        calls retried eagerly. CUDA graphs belong to the thread that captured them, so the warm-up
        runs on the thread that runs every later prediction.

        Returns:
            The seconds taken, or None when there is nothing to warm up (a model without its own
            warm-up on a non-CUDA device).
        """
        own = getattr(self.model, "warm_up", None) if self.upstream_runtime else None
        if own is None and self.device.type != "cuda":
            return None
        started = time.monotonic()
        if own is not None:
            seconds = self.worker.submit(own, self.cfg["prompt"]).result()
        else:
            sample = self.warm_up_sample()
            try:
                for _ in range(calls):
                    self.predict(sample)
            except Exception as exc:  # noqa: BLE001 - a compiler failure must not keep the server down
                if not self.compiled_methods:
                    raise
                restored = self.worker.submit(acceleration.restore, self.compiled_methods).result()
                print(f"Compiled warm-up failed ({type(exc).__name__}: {str(exc)[:300]}); "
                      f"serving {restored} compiled method(s) eagerly", flush=True)
                for _ in range(calls):
                    self.predict(sample)
            seconds = time.monotonic() - started
        gc.collect()
        gc.freeze()  # Later graph captures run the collector; exempt the loaded model's objects from it.
        return seconds

    def warm_up_sample(self):
        """Build a neutral sample: mid-grey frames, the layout's neutral measurement
        (`Layout.neutral`) and the experiment's prompt."""
        state = self.layout.model_state(self.layout.neutral())
        images = {camera: np.full((*self.image_size, 3), 128, np.uint8) for camera in self.cfg["data"]["cameras"]}
        return self.sample(state, images, self.cfg["prompt"])

    @property
    def prefix_limit(self):
        """Longest committed prefix (in steps) the model conditions on; 0 serves synchronous clients only."""
        return int(getattr(self.model, "prefix_limit", 0)) if self.upstream_runtime else 0

    def last_plan(self):
        """Return a new per-connection `LastPlan` for asynchronous clients, or None when the model
        takes no committed prefix."""
        return LastPlan(self.layout, self.prefix_limit) if self.prefix_limit else None

    def sample(self, state, images, prompt):
        """Build the model sample for one observation (`serving_sample`)."""
        return serving_sample(self.cfg, state, images, prompt)

    def predict(self, sample, prefix=None):
        """Return the model's action rows [H, D] for one prepared sample.

        `prefix` holds committed actions [L, D] the plan must start with (`LastPlan.prefix`).
        Requests from any thread run one at a time on the runtime's model thread.
        """
        return self.worker.submit(self._predict, sample, prefix).result()

    def _predict(self, sample, prefix=None):
        if self.upstream_runtime:
            if prefix is not None:
                return self.model.predict_sample(sample, prefix=prefix)
            return self.model.predict_sample(sample)
        import torch

        from robot_policy_suite.training.loop import device_batch
        batch = device_batch(self.collate([sample]), self.device)
        with torch.inference_mode():
            output = self.model.predict(batch)
        output = output[0].float().cpu().numpy()
        return self.normalizer.transform(output, "action", inverse=True)

    def model_frames(self, images):
        """Return the frames of the training cameras, resized to the model's input size.

        Raises:
            RequestError: If a camera is missing or a frame is not RGB uint8 [H, W, 3].
        """
        cameras = list(self.cfg["data"]["cameras"])
        missing = [camera for camera in cameras if camera not in images]
        if missing:
            raise RequestError(f"Missing camera {', '.join(missing)}; this checkpoint takes {', '.join(cameras)}")
        frames = {}
        for camera in cameras:
            image = np.asarray(images[camera])
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise RequestError(f"Camera {camera}: expected an RGB uint8 [H, W, 3] image, "
                                   f"got {image.dtype} {list(image.shape)}")
            if image.shape[:2] != self.image_size:
                image = cv2.resize(image, self.image_size[::-1])
            frames[camera] = image
        return frames

    def plan_targets(self, actions, measured, state):
        """Decode action rows into named targets and, for joint spaces, apply the joint step limit."""
        targets = self.layout.plan(actions, measured, state)
        if self.layout.kind == "joint":
            check_joint_steps(state, targets, self.max_joint_step)
        return targets

    def infer(self, measured, images, prompt, *, plan=None, committed=None, rows=None,
              recorder=None, step=None, request_id=None):
        """Turn one observation into the checkpoint's plan as named absolute targets.

        Args:
            measured: State name (`layout.state`) -> array; other entries are ignored.
            images: Training camera name -> RGB uint8 frame of any size.
            prompt: Language instruction.
            plan: The connection's `last_plan()`, or None for a synchronous client.
            committed: (offset, length) of the committed prefix of `plan` to start with, or None.
            rows: Number of plan rows to return; None uses the execution horizon.
            recorder: Optional `Recorder` that saves the model inputs.
            step: Client step number, recorded with the inputs.
            request_id: Request id, recorded with the inputs.

        Returns:
            An `Inference`.

        Raises:
            RequestError: If the observation does not match the checkpoint, or a committed prefix
                is requested from a model that takes none.
            JointStepLimitExceeded: If a joint-space plan exceeds the joint step limit.
        """
        started = time.monotonic()
        if committed is not None and committed[1] > 0 and plan is None:
            raise RequestError(f"{self.cfg['policy']['name']} takes no committed action prefix; "
                               "request plans synchronously")
        frames = self.model_frames(images)
        if self.client_tool_rotation is not None:
            measured = to_training_frame(measured, self.client_tool_rotation)
        state = self.layout.model_state(measured)
        prefix = anchor = None
        if plan is not None:
            anchor = self.layout.anchor(measured, state)
            if committed is not None and committed[1] > 0:
                prefix = plan.prefix(anchor, *committed)
        actions = np.asarray(self.predict(self.sample(state, frames, prompt), prefix), np.float32)
        actions = actions[:self.execution_horizon if rows is None else rows]
        committed_steps = 0 if prefix is None else min(len(prefix), len(actions))
        if committed_steps:
            # Return the committed rows exactly as given: the model's normalization round trip can
            # perturb the conditioned prefix.
            actions = actions.copy()
            actions[:committed_steps] = prefix[:committed_steps]
        targets = self.plan_targets(actions, measured, state)
        if self.client_tool_rotation is not None:
            targets = to_client_frame(targets, self.client_tool_rotation)
        inference_ms = (time.monotonic() - started) * 1000
        if recorder is not None:
            recorder.write(frames, state, actions, inference_ms, step=step, request_id=request_id,
                           task=self.cfg["task"], prompt=prompt, prefix=prefix)
        result = Inference(actions, targets, state, frames, committed_steps, inference_ms)
        if plan is not None:
            plan.remember(anchor, actions)
        return result
