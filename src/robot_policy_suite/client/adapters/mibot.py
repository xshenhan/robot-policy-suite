"""Adapter between a dual-arm controller's camera frames and status and the ZMQ controller SDK.

`build_observation` turns the controller's frames and measured status into an SDK observation,
and `MibotPolicy` returns complete plans to a controller that keeps its own scheduler, action
queue and hardware execution. This module imports nothing from the controller's own code.
"""
import logging
import time

import numpy as np

from robot_policy_suite.client import RemotePolicy
from robot_policy_suite.client.conventions import EEF, EEF_COMPONENTS, SIDES
from robot_policy_suite.client.images import distortion_mode as rectification
from robot_policy_suite.client.images import raw_rgb

log = logging.getLogger(__name__)

CAMERAS = ("ego", "wrist_left", "wrist_right")  # Training camera names, in the controller's camera order.
# Measured values read from the status: the end-effector state, and the arm joints that the
# controller's scheduler expects back in every plan.
WIDTHS = {**EEF_COMPONENTS, **{f"{side}_arm_joint": 6 for side in SIDES}}


def measured_values(name, value, width):
    """Return `value` as a flat float32 array of `width` values.

    Raises:
        ValueError: If the size differs from `width` or a value is not finite.
    """
    value = np.asarray(value, np.float32).reshape(-1)
    if value.size != width or not np.isfinite(value).all():
        raise ValueError(f"Expected {width} finite measured values for {name}")
    return value


def prepare_proprio(status):
    """Select the measured state from a controller status dict.

    Command fields, mux strings and other body state are dropped; the lift position (`waist_pos`)
    is kept when the status reports it.
    """
    result = {}
    for name, width in WIDTHS.items():
        result[name] = measured_values(name, status[name], width).copy()
    if status.get("waist_pos") is not None:
        result["waist_pos"] = measured_values("waist_pos", status["waist_pos"], 1).copy()
    return result


def build_observation(step, frames, status, prompt, task, camera_ids, processors,
                      channel="RGB", distortion_mode="none"):
    """Build an SDK observation from the controller's camera frames and status.

    Args:
        step: Observation sequence number.
        frames: Camera frames, indexed by the controller's camera ids.
        status: Measured status dict (see `prepare_proprio`).
        prompt: Language instruction.
        task: Task name.
        camera_ids: Controller camera ids, in `CAMERAS` order.
        processors: One rectification processor (or None) per camera, in `CAMERAS` order.
        channel: Color order of `frames`, "RGB" or "BGR".
        distortion_mode: A name of `client.images.DISTORTION_MODES` or its integer code.

    Returns:
        An observation for `RemotePolicy.predict` in the end-effector convention.
    """
    return dict(sequence=int(step), task=task, prompt=prompt, convention=EEF,
                distortion_mode=rectification(distortion_mode), state=prepare_proprio(status),
                images={name: raw_rgb(frames[source], processor, channel)
                        for name, source, processor in zip(CAMERAS, camera_ids, processors, strict=True)})


class MibotPolicy:
    """Policy callable that returns complete plans to a controller with its own scheduler.

    The controller queues and executes actions itself, so this class calls `RemotePolicy.predict`
    and never the SDK scheduler (`RemotePolicy.step`).

    Args:
        host: Address of `rps serve`.
        port: Port of `rps serve`.
        timeout_s: Seconds to wait for each reply; None uses the SDK default.
        execution_horizon: Steps of each plan the controller executes; None uses the checkpoint's.
        control_hz: Control rate in Hz; accepted for interface compatibility and not used.
    """

    def __init__(self, host, port, *, timeout_s=None, execution_horizon=None, control_hz=30):
        options = {} if timeout_s is None else dict(timeout_s=timeout_s)
        self.remote = RemotePolicy(f"tcp://{host}:{port}", **options)
        self.execution_horizon = execution_horizon
        self.spec = None
        self._logged_missing_lift = False
        self.last_timing = {}

    def __call__(self, observation):
        """Return the plan for `observation`: named targets, each [n, width], n <= the execution horizon."""
        started = time.monotonic()
        if self.spec is None:
            self.spec = self.remote.describe()
        state = observation["state"]
        model_observation = observation
        # A checkpoint that reads the lift position gets zero when the status reports none.
        if "waist_pos" in self.spec["observation"]["state"] and "waist_pos" not in state:
            if not self._logged_missing_lift:
                log.info("MiBot reports no lift position. Sending zero waist_pos to the checkpoint.")
                self._logged_missing_lift = True
            model_observation = {**observation, "state": {**state, "waist_pos": np.zeros(1, np.float32)}}
        chunk = self.remote.predict(model_observation)
        n = min(chunk.horizon, self.execution_horizon or self.spec["action"]["execution_horizon"])
        plan = {name: value[:n].copy() for name, value in chunk.actions.items()}
        # The controller's scheduler expects arm joints, lift and a base velocity in every plan.
        # End-effector models drive the arms only, so joints and lift hold their measured values
        # and the base stays still.
        for side in SIDES:
            plan[f"{side}_arm_joint"] = np.repeat(observation["state"][f"{side}_arm_joint"][None], n, axis=0)
        if "waist_pos" in observation["state"]:
            plan["waist_pos"] = np.repeat(observation["state"]["waist_pos"][None], n, axis=0)
        plan["base_vel"] = np.zeros((n, 3), np.float32)
        self.last_timing = {"client_call_ms": (time.monotonic() - started) * 1000}
        return plan

    def reset(self):
        """Start a new session; the next call fetches the server's description again."""
        self.remote.reset()
        self.spec = None
        self._logged_missing_lift = False

    def close(self):
        self.remote.close()
