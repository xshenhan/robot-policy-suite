"""Drive a dual-arm Cartesian controller with an RPS end-effector checkpoint through the ZMQ SDK.

Many controller loops call a policy object once per tick with a dictionary of measurements and
camera frames, and expect a per-arm Cartesian target back. `CartesianPolicy` is such an object:

    obs    = {"left_arm_pos": xyz, "left_arm_quat": xyzw, "left_gripper_pos": g, ...,
              "<camera key>": HxWx3 uint8 frame, ...}
    action = {"left_arm": {"arm_pos": xyz, "arm_quat": xyzw, "gripper_pos": g}, "right_arm": {...}}

Copy this file into your controller and adapt `measured` and `command` to its keys. The mapping
converts between your controller's frames and the training data's with a measured calibration
(calibration.example.yaml); it does not make a checkpoint trained on one robot control another.

    from rps_policy import CartesianPolicy
    policy = CartesianPolicy("tcp://POLICY_SERVER_IP:7009", "my_task", "put the object into the box",
                             "calibration.yaml", {"ego": "base_image", "wrist_left": "left_image",
                                                  "wrist_right": "right_image"}, control_hz=30)
    policy.reset()                  # At every episode start, pause or takeover.
    action = policy.step(obs)       # Once per controller tick; the SDK buffers each chunk.
"""
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from robot_policy_suite.client import RemotePolicy
from robot_policy_suite.client.conventions import EEF
from robot_policy_suite.client.images import distortion_mode, raw_rgb

SIDES = ("left", "right")
# The state fields of the end-effector convention, per arm.
STATE_FIELDS = {side: tuple(f"{side}_{field}" for field in ("ee_pos", "ee_aa", "gripper_pos")) for side in SIDES}


def pose(position, quaternion):
    """Return the 4x4 transform of a position and an XYZW quaternion."""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    matrix[:3, 3] = position
    return matrix


class CartesianPolicy:
    """A `reset()` / `step(obs)` policy for a controller loop that owns hardware execution.

    Run the controller in dual-arm Cartesian mode with feedforward disabled, at the checkpoint's
    control frequency. `calibration` (a dict or a YAML path) holds per arm:

    - `world_to_arm_base`: 4x4 transform from the controller's world frame to the training data's
      arm-base frame;
    - `policy_tool_to_controller_tool`: 4x4 transform from the training data's tool frame to
      the controller's;
    - `gripper_scale`, `gripper_offset`: training gripper = controller gripper * scale + offset.
    """

    def __init__(self, endpoint, task, prompt, calibration, camera_map, *, control_hz=30,
                 distortion="none", frame_channel="RGB", execution_horizon=None):
        """Connect to the policy server and load the calibration.

        Args:
            endpoint: ZMQ endpoint of `rps serve --transport zmq`, such as `tcp://HOST:7009`.
            task: Task name sent with every observation.
            prompt: Language instruction sent with every observation.
            calibration: Calibration dict, or the path of a YAML file holding it.
            camera_map: Training camera name -> key of that camera's frame in `obs`.
            control_hz: The controller's tick rate, for reference only; it must equal the checkpoint's
                control frequency.
            distortion: Rectification of the camera frames, a name or code that
                `robot_policy_suite.client.images.distortion_mode` accepts.
            frame_channel: Channel order of the frames in `obs`, `RGB` or `BGR`.
            execution_horizon: Targets of each chunk to execute before requesting the next; None uses
                the checkpoint's.
        """
        if isinstance(calibration, (str, Path)):
            calibration = yaml.safe_load(Path(calibration).read_text())
        self.remote = RemotePolicy(endpoint, execution_horizon=execution_horizon)
        self.task, self.prompt = task, prompt
        self.distortion, self.frame_channel = distortion_mode(distortion), frame_channel
        self.camera_map = camera_map  # Training camera name -> key of the frame in `obs`.
        self.calibration = {}
        for side in SIDES:
            entry = calibration[side]
            scale, offset = float(entry["gripper_scale"]), float(entry["gripper_offset"])
            self.calibration[side] = (np.asarray(entry["world_to_arm_base"], np.float64),
                                      np.asarray(entry["policy_tool_to_controller_tool"], np.float64),
                                      scale, offset)
        self.sequence = 0

    def measured(self, obs):
        """Convert controller measurements to the training frames: arm-base pose (rotation vector) and gripper."""
        state = {}
        for side, (world, tool, scale, offset) in self.calibration.items():
            position, rotation, gripper_pos = STATE_FIELDS[side]
            # T_base_policy_tool = T_base_world @ T_world_controller_tool @ T_controller_tool_policy_tool.
            matrix = world @ pose(obs[f"{side}_arm_pos"], obs[f"{side}_arm_quat"]) @ tool
            state[position] = matrix[:3, 3].astype(np.float32)
            state[rotation] = Rotation.from_matrix(matrix[:3, :3]).as_rotvec().astype(np.float32)
            gripper = float(np.asarray(obs[f"{side}_gripper_pos"]).item())
            state[gripper_pos] = np.asarray([gripper * scale + offset], np.float32)
        return state

    def command(self, target):
        """Convert one absolute target in the training frames to the controller's Cartesian action."""
        action = {}
        for side, (world, tool, scale, offset) in self.calibration.items():
            trained = pose(target[f"{side}_ee_pos"], Rotation.from_rotvec(target[f"{side}_ee_aa"]).as_quat())
            matrix = np.linalg.inv(world) @ trained @ np.linalg.inv(tool)
            action[f"{side}_arm"] = dict(arm_pos=matrix[:3, 3], arm_quat=Rotation.from_matrix(matrix[:3, :3]).as_quat(),
                                         gripper_pos=(float(target[f"{side}_gripper_pos"].item()) - offset) / scale)
        return action

    def reset(self):
        """Start a new session: drop queued actions and restart the observation sequence."""
        self.remote.reset()
        self.sequence = 0

    def step(self, obs):
        """Send one tick's observation and return the next Cartesian action for both arms."""
        self.sequence += 1
        observation = dict(sequence=self.sequence, task=self.task, prompt=self.prompt, convention=EEF,
                           distortion_mode=self.distortion, state=self.measured(obs),
                           images={name: raw_rgb(obs[key], channel=self.frame_channel)
                                   for name, key in self.camera_map.items()})
        return self.command(self.remote.step(observation))

    def close(self):
        """Close the connection to the policy server."""
        self.remote.close()
