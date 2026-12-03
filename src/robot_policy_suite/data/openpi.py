"""OpenPI adapters for RPS data: the robot input transform, the training dataset and its statistics.

OpenPI reads the cameras `ego`, `wrist_left` and `wrist_right` (`IMAGE_KEYS`). Every action
space is supported:

- `ee6d20_anchor` and `xr1_arms_delta14` (OpenPI JAX): a manifest of `[N, 112]` XR1-layout
  arrays (`xr1.STATE`, `xr1.MEASURED_POSE`, `xr1.COMMANDED_POSE`); `ee6d20_anchor` uses
  only the pose slots. For OpenPI PyTorch, `ee6d20_anchor` can also come from the canonical
  LeRobot export.
- The joint/end-effector action spaces: a manifest of `[N, 68]` arrays (`data.spaces`).

Chunks that run past the end of an episode repeat its last target, unmasked, as LeRobot does
(tail policy `repeat`). The XR1 state keeps only its `xr1.LIVE_STATE_DIM` live slots.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robot_policy_suite.data import actions as ee6d20
from robot_policy_suite.data import geometry, spaces, xr1
from robot_policy_suite.data.actions import SCHEMA

# RPS camera name -> OpenPI image key.
IMAGE_KEYS = {"ego": "base_0_rgb", "wrist_left": "left_wrist_0_rgb", "wrist_right": "right_wrist_0_rgb"}
CAMERAS = tuple(IMAGE_KEYS)


def relative_actions(actions, state):
    """Convert absolute ee20 targets to `ee6d20_anchor` actions relative to `state`.

    Args:
        actions: Absolute targets `[..., H, 20]` or `[..., 20]`.
        state: Measured ee20 state `[..., 20]` at the anchor frame.

    Raises:
        ValueError: If either array is not 20D.
    """
    actions = np.asarray(actions, dtype=np.float32)
    state = np.asarray(state, dtype=np.float32)
    if actions.shape[-1] != 20 or state.shape[-1] != 20:
        raise ValueError("OpenPI RPS adapter expects canonical 20D vectors")
    return ee6d20.anchor_relative(actions, state[..., None, :] if actions.ndim == state.ndim + 1 else state)


ee20 = geometry.ee20_from_poses  # XR1 pose rows [..., 26] -> ee20 vectors [..., 20]


def xr1_state(state):
    """Return the `xr1.LIVE_STATE_DIM` live slots of an XR1 state.

    Accepts XR1's full 60D state, whose remaining slots are zero padding, or its live part.

    Raises:
        ValueError: For any other width.
    """
    state = np.asarray(state, np.float32)
    if state.shape[-1] == xr1.STATE_DIM:
        state = state[..., :xr1.LIVE_STATE_DIM]
    if state.shape[-1] != xr1.LIVE_STATE_DIM:
        raise ValueError(f"XR1 OpenPI state expects {xr1.STATE_DIM}D XR1 or {xr1.LIVE_STATE_DIM}D live joints")
    return state


@dataclass(frozen=True)
class Inputs:
    """OpenPI input transform: map RPS cameras, state and actions to OpenPI's inputs.

    Attributes:
        cameras: RPS camera names; must be exactly those of `IMAGE_KEYS`.
        schema: The action space of the data.
    """

    cameras: tuple[str, ...] = CAMERAS
    schema: str = SCHEMA

    def __call__(self, data):
        """Convert one sample into OpenPI's `state`, `image`, `image_mask`, `prompt` and `actions`.

        Float images in [0, 1] become uint8 and channel-first images become channel-last.
        `ee6d20_anchor` actions arrive as absolute targets and are made anchor-relative here;
        other action spaces arrive already encoded.
        """
        state = np.asarray(data["observation.state"], dtype=np.float32)
        images = {}
        if set(self.cameras) != set(IMAGE_KEYS):
            raise ValueError(f"OpenPI reads the cameras {', '.join(CAMERAS)}; data.cameras is {list(self.cameras)}")
        for camera in self.cameras:
            key = IMAGE_KEYS[camera]
            image = np.asarray(data[f"observation.images.{camera}"])
            if np.issubdtype(image.dtype, np.floating):
                image = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
            if image.shape[0] == 3:
                image = image.transpose(1, 2, 0)
            images[key] = image
        if len(images) != 3:
            raise ValueError(f"OpenPI reads the cameras {', '.join(CAMERAS)} once each; data.cameras is "
                             f"{list(self.cameras)}")
        if self.schema == xr1.SCHEMA:
            state = xr1_state(state)
        elif self.schema != SCHEMA and not spaces.is_space(self.schema):
            raise ValueError(f"Unsupported OpenPI action schema: {self.schema}")
        result = dict(state=state, image=images, image_mask={k: np.True_ for k in images}, prompt=data["prompt"])
        if "action" in data:
            # XR1 chunks are already local deltas from the anchor and the joint/end-effector spaces
            # are already encoded by `spaces.sample`; `ee6d20_anchor` chunks are absolute targets.
            result["actions"] = (np.asarray(data["action"], np.float32)
                                 if self.schema == xr1.SCHEMA or spaces.is_space(self.schema)
                                 else relative_actions(data["action"], state))
        return result


class OpenPIDataset:
    """Every frame of a prepared manifest as an OpenPI sample (see the module docstring for layouts).

    Both `[N, 112]` layouts share frame and video indexing. For `ee6d20_anchor`, state and
    targets come from the end-effector pose slots.

    Args:
        manifest: Path of the prepared `manifest.json`.
        schema: The action space.
        horizon: Action chunk length H.
        image_size: Image size (height, width).
    """

    def __init__(self, manifest, schema, horizon, image_size=(224, 224)):
        from robot_policy_suite.data.dataset import RobotDataset
        self.source = RobotDataset(manifest, horizon, image_size)
        self.schema, self.horizon = schema, horizon

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        index = int(index)
        if self.schema == xr1.SCHEMA or spaces.is_space(self.schema):
            raw = self.source.raw(index)  # OpenPI uses no loss mask: tail targets repeat unmasked (`repeat`).
            state, action = raw["state"], raw["action"]
        else:
            row, anchor = self.source.locate(index)
            array = self.source.compiled_array(row)
            targets, _ = ee6d20.target_frames(anchor, self.horizon, len(array))
            state, action = ee20(array[anchor, xr1.MEASURED_POSE]), ee20(array[targets, xr1.COMMANDED_POSE])
            raw = dict(prompt=row.get("prompt", self.source.manifest["prompt"]),
                       images={camera: [self.source.read_image(row, camera, anchor)] for camera in self.source.cameras})
        sample = {"observation.state": np.array(state, np.float32), "action": np.array(action, np.float32),
                  "prompt": raw["prompt"]}
        for camera, frames in raw["images"].items():
            sample[f"observation.images.{camera}"] = frames[-1]
        return sample


def chunk_statistics(array, schema, horizon):
    """Yield, per horizon offset, the states and actions at that offset over every anchor of one episode.

    Targets past the episode end repeat the last frame, as in training.

    Args:
        array: A manifest's compiled episode array, `[N, 68]` (joint/end-effector spaces) or
            `[N, 112]` (`ee6d20_anchor`, `xr1_arms_delta14`).
        schema: The action space.
        horizon: Action chunk length H.

    Yields:
        `(states [N, S], actions [N, A])` for offsets 0 to H - 1.
    """
    n = len(array)
    anchors = np.arange(n)
    if spaces.is_space(schema):
        kind, mode = spaces.parse(schema)
        columns = spaces.columns(schema)
        state = array[:, spaces.MEASURED][:, columns]
        targets = array[:, spaces.COMMANDED][:, columns]
        for offset in range(horizon):
            reference = targets[np.minimum(anchors + offset - 1, n - 1)] if mode == "delta" and offset else state
            yield state, spaces.encode_targets(kind, mode, reference, targets[np.minimum(anchors + offset, n - 1)])
        return
    if schema == xr1.SCHEMA:
        state = xr1_state(array[:, xr1.STATE])
        for offset in range(horizon):
            targets = array[np.minimum(anchors + offset, n - 1), xr1.COMMANDED_POSE]
            yield state, xr1.encode(array[:, xr1.MEASURED_POSE], targets[:, None])[:, 0]
    else:
        state = ee20(array[:, xr1.MEASURED_POSE])
        targets = ee20(array[:, xr1.COMMANDED_POSE])
        for offset in range(horizon):
            yield state, relative_actions(targets[np.minimum(anchors + offset, n - 1)], state)
