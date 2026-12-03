"""Training dataset of the RPS training loop: one sample per anchor frame of a prepared manifest.

A sample holds the state at the anchor, the action chunk in the manifest's action space, the
episode instruction and, with `images`, one RGB frame per camera at `image_size`. Anchors
follow the tail policy (`data.tail_policy`, `actions.TAIL_POLICIES`): `xr1_arms_delta14` and
the joint/end-effector action spaces always anchor every frame and mask targets past the
episode end (`action_mask`); `ee6d20_anchor` anchors only complete windows unless
`tail_policy: masked_repeat`.
"""
from __future__ import annotations

import json
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from robot_policy_suite.data import actions, spaces, xr1
from robot_policy_suite.data.actions import SCHEMA, chunk, vector
from robot_policy_suite.data.manifest import read_json, xr1_episode


class FrameReader:
    """Read resized RGB frames from the frame cache, if one is set, or from a pool of open videos.

    Args:
        image_size: Output size (height, width).
        cache_root: Root of a `frame_cache` for this size, or None.
        manifest: Path of the manifest being read (not used for reading frames).
    """

    def __init__(self, image_size, cache_root, manifest):
        from robot_policy_suite.data.frame_cache import FrameCache

        self.image_size = tuple(image_size)
        self.cache = FrameCache(cache_root, self.image_size) if cache_root else None
        self._videos = OrderedDict()
        cv2.setNumThreads(1)  # one decoding thread per process; data loader workers supply the parallelism

    def read_image(self, ep, camera, index):
        """Return frame `index` of an episode's `camera` as uint8 RGB `[H, W, 3]`.

        Args:
            ep: Episode (or manifest row) whose `observations[camera]` lists video segments.
            camera: Camera name.
            index: Frame index within the episode.

        Raises:
            OSError: If the frame cannot be decoded.
            ValueError: If the segment requests `crop_bbox`.
            IndexError: If `index` lies outside the camera's segments.
        """
        offset = index
        for segment in ep["observations"][camera]:
            start, end = int(segment.get("start", 0)), int(segment["end"])
            count = end - start
            if offset < count:
                path = segment["path"]
                cache = self.cache
                if cache is not None and segment.get("crop_bbox") is None:
                    frame = cache.frame(path, start + offset)
                    if frame is not None:
                        return frame
                if path not in self._videos:
                    if hasattr(cv2, "CAP_PROP_N_THREADS"):
                        self._videos[path] = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
                    else:
                        self._videos[path] = cv2.VideoCapture(path)
                    while len(self._videos) > 12:  # bound open decoders, least recently used first
                        _, video = self._videos.popitem(last=False)
                        video.release()
                video = self._videos[path]
                self._videos.move_to_end(path)
                frame = start + offset
                if video.get(cv2.CAP_PROP_POS_FRAMES) != frame:  # seek only when not reading sequentially
                    video.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = video.read()
                if not ok:
                    raise OSError(f"Cannot decode frame {frame} for camera {camera!r} in {path} "
                                  f"(segment [{start}, {end})); check the video and annotation endpoints")
                if segment.get("crop_bbox") is not None:
                    raise ValueError("crop_bbox is not supported; crop the videos when converting the episodes")
                # Frames are used as recorded: fisheye views are rectified when converting, not here.
                return cv2.cvtColor(cv2.resize(image, self.image_size[::-1]), cv2.COLOR_BGR2RGB)
            offset -= count
        raise IndexError(f"Camera frame outside episode: {index}")


class RobotDataset:
    """Map-style dataset over the anchors of every episode of a prepared manifest.

    Indices enumerate the anchors episode by episode; no action chunk crosses an episode end.
    Episodes too short for any anchor are skipped.

    Args:
        manifest: Path of the prepared `manifest.json`.
        horizon: Action chunk length H.
        image_size: Image size (height, width).
        n_obs_steps: Observation frames per sample, ending at the anchor (earlier frames clamp to 0).

    Raises:
        ValueError: If no episode has a valid anchor.
    """

    def __init__(self, manifest: str | Path, horizon: int, image_size=(224, 224), n_obs_steps=1):
        self.path = Path(manifest)
        self.manifest = json.loads(self.path.read_text())
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.image_size = tuple(image_size)
        self.schema = self.manifest.get("action_schema", SCHEMA)
        self.xr1 = self.schema == xr1.SCHEMA
        self.space = spaces.is_space(self.schema)
        self.tail_policy = ("masked_repeat" if self.xr1 or self.space
                            else actions.tail_policy(self.manifest.get("selection", {})))
        every_anchor = self.tail_policy == "masked_repeat"  # every frame, not only complete windows
        self.rows = [r for r in self.manifest["episodes"] if r["num_frames"] >= (1 if every_anchor else horizon)]
        self.ends = np.cumsum([r["num_frames"] if every_anchor else r["num_frames"] - horizon + 1
                               for r in self.rows]).tolist()
        if not self.ends:
            raise ValueError(f"No complete {horizon}-frame action windows in {manifest}; episodes are shorter "
                             "than policy.horizon (data.tail_policy: masked_repeat also trains shorter ones)")
        self.cameras = self.manifest["cameras"]
        self._json_cache = OrderedDict()
        self.frame_cache_root = self.manifest.get("selection", {}).get("frame_cache")
        self.frame_reader = FrameReader(self.image_size, self.frame_cache_root, self.path)
        self._arrays = OrderedDict()

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        """Return the manifest row and anchor frame of dataset index `index`."""
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = bisect_right(self.ends, index)
        return self.rows[row], index - (self.ends[row - 1] if row else 0)

    def episode(self, row):
        """Return the parsed episode JSON of a manifest row (a few recent episodes are cached)."""
        path = row["path"]
        if path not in self._json_cache:
            episode = read_json(path)
            if getattr(self, "xr1", False):
                episode = xr1_episode(episode, path)
            self._json_cache[path] = episode
            while len(self._json_cache) > 4:
                self._json_cache.popitem(last=False)
        self._json_cache.move_to_end(path)
        return self._json_cache[path]

    def read_image(self, ep, camera, index):
        """Return frame `index` of `camera` as uint8 RGB `[H, W, 3]` (`FrameReader.read_image`)."""
        return self.frame_reader.read_image(ep, camera, index)

    def compiled_array(self, row):
        """Return the memory-mapped compiled array of a manifest row.

        Raises:
            ValueError: If the manifest was prepared without compiled arrays.
        """
        path = row.get("array_path")
        if not path:
            raise ValueError(f"Missing compiled array for {row['path']}; rerun rps prepare")
        if path not in self._arrays:
            self._arrays[path] = np.load(path, mmap_mode="r", allow_pickle=False)
            while len(self._arrays) > 64:
                self._arrays.popitem(last=False)
        self._arrays.move_to_end(path)
        return self._arrays[path]

    def raw(self, index, images=True):
        """Return the sample at `index` as NumPy arrays.

        Args:
            index: Dataset index.
            images: Also decode camera frames; statistics pass False to skip video.

        Returns:
            A dict with `state`, `action` `[H, A]`, `prompt`, `anchor` and `path`;
            `action_mask` `[H, A]` when tail targets are masked; and, with `images`,
            `images` (camera -> `[n_obs_steps, H, W, 3]` uint8 RGB) and `states`
            (`[n_obs_steps, S]`).
        """
        row, anchor = self.locate(index)
        if row.get("array_path"):
            arrays = self.compiled_array(row)
            times = [max(0, anchor - self.n_obs_steps + 1 + i) for i in range(self.n_obs_steps)]
            if self.space:
                state, action, action_mask = spaces.sample(arrays, anchor, self.horizon, self.schema)
                states = np.stack([spaces.state_at(arrays, t, self.schema) for t in times])
            elif self.xr1:
                state, action, action_mask = xr1.sample(arrays, anchor, self.horizon)
                states = np.stack([arrays[t, xr1.STATE] for t in times])
            else:  # ee6d20_anchor: [2, N, 20]
                state = np.array(arrays[actions.MEASURED, anchor], copy=True)
                frames, _ = actions.target_frames(anchor, self.horizon, row["num_frames"])
                action = actions.anchor_relative(arrays[actions.COMMANDED, frames], state)
                states = np.stack([arrays[actions.MEASURED, t] for t in times])
            ep = dict(observations=row["observations"])
        else:
            if self.space:
                raise ValueError("Joint/end-effector action spaces read compiled arrays only")
            ep = self.episode(row)
            if row.get("observations"):
                ep = {**ep, "observations": row["observations"]}
            times = [max(0, anchor - self.n_obs_steps + 1 + i) for i in range(self.n_obs_steps)]
            if self.xr1:
                arrays = xr1.snapshot(ep, annotation=row["path"])
                state, action, action_mask = xr1.sample(arrays, anchor, self.horizon)
                states = np.stack([arrays[t, xr1.STATE] for t in times])
            else:
                state = vector(ep["proprios"], anchor)
                valid = min(self.horizon, row["num_frames"] - anchor)
                action = chunk(ep, anchor, valid)
                if valid < self.horizon:  # tail_policy masked_repeat: repeat the last target
                    action = np.concatenate([action, np.repeat(action[-1:], self.horizon - valid, axis=0)])
                states = np.stack([vector(ep["proprios"], t) for t in times])
        result = dict(state=state, action=action, prompt=row.get("prompt", self.manifest["prompt"]), anchor=anchor,
                      path=row["path"])
        if self.xr1 or self.space:
            result["action_mask"] = action_mask
        elif self.tail_policy == "masked_repeat":
            _, real = actions.target_frames(anchor, self.horizon, row["num_frames"])
            result["action_mask"] = np.repeat(real[:, None], action.shape[-1], axis=1).astype(np.float32)
        if images:
            result["images"] = {c: np.stack([self.read_image(ep, c, t) for t in times]) for c in self.cameras}
            result["states"] = states
        return result

    def __getitem__(self, index):
        return self.raw(index)
