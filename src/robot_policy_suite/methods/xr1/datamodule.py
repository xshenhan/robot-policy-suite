"""XR1 data modules for RPS-prepared data, extending XR1's `JsonDataset` and `BaseDataModule`.

They add what the data configs written by `robot_policy_suite.data.xr1_native` (`rps prepare`) need
beyond XR1's public release. A data config selects a module by its import path (XR1 builds data
modules through mmengine, which imports a dotted `type`):

    data:
      type: robot_policy_suite.methods.xr1.datamodule.XR1DataModule    # xr1_arms_delta14
      params: {train_datasets: {normalize_path: ..., frame_counts_path: ..., action_excluded_dims: [...]}}

    data:
      type: robot_policy_suite.methods.xr1.datamodule.SpaceDataModule  # an RPS action space
      params: {action_schema: joint_abs, train_datasets: {normalize_path: ..., ...}}

`XR1JsonDataset` keeps XR1's prompts, images, augmentation, action encoding and batching and adds:

- normalization statistics from the file that `normalize_path` names instead of inline
  mean/std/q01/q99;
- `action_excluded_dims`: action slots left out of the loss mask, an episode's own list taking
  precedence over the config's. `rps prepare` leaves out the waist and base (16-19), which arms-only
  robots never move;
- `frame_counts_path`: frames per episode file, so that setup opens no episode to count them;
- the waist (`proprios.waist_pos`) in state slot 16;
- sampling: every frame is eligible for shuffled sampling, and the trainer stops at the step budget.
  If the dataset is smaller than the sample budget, all frames are repeated and a fixed random subset
  (seed 42) is added.

`SpaceJsonDataset` also replaces the state and action vectors with those of an action space from
`robot_policy_suite.data.spaces` (slots in `xr1_native.SLOTS`); its loss mask covers the space's action
slots.

Runs inside XR1's environment with RPS installed (`envs/setup.sh xr1`).
"""
from __future__ import annotations

import json
import logging
import os
import random
from copy import deepcopy
from functools import lru_cache

import numpy as np
import torch
from mibot.data.datamodule.base_datamodule import BaseDataModule
from mibot.data.datasets.json_dataset import JsonDataset
from mibot.utils.io import ACTION_EPS, get_value, normalize_quantile

from robot_policy_suite.data import spaces, xr1
from robot_policy_suite.data.xr1_native import STATISTICS, excluded_dims, load_statistics, space_sample

logger = logging.getLogger(__name__)
SAMPLING_SEED = 42  # Seed of the fixed subset that tops up a small dataset to the sample budget.
STATISTICS_FILE = "normalize.json"  # Stored beside the episode files but not an episode.


class XR1JsonDataset(JsonDataset):
    """XR1's `JsonDataset` with external statistics, excluded action slots, frame counts and the waist.

    Args:
        params: XR1's dataset parameters; `train_datasets` may name `normalize_path`,
            `frame_counts_path` and `action_excluded_dims`.
    """

    def __init__(self, params):
        params = deepcopy(params)
        data = params["train_datasets"]
        # Inline statistics in the keys XR1's JsonDataset reads.
        data.update(dict(zip(STATISTICS, load_statistics(data, params), strict=True)))
        self.action_excluded_dims = excluded_dims(data.get("action_excluded_dims", params.get("action_excluded_dims")))
        self.frame_counts_path = data.get("frame_counts_path")
        self.frame_counts = None
        super().__init__(params)

    @staticmethod
    def _json_files(paths):
        """List XR1's episode files, skipping the statistics file stored beside them."""
        return [path for path in JsonDataset._json_files(paths) if os.path.basename(path) != STATISTICS_FILE]

    def _samples(self):
        """List one `{"file", "frame_index"}` entry per frame, the index `JsonDataset.__getitem__` reads.

        Frames are repeated, plus a fixed random subset, when there are fewer than `max_samples`.

        Raises:
            ValueError: If no episode has frames.
        """
        if self.frame_counts_path:
            with open(self.frame_counts_path) as file:
                self.frame_counts = json.load(file)
        counts = [(path, self.frame_counts[path] if self.frame_counts is not None
                   else int(self._read_json(path)["num_frames"])) for path in self.files]
        for path in (path for path, count in counts if count <= 0):
            logger.warning("Skipping %s: it has no frames", path)
        frames = [dict(file=path, frame_index=index) for path, count in counts for index in range(count)]
        if not frames:
            raise ValueError(f"No frames in the {len(self.files)} training episode files")
        if len(frames) >= self.max_samples:
            return frames  # The sampler shuffles every frame; the trainer stops at max_steps.
        passes, rest = divmod(self.max_samples, len(frames))
        return frames * passes + random.Random(SAMPLING_SEED).sample(frames, rest)

    @staticmethod
    def _state(traj, frame):
        """Return XR1's state for `frame`, with the waist position in its slot when the episode has one."""
        state = JsonDataset._state(traj, frame)
        waist = get_value(traj, "proprios.waist_pos")
        if waist is not None:
            state[:, xr1.WAIST:xr1.WAIST + 1] = np.asarray(waist[frame], np.float32).reshape(1, 1)
        return state

    def __getitem__(self, index):
        """Return XR1's sample with the excluded action slots masked out of both action losses."""
        item = super().__getitem__(index)
        traj = self._read_json(self.samples[index]["file"])  # Cached by XR1's reader.
        dims = list(excluded_dims(traj.get("action_excluded_dims", self.action_excluded_dims)))
        if dims:
            item["action_mask"][:, dims] = 0
            item["vlm_action_mask"][:, dims] = 0
        return item


class SpaceJsonDataset(XR1JsonDataset):
    """`XR1JsonDataset` whose state and action come from the RPS action space `params["action_schema"]`."""

    def __init__(self, params):
        super().__init__(params)
        self.schema = params["action_schema"]
        spaces.parse(self.schema)

    @staticmethod
    @lru_cache(maxsize=64)
    def _snapshot(path, schema):
        """Return the episode's arrays in `schema`, cached per episode file."""
        return spaces.snapshot(JsonDataset._read_json(path), schema)

    def __getitem__(self, index):
        """Build XR1's training sample for one frame from the action space's state and action chunk.

        Actions are normalized with mean/std and the state with q01/q99, as XR1 does; the VLM's action
        tokens cover only the steps left in the episode.
        """
        sample = self.samples[index]
        traj = self._read_json(sample["file"])
        frame = sample["frame_index"]
        steps = min(self.action_length, int(traj["num_frames"]) - frame)
        array = self._snapshot(sample["file"], self.schema)
        state, action, action_mask = space_sample(array, frame, self.action_length, self.schema)
        action = ((action - self.mean) / (self.std + ACTION_EPS)).astype(np.float32)
        action[action_mask == 0] = 0.0
        state = normalize_quantile(state[None], self.q01, self.q99)
        prompt = self._prompt(traj)
        prompt["conversations"] += [
            {"from": "human", "value": "Robot state: <state>"},
            {"from": "gpt", "value": "".join(f"<a_{i}>" for i in range(steps)) + "<score>"},
        ]
        return {
            "messages": self._messages(prompt["conversations"], self._augment(self._images(traj, prompt["images"], frame))),
            "action": torch.from_numpy(action),
            "action_mask": torch.from_numpy(action_mask),
            "state": torch.from_numpy(state),
            "vlm_action_target": torch.from_numpy(action[:steps]),
            "vlm_action_mask": torch.from_numpy(action_mask[:steps]),
            "vlm_action_actual_length": steps,
        }


class XR1DataModule(BaseDataModule):
    """XR1's data module over `XR1JsonDataset` (`xr1_arms_delta14`)."""
    dataset = XR1JsonDataset

    def setup(self, stage=None) -> None:
        """Build the training set once, for fitting."""
        if stage in (None, "fit") and self.train_set is None:
            self.train_set = self.dataset(deepcopy(self.params))


class SpaceDataModule(XR1DataModule):
    """XR1's data module over `SpaceJsonDataset` (the RPS action space in `params.action_schema`)."""
    dataset = SpaceJsonDataset
