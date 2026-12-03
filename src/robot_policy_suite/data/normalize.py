"""Compute and apply `normalize.json`, the normalization statistics of a prepared manifest.

These statistics serve the RPS training loop.

`data.normalization` selects the mode; what each mode does depends on the action space:

| action space             | statistics over                               | `mean_std` std floor  |
| ------------------------ | --------------------------------------------- | --------------------- |
| `ee6d20_anchor`          | up to `max_samples` random anchors (seeded)   | 1e-2                  |
| joint / end-effector (6) | every anchor, unmasked targets                | 1e-4 (`std_floor`)    |
| `xr1_arms_delta14`       | XR1's own, whatever `data.normalization` says: per-horizon action mean/std  |
|                          | over every complete window (std + 1e-6), state q01/q99 over every frame     |

`q01_q99` (default) maps each dimension's 1st/99th percentiles to [-1, 1]. With `clip_action`,
which `rps prepare` always writes, it clips states and actions to [-1, 1], sets dimensions that
were constant in training to 0, and clips predictions before un-normalizing; a `normalize.json`
without the key keeps action targets unclipped and clips only states. `mean_std` clips states
to their training q01/q99 and leaves actions unclipped. Statistics are shared across the
horizon, except XR1's per-horizon action moments.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from robot_policy_suite.config import write_json
from robot_policy_suite.data import xr1
from robot_policy_suite.data.action_spaces import DEFAULT as SCHEMA
from robot_policy_suite.data.action_spaces import dimensions
from robot_policy_suite.data.dataset import RobotDataset

MODES = ("q01_q99", "mean_std")
EE6D20_STD_FLOOR = 1e-2  # mean_std floor of a normalize.json without `std_floor` (ee6d20_anchor)
MIN_SPAN = 1e-6  # smallest q99 - q01 the q01_q99 mode divides by


def requested_mode(manifest) -> str:
    """Return the task's `data.normalization` recorded in `manifest`: `q01_q99` (default) or `mean_std`.

    Raises:
        ValueError: For any other mode.
    """
    mode = manifest.get("selection", {}).get("normalization") or "q01_q99"
    if mode not in MODES:
        raise ValueError(f"data.normalization must be one of {MODES}, not {mode!r}")
    return mode


class Normalizer:
    """Apply the normalization statistics of a `normalize.json` (see the module docstring for each mode).

    Args:
        path: Path of the `normalize.json`; its `action_schema` must name a known action space.
    """

    def __init__(self, path):
        self.stats = json.loads(Path(path).read_text())
        dimensions(self.stats["action_schema"])

    def transform(self, x, field, inverse=False):
        """Normalize an array, or restore physical values with `inverse=True`.

        Args:
            x: State `[..., S]` or action `[..., H, A]` values.
            field: "state" or "action".
            inverse: Map normalized values back to physical units.

        Returns:
            The transformed array.
        """
        s = self.stats[field]
        x = np.asarray(x, np.float32)
        if self.stats.get("normalization") == "mean_std":
            floor = float(self.stats.get("std_floor", EE6D20_STD_FLOOR))
            mean, scale = np.asarray(s["mean"], np.float32), np.maximum(np.asarray(s["std"], np.float32), floor)
            if inverse:
                return x * scale + mean
            if field == "state" and "q01" in s:
                # As in the q01/q99 branch, a state outside the training range is held at its edge. A
                # dimension that never moved in training (a resting arm) has a floored std, so a robot
                # resting a few milliradians away would otherwise reach the model as tens of standard
                # deviations.
                x = np.clip(x, np.asarray(s["q01"], np.float32), np.asarray(s["q99"], np.float32))
            return (x - mean) / scale
        if self.stats["action_schema"] == xr1.SCHEMA:
            if field == "action":
                mean = np.asarray(s["mean"], np.float32)[:x.shape[-2]]
                scale = np.asarray(s["std"], np.float32)[:x.shape[-2]] + xr1.EPS
                return x * scale + mean if inverse else (x - mean) / scale
            low, high = np.asarray(s["q01"], np.float32), np.asarray(s["q99"], np.float32)
            valid = high > low
            if inverse:
                return np.where(valid, (x + 1) * (high - low + xr1.EPS) / 2 + low, low)
            return np.clip(np.where(valid, 2 * (x - low) / (high - low + xr1.EPS) - 1, 0), -1, 1)
        low, high = np.asarray(s["q01"], np.float32), np.asarray(s["q99"], np.float32)
        scale = np.maximum(high - low, MIN_SPAN)
        x = np.asarray(x, np.float32)
        if self.stats.get("clip_action"):
            # Despite its name, `clip_action` bounds states as well as actions, as OpenVLA's
            # BOUNDS_Q99 does: both are clipped to [-1, 1], so the model neither sees nor emits values
            # outside the training range, and dimensions that never changed in training are 0.
            # Predictions are clipped before un-normalizing as well.
            live = high > low
            if inverse:
                restored = (np.clip(x, -1, 1) + 1) * scale / 2 + low
                return np.where(live, np.clip(restored, low, high), low)
            return np.where(live, np.clip(2 * (x - low) / scale - 1, -1, 1), 0).astype(np.float32)
        if inverse:
            return (x + 1) * scale / 2 + low
        # A q01_q99 normalize.json without `clip_action` (from older releases) keeps action
        # targets unclipped; states are clipped.
        value = 2 * (x - low) / scale - 1
        return np.clip(value, -1, 1) if field == "state" else value


def mode_fields(mode):
    """Return the `normalize.json` keys that select the `Normalizer` behaviour for a requested mode."""
    from robot_policy_suite.data import spaces
    if mode == "mean_std":
        return dict(normalization="mean_std", std_floor=spaces.STD_FLOOR)
    return dict(normalization="q01_q99", clip_action=True)


def compute(manifest, output, horizon, max_samples=100000, seed=42):
    """Compute the normalization statistics of `manifest` and write them to `output`.

    Video is never read. `ee6d20_anchor` samples up to `max_samples` anchors (seeded, without
    replacement); the joint/end-effector spaces and `xr1_arms_delta14` use every anchor (see the
    module docstring).

    Args:
        manifest: Path of the prepared `manifest.json`.
        output: Path of the `normalize.json` to write.
        horizon: Action chunk length H.
        max_samples: Largest number of sampled anchors (`ee6d20_anchor` only).
        seed: Sampling seed (`ee6d20_anchor` only).

    Returns:
        The statistics written.
    """
    ds = RobotDataset(manifest, horizon)
    if ds.xr1:
        result = xr1.statistics(ds)
        write_json(output, result)
        return result
    if ds.space:
        result = space_statistics(ds, horizon)
        write_json(output, result)
        return result
    indices = np.sort(np.random.default_rng(seed).choice(len(ds), min(max_samples, len(ds)), replace=False))
    states = np.empty((len(indices), 20), np.float32)
    actions = np.empty((len(indices), horizon, 20), np.float32)
    masks = np.empty((len(indices), horizon), bool) if ds.tail_policy == "masked_repeat" else None
    for i, index in enumerate(indices):
        row = ds.raw(int(index), images=False)
        states[i], actions[i] = row["state"], row["action"]
        if masks is not None:
            masks[i] = row["action_mask"].any(-1)
    result = dict(action_schema=SCHEMA, horizon=horizon,
                  seed=seed, sampled_anchors=len(indices), total_anchors=len(ds),
                  method="uniform valid-anchor sample; horizon-shared q01/q99; no padding")
    action_values = actions[masks] if masks is not None else actions.reshape(-1, 20)
    for field, values in [("state", states), ("action", action_values)]:
        low, high = np.quantile(values, [0.01, 0.99], axis=0)
        result[field] = dict(q01=low.tolist(), q99=high.tolist(), mean=values.mean(0).tolist(),
                             std=values.std(0).tolist())
    if requested_mode(ds.manifest) == "mean_std":
        # No `std_floor` key: the Normalizer applies EE6D20_STD_FLOOR (1e-2) to these statistics.
        result["normalization"] = "mean_std"
    else:
        result.update(mode_fields("q01_q99"))
    write_json(output, result)
    return result


def space_statistics(ds, horizon):
    """Return the normalization statistics of a joint/end-effector action space dataset.

    Uses every anchor; action quantiles and moments are per dimension, shared across the
    horizon, and computed over unmasked targets only.
    """
    states, actions = [], []
    for index in range(len(ds)):
        row = ds.raw(index, images=False)
        states.append(row["state"])
        actions.append(row["action"][row["action_mask"].any(-1) > 0])
    states, actions = np.stack(states), np.concatenate(actions)
    result = dict(action_schema=ds.schema, horizon=horizon,
                  total_anchors=len(ds), **mode_fields(requested_mode(ds.manifest)),
                  method="every anchor; horizon-shared per-dimension q01/q99 and mean/std over unmasked targets")
    for field, values in [("state", states), ("action", actions)]:
        low, high = np.quantile(values, [0.01, 0.99], axis=0)
        result[field] = dict(q01=low.tolist(), q99=high.tolist(), mean=values.mean(0).tolist(),
                             std=values.std(0).tolist())
    return result
