"""RPS's XR1 data modules on XR1's public data code: statistics files, excluded loss dimensions,
frame counts, the waist state slot, sampling, and the statistics check with tools/compute_normalize.py.

Needs XR1's `mibot` package (XR1's environment, or XR1_REPO pointing at its xr1/ directory) with
torch, torchvision, transformers, lightning and mmengine; decord is replaced by synthetic frames."""
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_xr1_native import episode

from robot_policy_suite.data import spaces, xr1, xr1_native
from robot_policy_suite.data.xr1_native import HORIZON, prepare

if os.environ.get("XR1_REPO"):
    sys.path.insert(0, os.environ["XR1_REPO"])
for module in ("torch", "torchvision", "transformers", "lightning", "mmengine"):
    pytest.importorskip(module)
if importlib.util.find_spec("mibot") is None:
    pytest.skip("XR1's mibot package is not importable", allow_module_level=True)


class Frames:
    """decord.VideoReader stand-in: frame i of every video is a gradient offset by i."""

    def __init__(self, path, num_threads=1):
        self.path = path

    def seek(self, index):
        pass

    def get_batch(self, indices):
        base = np.add.outer(np.arange(72), np.arange(96))[..., None] % 200
        frames = np.stack([np.broadcast_to(base + i, (72, 96, 3)).astype(np.uint8) for i in indices])
        return types.SimpleNamespace(asnumpy=lambda: frames)


if importlib.util.find_spec("decord") is None:
    sys.modules["decord"] = types.SimpleNamespace(VideoReader=Frames)
from mibot.data.datasets import json_dataset  # noqa: E402
from mibot.utils.io import build_action_mask  # noqa: E402

json_dataset.VideoReader = Frames


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    """Prepare episodes of 40, 45 and 50 frames for the XR1 schema and two action-space schemas."""
    from mibot.data.datamodule import base_datamodule
    # The real collator loads Qwen's processor, which these tests do not use.
    monkeypatch.setattr(base_datamodule, "CustomCollate", lambda: None)
    source = tmp_path / "source"
    for i in range(3):
        episode(source, f"ep{i}", 40 + 5 * i, i)
    out = tmp_path / "xr1"
    prepare(source, out, schemas=[xr1.SCHEMA, "joint_abs", "ee_rel"])
    return out


def build(out, schema, **overrides):
    """The data module XR1's tools/train.py builds from the data config (mmengine DATASETS.build)."""
    from mmengine import DATASETS, Config
    cfg = yaml.safe_load((out / f"configs/{schema}.yaml").read_text())["data"]
    cfg["params"].update(overrides)
    module = DATASETS.build(Config(dict(data=cfg)).data)
    module.setup("fit")
    return module.train_set


def test_xr1_data_module_reads_statistics_masks_waist_and_frame_counts(prepared, monkeypatch):
    from robot_policy_suite.methods.xr1.datamodule import XR1JsonDataset
    dataset = build(prepared, xr1.SCHEMA, max_steps=1)
    assert type(dataset) is XR1JsonDataset
    stats = json.loads((prepared / "normalize.json").read_text())
    np.testing.assert_array_equal(dataset.mean, np.asarray(stats["mean"], np.float32))
    np.testing.assert_array_equal(dataset.q99, np.asarray(stats["q99"], np.float32))
    assert dataset.action_excluded_dims == (16, 17, 18, 19)
    # Frame counts come from frame_counts.json. One step of 12 samples is fewer than the 135 frames,
    # so every frame is used exactly once.
    assert dataset.frame_counts == json.loads((prepared / "frame_counts.json").read_text())
    assert len(dataset) == 40 + 45 + 50
    file = str(prepared / "data/ep1.json")
    frame = 45 - 10  # Ten frames remain, so the rest of the chunk is masked.
    dataset.samples = [dict(file=file, frame_index=frame)]
    item = dataset[0]
    mask = item["action_mask"].numpy()
    assert sorted(np.flatnonzero(mask[0]).tolist()) == xr1.XR1_ACTION_INDICES
    assert not mask[10:].any() and np.array_equal(item["vlm_action_mask"].numpy(), mask[:10])
    # XR1's encoding of the local deltas equals RPS's, normalized with the same statistics.
    ep = json.loads(Path(file).read_text())
    _, expected, _ = xr1.sample(xr1.snapshot(ep), frame, HORIZON)
    slots = xr1.XR1_ACTION_INDICES
    normalized = (expected - dataset.mean[:, slots]) / (dataset.std[:, slots] + 1e-6)
    np.testing.assert_allclose(item["action"].numpy()[:10, slots], normalized[:10], atol=2e-4)
    assert item["state"].shape == (1, 60) and len([c for m in item["messages"] for c in m["content"]
                                                    if c["type"] == "image"]) == 3
    # The waist fills state slot 16; an arms-only episode leaves it at 0, like the padding.
    ep["proprios"]["waist_pos"] = [[0.25]] * 45
    state = type(dataset)._state(ep, 3)
    assert state[0, 16] == np.float32(0.25) and state[0, 17] == 0
    # An episode's own action_excluded_dims come before the config's.
    monkeypatch.setattr(dataset, "_read_json", lambda path: dict(json_dataset.JsonDataset._read_json(path),
                                                                 action_excluded_dims=[16, 17, 18, 19, 14]))
    assert not dataset[0]["action_mask"][:, 14].any()


def test_xr1_sampling_fills_the_step_budget_with_a_fixed_random_subset(prepared):
    """Every frame is sampled once, and a seeded random subset fills the remaining step budget."""
    import random
    dataset = build(prepared, xr1.SCHEMA, max_steps=20)  # 20 steps x 12 samples = 240 samples from 135 frames.
    frames = [dict(file=str(prepared / f"data/ep{i}.json"), frame_index=t) for i, n in enumerate((40, 45, 50))
              for t in range(n)]
    assert dataset.samples == frames + random.Random(42).sample(frames, 240 - 135)


def test_space_data_module_masks_the_space_slots(prepared):
    """Action-space schemas supervise only their own action columns and exclude no extra dimensions."""
    from robot_policy_suite.methods.xr1.datamodule import SpaceJsonDataset
    dataset = build(prepared, "joint_abs", max_steps=1)
    assert type(dataset) is SpaceJsonDataset and dataset.action_excluded_dims == ()
    dataset.samples = [dict(file=str(prepared / "data/ep0.json"), frame_index=5)]
    mask = dataset[0]["action_mask"].numpy()
    assert sorted(np.flatnonzero(mask[0]).tolist()) == xr1.XR1_ACTION_INDICES and not mask[:, 16:].any()
    dataset = build(prepared, "ee_rel", max_steps=1)
    dataset.samples = [dict(file=str(prepared / "data/ep0.json"), frame_index=5)]
    assert sorted(np.flatnonzero(dataset[0]["action_mask"].numpy()[0]).tolist()) == list(range(20))
    assert spaces.is_space(dataset.schema)


def test_action_mask_matches_xr1_with_excluded_dimensions():
    full = build_action_mask(HORIZON)
    np.testing.assert_array_equal(xr1_native.action_mask(HORIZON), full)
    full[:, xr1_native.MOTION_DIMS] = 0
    np.testing.assert_array_equal(xr1_native.action_mask(HORIZON, [19, 16, 17, 18]), full)
    assert full.dtype == xr1_native.action_mask(HORIZON).dtype


def test_statistics_check_with_xr1_compute_normalize(tmp_path):
    """Statistics written by RPS agree with XR1's tools/compute_normalize.py, and XR1's loader sees the
    expected number of live action dimensions."""
    import mibot
    source = tmp_path / "source"
    for i in range(2):
        episode(source, f"ep{i}", 40 + 5 * i, i)
    repo = Path(mibot.__file__).resolve().parents[1]
    report = prepare(source, tmp_path / "xr1", schemas=[xr1.SCHEMA, "ee_abs"], xr1_repo=repo)
    checks = report["xr1_checks"]
    assert max(checks["statistics_max_error"].values()) < 1e-5
    assert checks["loader_samples"][xr1.SCHEMA]["live_action_dims"] == 14
    assert checks["loader_samples"]["ee_abs"]["live_action_dims"] == 20


def test_space_data_module_accepts_seven_joints_for_end_effector_training(prepared):
    path = prepared / "data/ep0.json"
    traj = json.loads(path.read_text())
    for group in ("proprios", "actions"):
        for side in ("left", "right"):
            key = f"{side}_arm_joint"
            traj[group][key] = [row + [0.] for row in traj[group][key]]
    path.write_text(json.dumps(traj))
    ee = build(prepared, "ee_rel", max_steps=1)
    ee.samples = [dict(file=str(path), frame_index=0)]
    assert ee[0]["action_mask"][:, :20].all()
    joint = build(prepared, "joint_abs", max_steps=1)
    joint.samples = ee.samples
    with pytest.raises(ValueError, match="must contain six arm joints"):
        joint[0]
