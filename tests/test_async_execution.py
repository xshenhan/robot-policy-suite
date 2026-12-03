"""Asynchronous execution: XR1 absolute plans and committed action prefixes for every action space."""
import functools
import sys
import types

import numpy as np
import pytest

from robot_policy_suite.data import spaces, xr1
from robot_policy_suite.serve.layouts import Layout
from robot_policy_suite.serve.runtime import LastPlan


def proprio(rng):
    """Return random end-effector, gripper and joint readings for both arms."""
    result = {}
    for side in ("left", "right"):
        result.update({f"{side}_ee_pos": rng.normal(0, .2, 3).astype(np.float32),
                       f"{side}_ee_aa": rng.normal(0, .6, 3).astype(np.float32),
                       f"{side}_gripper_pos": rng.uniform(0, 1, 1).astype(np.float32),
                       f"{side}_arm_joint": rng.normal(0, .5, 6).astype(np.float32)})
    return result


def test_xr1_pose_anchor_matches_the_absolute_plan():
    """Decoding XR1 actions from the measured pose gives the same targets as the absolute plan."""
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)
    measured = proprio(rng)
    actions = rng.normal(0, .02, (5, xr1.ACTION_DIM)).astype(np.float32)
    poses = xr1.decode(xr1.pose_from_proprio(measured), actions)
    plan = xr1.absolute_plan(actions, measured)
    np.testing.assert_allclose(poses[:, 0:3], plan["left_ee_pos"], atol=1e-5)
    np.testing.assert_allclose(poses[:, 13:16], plan["right_ee_pos"], atol=1e-5)
    np.testing.assert_allclose(poses[:, 25:26], plan["right_gripper_pos"], atol=1e-6)


@pytest.mark.parametrize("schema", [xr1.SCHEMA, *spaces.SCHEMAS])
def test_committed_prefix_reencodes_the_remembered_targets(schema):
    """The remembered plan yields a committed prefix that decodes to the same targets, capped at the limit
    and at the plan's end."""
    rng = np.random.default_rng(1)
    if schema == xr1.SCHEMA:
        anchor = xr1.pose_from_proprio(proprio(rng))
        actions = rng.normal(0, .02, (30, xr1.ACTION_DIM)).astype(np.float32)
        decode = xr1.decode
    else:
        kind, _ = spaces.parse(schema)
        joints = rng.normal(0, .5, 14)
        rotations = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2)]
        ee = np.concatenate([np.r_[rng.normal(0, .2, 3), r[:, 0], r[:, 1], .5] for r in rotations])
        anchor = (joints if kind == "joint" else ee).astype(np.float32)
        targets = anchor + rng.normal(0, .01, (30, len(anchor))).astype(np.float32)
        actions = spaces.encode(schema, anchor, targets)
        decode = functools.partial(spaces.decode, schema)
    continuation = LastPlan(Layout(schema), 6)
    assert continuation.prefix(anchor, 0, 6) is None  # Nothing remembered yet.
    assert continuation.prefix(anchor, 4, 6) is None
    continuation.remember(anchor, actions)
    targets = decode(anchor, actions)
    # The same observation: the prefix is the plan's own rows, at most `limit` of them.
    prefix = continuation.prefix(anchor, 4, 8)
    assert prefix.shape == (6, actions.shape[1])
    np.testing.assert_allclose(decode(anchor, prefix), targets[4:10], atol=1e-4)
    # Rows past the end of the plan are not invented.
    assert len(continuation.prefix(anchor, 27, 6)) == 3
    assert continuation.prefix(anchor, 30, 6) is None
    continuation.clear()
    assert continuation.prefix(anchor, 4, 6) is None


def test_xr1_batch_places_the_normalized_prefix(monkeypatch):
    """A committed prefix is normalized into its action slots of the XR1 batch; mismatched shapes fail."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("PIL")
    from robot_policy_suite.methods.xr1 import runtime as policy

    # Minimal stand-ins for the XR1 modules the runtime imports.
    io = types.ModuleType("mibot.utils.io")
    io.ACTION_EPS = 1e-6
    io.normalize_quantile = lambda value, q01, q99: np.asarray(value, np.float32)
    io.resize_image = lambda image, **kwargs: image
    dataset = types.ModuleType("mibot.data.datasets.json_dataset")
    messages = staticmethod(lambda conversation, images: [])
    dataset.JsonDataset = type("JsonDataset", (), {"_messages": messages})
    for name in ("mibot", "mibot.utils", "mibot.data", "mibot.data.datasets"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "mibot.utils.io", io)
    monkeypatch.setitem(sys.modules, "mibot.data.datasets.json_dataset", dataset)

    grid = torch.ones((3, 3), dtype=torch.long)

    class Processor:
        def apply_chat_template(self, *args, **kwargs):
            return {"input_ids": torch.zeros((1, 3), dtype=torch.long), "attention_mask": torch.ones((1, 3)),
                    "image_grid_thw": grid}

        @staticmethod
        def image_processor(images, **kwargs):
            assert [tuple(image.shape) for image in images] == [(3, 8, 8)] * 3
            return {"pixel_values": torch.zeros((3, 1536)), "image_grid_thw": grid.clone()}

    rng = np.random.default_rng(2)
    model = object.__new__(policy.XR1)
    model.schema, model.horizon, model.processor = "joint_rel", 30, Processor()
    model.prompt_tokens, model.compile_mode = {}, None
    model.device = torch.device("cpu")
    model.mean = rng.normal(0, .1, (30, 60)).astype(np.float32)
    model.std = rng.uniform(.05, .2, (30, 60)).astype(np.float32)
    model.q01 = model.q99 = None
    model.mask = policy.action_mask("joint_rel", 30)
    model.slots = policy.layout("joint_rel")[0]
    frames = np.zeros((1, 8, 8, 3), np.uint8)
    sample = dict(images={camera: frames for camera in ("ego", "wrist_left", "wrist_right")},
                  state=np.zeros(14, np.float32), prompt="pick")

    plain = model.batch(sample)
    assert "prefix_length" not in plain and not plain["action"].any()
    prefix = rng.normal(0, .05, (4, 14)).astype(np.float32)
    batch = model.batch(sample, prefix)
    assert batch["prefix_length"] == 4 and batch["action"].dtype == torch.bfloat16
    action = batch["action"][0].float().numpy()
    expected = (prefix - model.mean[:4, model.slots]) / (model.std[:4, model.slots] + 1e-6)
    np.testing.assert_allclose(action[:4, model.slots], expected, rtol=1e-2, atol=1e-2)
    others = np.ones((30, 60), bool)
    others[:4, model.slots] = False
    assert not action[others].any()  # Unused slots and uncommitted rows stay 0, as in training.
    with pytest.raises(ValueError, match="committed actions"):
        model.batch(sample, np.zeros((7, 14), np.float32))
    with pytest.raises(ValueError, match="committed actions"):
        model.batch(sample, np.zeros((2, 20), np.float32))


def test_xr1_state_without_a_lift_has_zero_waist():
    from robot_policy_suite.data import xr1
    proprio = {f"{side}_{name}": np.full(width, 0.5, np.float32) for side in ("left", "right")
               for name, width in (("arm_joint", 6), ("gripper_pos", 1), ("ee_pos", 3), ("ee_aa", 3))}
    assert xr1.state_from_proprio(proprio)[16] == 0
    assert xr1.state_from_proprio({**proprio, "waist_pos": np.array([0.2], np.float32)})[16] == np.float32(0.2)
