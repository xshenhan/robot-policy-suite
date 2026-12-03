"""The LingBot adapter: quaternion layout, anchor-schema conversion, upstream transforms and serving assets."""

import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from robot_policy_suite.data.actions import absolute_plan, chunk, sequence
from robot_policy_suite.data.export.wall_lingbot import convert_vectors
from robot_policy_suite.methods.lingbot import runtime as lingbot
from robot_policy_suite.methods.lingbot.runtime import (
    CAMERAS,
    ROBOT,
    Lingbot,
    assets,
    canonical_action,
    canonical_vectors,
    lingbot_vectors,
    model_input,
    observation,
)

UPSTREAM = Path(__file__).resolve().parents[1] / ".backends/lingbot-vla-v2"


def trajectory(n):
    """Return (absolute rows, episode) for a two-arm trajectory.

    The trajectory includes near-180-degree orientations, where canonical quaternions flip sign between
    frames.
    """
    container = {}
    for side, sign in (("left", 1), ("right", -1)):
        t = np.arange(n)[:, None]
        container[f"{side}_ee_pos"] = np.concatenate([.4 + t * .001, sign * .2 + t * .002, .6 - t * .001], 1)
        container[f"{side}_ee_rotm"] = Rotation.from_euler("xyz", np.concatenate(
            [np.pi - .05 + t * .002, sign * .3 + 0 * t, .2 - t * .02], 1)).as_matrix().reshape(n, 9)
        container[f"{side}_gripper_pos"] = .3 + t * .01
    episode = dict(proprios=container, actions=container, num_frames=n)
    return sequence(container), episode


def test_layout_round_trip_matches_training_export():
    absolute, _ = trajectory(80)
    native = lingbot_vectors(absolute)
    np.testing.assert_array_equal(native, convert_vectors(absolute, "lingbot"))
    # Quaternion w (columns 6 and 13) is kept non-negative.
    assert native.shape == (80, 16) and (native[:, [6, 13]] >= 0).all()
    np.testing.assert_allclose(canonical_vectors(native), absolute, atol=1e-6)
    # q and -q describe the same rotation.
    flipped = native.copy()
    flipped[:, 3:7] *= -1
    np.testing.assert_allclose(canonical_vectors(flipped), absolute, atol=1e-6)
    with pytest.raises(ValueError, match=r"\[n,16\]"):
        canonical_vectors(absolute)


def test_absolute_chunk_maps_to_the_rps_anchor_schema():
    absolute, episode = trajectory(80)
    actions = canonical_action(lingbot_vectors(absolute[5:55]), absolute[5], 30)
    np.testing.assert_allclose(actions, chunk(episode, 5, 50)[:30], atol=1e-6)
    plan = absolute_plan(actions, absolute[5])
    np.testing.assert_allclose(plan["left_ee_pos"], absolute[5:35, :3], atol=1e-6)
    with pytest.raises(ValueError, match="shape"):
        canonical_action(np.zeros((20, 16)), absolute[5], 30)


def test_upstream_quaternion_relative_round_trip():
    torch = pytest.importorskip("torch")
    path = UPSTREAM / "lingbotvla/data/vla_data/ee_pose_transform.py"
    if not path.is_file():
        pytest.skip("upstream LingBot checkout is not present")
    spec = importlib.util.spec_from_file_location("lingbot_ee_pose_transform", path)
    pose = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pose)
    absolute, episode = trajectory(80)
    state, targets = lingbot_vectors(absolute[5:6]), lingbot_vectors(absolute[5:55])
    # Training target -> what the model regresses -> what unapply restores.
    relative = pose.relative_pose_quaternion(torch.from_numpy(targets[:, :14]), torch.from_numpy(state[:, :14]),
                                             relative_type="quaternion_world")
    restored = pose.absolute_pose_quaternion(relative, torch.from_numpy(state[:, :14]), relative_type="quaternion_world")
    native = np.concatenate([restored.numpy(), targets[:, 14:]], 1)
    np.testing.assert_allclose(canonical_action(native, absolute[5], 50), chunk(episode, 5, 50), atol=2e-6)


class Tokenizer:
    """Stand-in for the Qwen3-VL tokenizer that returns fixed-length token ids."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return messages[0]["content"]

    def __call__(self, prompt, max_length, **kwargs):
        import torch
        ids = torch.ones(len(prompt), max_length, dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class ImageProcessor:
    """Stand-in for the Qwen3-VL image processor that records the images it receives."""

    merge_size = 2

    def __init__(self):
        self.inputs = []

    def __call__(self, image):
        import torch
        self.inputs.append(image)
        return {"pixel_values": image.reshape(1, -1).float(), "image_grid_thw": torch.tensor([[1, 16, 16]])}


@pytest.fixture
def upstream(monkeypatch):
    """Import `lingbotvla.data.vla_data.utils` from the upstream checkout."""
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    if not (UPSTREAM / "lingbotvla").is_dir():
        pytest.skip("upstream LingBot checkout is not present")
    monkeypatch.syspath_prepend(str(UPSTREAM))
    # Skip the dataset/dataloader package __init__s; FeatureTransform needs only its siblings.
    for name in ("lingbotvla.data", "lingbotvla.data.vla_data"):
        if name not in sys.modules:
            module = ModuleType(name)
            module.__path__ = [str(UPSTREAM / name.replace(".", "/"))]
            monkeypatch.setitem(sys.modules, name, module)
    return importlib.import_module("lingbotvla.data.vla_data.utils")


def transform(upstream, tmp_path, disabled_images=False):
    """Build LingBot's FeatureTransform for the RPS robot config with random statistics."""
    rng = np.random.default_rng(0)
    stats = {k: dict(mean=rng.normal(0, .1, w).tolist(), std=rng.uniform(.05, .5, w).tolist())
             for k, w in lingbot.WIDTHS.items()}
    (tmp_path / "normalize.json").write_text(json.dumps({"norm_stats": stats}))
    (tmp_path / "robot.yaml").write_text(yaml.safe_dump({**ROBOT, "norm_stats": "unused"}, sort_keys=False))
    joints = ["arm.position", "end.position", "effector.position", "waist.position", "head.position"]
    widths = dict(zip(joints, (14, 14, 2, 4, 2), strict=True))
    data = SimpleNamespace(cameras=list(CAMERAS.values()), joints=[repr({k: v}) for k, v in widths.items()],
                           norm_type=[repr({k: "meanstd"}) for k in joints])
    model = SimpleNamespace(max_state_dim=55, max_action_dim=55, return_image_grid_thw=True,
                            qwen3vl_use_vision_boundaries=True, use_qwen3_chat_template=True, tokenizer_max_length=72)
    processor = SimpleNamespace(tokenizer=Tokenizer(), image_processor=ImageProcessor())
    return upstream.FeatureTransform(str(tmp_path / "robot.yaml"), data, model, processor, disabled_image_features=disabled_images,
                                     chunk_size=50, norm_stats_path=str(tmp_path / "normalize.json"))


def test_upstream_transform_training_target_decodes_to_anchor_actions(upstream, tmp_path):
    import torch
    absolute, episode = trajectory(80)
    prompt = "Pick banana, banana, apple in this order and pack them into the bag."
    # Training: absolute export rows -> relative, normalized, padded [50,55] regression target.
    train = transform(upstream, tmp_path, disabled_images=True)
    target = train.apply({"observation.state": torch.from_numpy(lingbot_vectors(absolute[5:6])[0]),
                          "action": torch.from_numpy(lingbot_vectors(absolute[5:55])),
                          "action_is_pad": torch.zeros(50, dtype=torch.bool), "task": prompt})["actions"]
    # Serving: an RPS sample through the adapter's model input; the model "predicts" the target exactly.
    serve = transform(upstream, tmp_path)
    images = {c: np.random.default_rng(1).integers(0, 255, (1, 224, 308, 3), dtype=np.uint8) for c in CAMERAS}
    obs = observation(dict(state=absolute[5], images=images, prompt=prompt), list(CAMERAS))
    applied = model_input(serve, obs, 256)
    assert applied["images"].shape[0] == 3 and applied["img_masks"].all()
    assert all(x.dtype == torch.uint8 and x.shape == (3, 256, 256) for x in serve.processor.image_processor.inputs)
    assert applied["state"].dtype == torch.float32 and applied["image_grid_thw"].shape == (3, 3)
    restored = serve.unapply({**applied, "actions": target})["action"].numpy()  # As upstream's _unapply_batched_actions.
    assert restored.shape == (50, 16)
    np.testing.assert_allclose(canonical_action(restored, absolute[5], 30), chunk(episode, 5, 50)[:30], atol=1e-5)


def test_predict_sample_with_fake_server():
    """Server replies become RPS anchor chunks, observations use LingBot's keys, and images must be uint8."""
    absolute, episode = trajectory(80)
    calls = []

    class Server:
        def infer(self, obs):
            calls.append(obs)
            return {"action": lingbot_vectors(absolute[5:55])}

    model = Lingbot.__new__(Lingbot)
    model.cfg = dict(data=dict(cameras=list(CAMERAS)), policy=dict(execution_horizon=30))
    model.server = Server()
    images = {c: np.zeros((1, 224, 308, 3), np.uint8) for c in CAMERAS}
    actions = model.predict_sample(dict(state=absolute[5], images=images, prompt="pick"))
    assert actions.shape == (30, 20) and actions.dtype == np.float32
    np.testing.assert_allclose(actions, chunk(episode, 5, 50)[:30], atol=1e-6)
    obs = calls[0]
    assert set(obs) == {"observation.state", "task", *(f"observation.images.{c}" for c in CAMERAS)}
    assert obs["observation.images.ego"].shape == (224, 308, 3) and obs["task"] == "pick"
    np.testing.assert_array_equal(obs["observation.state"], convert_vectors(absolute[5:6], "lingbot")[0])
    with pytest.raises(ValueError, match="uint8"):
        observation(dict(state=absolute[5], images={**images, "ego": images["ego"].astype(np.float32)}, prompt="p"),
                    list(CAMERAS))


def contract(tmp_path):
    """Create stub serving assets under `tmp_path` and return a config that names them."""
    for name in ("cli.yaml", "robot.yaml", "normalize.json"):
        (tmp_path / name).write_text("{}")
    (tmp_path / "qwen3-vl4b").mkdir()
    (tmp_path / "hf_ckpt").mkdir()
    (tmp_path / "hf_ckpt/EXPORT_COMPLETE.json").write_text("{}")
    return dict(policy=dict(name="lingbot", horizon=50, execution_horizon=30),
                data=dict(cameras=list(CAMERAS), action_schema="ee6d20_anchor"),
                upstream=dict(lingbot=dict(train_config="cli.yaml", robot_config="robot.yaml",
                                         norm_stats="normalize.json", base_model="${LINGBOT_TEST_BASE}")))


def test_asset_paths(tmp_path, monkeypatch):
    """Asset paths resolve against the run folder and environment variables; unset variables and missing
    entries raise."""
    cfg = contract(tmp_path)
    monkeypatch.setenv("LINGBOT_TEST_BASE", str(tmp_path / "qwen3-vl4b"))
    paths = assets(cfg, tmp_path)
    assert paths["train_config"] == tmp_path / "cli.yaml" and paths["base_model"] == tmp_path / "qwen3-vl4b"
    monkeypatch.delenv("LINGBOT_TEST_BASE")
    with pytest.raises(ValueError, match="Unexpanded"):
        assets(cfg, tmp_path)
    with pytest.raises(ValueError, match="lacks serving assets: base_model"):
        assets(dict(cfg, upstream=dict(lingbot={k: v for k, v in cfg["upstream"]["lingbot"].items() if k != "base_model"})), tmp_path)
