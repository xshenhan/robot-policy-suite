"""CPU checks for the WALL sample runtime: geometry, upstream loader parity and output semantics."""
import importlib
import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from robot_policy_suite.data.actions import absolute_plan
from robot_policy_suite.methods.wall import runtime as wall

ROOT = Path(__file__).resolve().parents[1]
WALL_X = ROOT / ".backends/wall-x"
RUNTIME_DOF = {**wall.ACTION_LAYOUT, "action_padding": 6}  # Key order of the training YAML.
SAVED_DOF = {"action_padding": 6, **wall.ACTION_LAYOUT}  # Sorted key order of the checkpoint's config.yml.


def canonical(rng, n):
    """Return `n` random two-arm rows in RPS's 20-column end-effector layout."""
    parts = []
    for _ in range(2):
        rot = Rotation.random(n, random_state=rng).as_matrix()
        parts += [rng.normal(size=(n, 3)) * 0.3, rot[:, :, 0], rot[:, :, 1], rng.uniform(-3, 0, (n, 1))]
    return np.concatenate(parts, 1).astype(np.float32)


def _smart_resize(height, width, factor=28, min_pixels=4 * 28 * 28, max_pixels=16384 * 28 * 28):
    """Copy of `smart_resize` from qwen_vl_utils 0.0.11 (the pinned version), used when it is not installed."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar, w_bar = math.floor(height / beta / factor) * factor, math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar, w_bar = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


@pytest.fixture(scope="module")
def upstream():
    """Import the pinned wall-x loader, stubbing only module-level imports that these tests never call."""
    if not (WALL_X / "wall_x").is_dir():
        pytest.skip("wall-x source checkout is not present")
    pytest.importorskip("numba")
    pytest.importorskip("transformers")
    stubs = {}
    if importlib.util.find_spec("lerobot") is None:
        for name in ("lerobot", "lerobot.datasets", "lerobot.datasets.lerobot_dataset"):
            stubs[name] = types.ModuleType(name)
        stubs["lerobot.datasets.lerobot_dataset"].LeRobotDataset = object
        stubs["lerobot.datasets.lerobot_dataset"].LeRobotDatasetMetadata = object
    if importlib.util.find_spec("qwen_vl_utils") is None:
        for name in ("qwen_vl_utils", "qwen_vl_utils.vision_process"):
            stubs[name] = types.ModuleType(name)
        stubs["qwen_vl_utils.vision_process"].__dict__.update(
            smart_resize=_smart_resize, IMAGE_FACTOR=28, MIN_PIXELS=4 * 28 * 28, MAX_PIXELS=16384 * 28 * 28)
    sys.path.insert(0, str(WALL_X))
    sys.modules.update(stubs)
    try:
        yield types.SimpleNamespace(loader=importlib.import_module("wall_x.data.backends.lerobot.loader"),
                                    utils=importlib.import_module("wall_x.data.backends.lerobot.utils"),
                                    geometry=importlib.import_module("wall_x._vendor.x2robot_utils.geometry"),
                                    config=importlib.import_module("wall_x.config.loader"))
    finally:
        for name in stubs:
            sys.modules.pop(name, None)
        sys.path.remove(str(WALL_X))


def relative(upstream, action, state, dof=RUNTIME_DOF):
    """Apply wall-x's training transform, `PreprocessedDataset._to_relative_action`."""
    owner = types.SimpleNamespace(_dof_config=dof)
    return upstream.loader.PreprocessedDataset._to_relative_action(owner, action, state)


def test_layout_round_trip_stores_rotation_rows():
    values = canonical(np.random.default_rng(0), 64)
    native = wall.to_wall(values)
    for start in (0, 10):
        rot = np.stack([values[:, start + 3:start + 6], values[:, start + 6:start + 9],
                        np.cross(values[:, start + 3:start + 6], values[:, start + 6:start + 9])], -1)
        np.testing.assert_allclose(native[:, start + 3:start + 9], rot[:, :2, :].reshape(-1, 6), atol=1e-6)
    np.testing.assert_allclose(wall.from_wall(native), values, atol=1e-6)
    np.testing.assert_allclose(wall.from_wall(wall.to_wall(values[0])), values[0], atol=1e-6)


@pytest.mark.parametrize("dof", [RUNTIME_DOF, SAVED_DOF])
def test_inverse_matches_upstream_relative_transform(upstream, dof):
    """RPS inverts wall-x's relative transform for either key order of the DOF config."""
    rng = np.random.default_rng(1)
    action, state = wall.to_wall(canonical(rng, 32)), wall.to_wall(canonical(rng, 1))[0]
    rel = relative(upstream, action, state, dof)
    np.testing.assert_allclose(wall.absolute_from_relative(rel, state, dof), action, atol=1e-5)
    # The rotation inverse also agrees with wall-x's own compose helper.
    for start in (3, 13):
        composed = upstream.geometry.compose_state_and_delta_to_abs_6d(
            rel[:, start:start + 6].astype(np.float64), state[start:start + 6].astype(np.float64))
        np.testing.assert_allclose(wall.absolute_from_relative(rel, state, dof)[:, start:start + 6],
                                   composed, atol=1e-5)
    rot = upstream.loader._compute_delta_from_state_and_abs_rot(action[:, 3:9].astype(np.float64),
                                                                state[3:9].astype(np.float64))
    np.testing.assert_allclose(rel[:, 3:9], rot, atol=1e-6)


def test_rps_chunk_is_anchor_xyz_with_absolute_rotation_and_gripper(upstream):
    rng = np.random.default_rng(2)
    target, state = canonical(rng, 32), canonical(rng, 1)[0]
    chunk = wall.rps_chunk(relative(upstream, wall.to_wall(target), wall.to_wall(state)), state)
    for start in (0, 10):
        np.testing.assert_allclose(chunk[:, start:start + 3], target[:, start:start + 3] - state[start:start + 3],
                                   atol=1e-5)
        np.testing.assert_allclose(chunk[:, start + 3:start + 10], target[:, start + 3:start + 10], atol=1e-5)
    plan = absolute_plan(chunk, state)
    np.testing.assert_allclose(plan["left_ee_pos"], target[:, 0:3], atol=1e-5)
    np.testing.assert_allclose(Rotation.from_rotvec(plan["right_ee_aa"]).as_matrix()[:, :, 0],
                               target[:, 13:16], atol=1e-5)


def test_predict_sample_maps_fake_model_output():
    """The model's output is cut to the action columns and the execution horizon and converted to an RPS
    chunk; a mismatched action width fails."""
    rng = np.random.default_rng(3)
    state, rel = canonical(rng, 1)[0], wall.to_wall(canonical(rng, 32))  # Any valid row-6D chunk.
    calls = {}

    class Model:
        def generate_flow_action(self, **kwargs):
            calls.update(kwargs)
            tail = torch.full((32, 6), 7.0)  # Output for the virtual action_padding block; must be dropped.
            return {"predict_action": torch.cat([torch.from_numpy(rel), tail], -1)[None]}

    # Assemble the runtime by hand instead of loading a checkpoint.
    runtime = wall.Wall.__new__(wall.Wall)
    runtime.model, runtime.horizon, runtime.action_dim, runtime.execution_horizon = Model(), 32, 26, 30
    runtime.batch = lambda sample: {"input_ids": "batch"}
    out = runtime.predict_sample(dict(state=state, images={}, prompt="p"))
    assert out.shape == (30, 20) and out.dtype == np.float32
    np.testing.assert_allclose(out, wall.rps_chunk(rel, state)[:30])
    assert calls["action_horizon"] == 32 and calls["action_dim"] == 26 and calls["input_ids"] == "batch"
    runtime.action_dim = 20
    with pytest.raises(ValueError, match="action shape"):
        runtime.predict_sample(dict(state=state, images={}, prompt="p"))


def test_training_item_matches_loader_preprocessing(upstream):
    """A serving sample passed through wall-x's own preprocessing gives the training prompt layout,
    resized images and state."""
    train = upstream.config.load_config(str(ROOT / "configs/upstream/wall.yaml"))
    flat, lerobot, dataload = wall.training_data(train)
    assert dataload["action_horizon"] == 33 and flat["dof_total_dim"] == 26 and flat["agent_pos_total_dim"] == 26
    source = wall.Observation(list(dataload["key_mappings"]["camera"]))
    dataset = upstream.loader.PreprocessedDataset(source, flat, None, dataload, lerobot, test_only=True)
    rng = np.random.default_rng(4)
    state = canonical(rng, 1)[0]
    images = {c: rng.integers(0, 256, (1, 224, 308, 3), dtype=np.uint8) for c in ("ego", "wrist_left", "wrist_right")}
    prompt = "Pick banana, banana, apple in this order and pack them into the bag."
    source.set(dict(state=state, images=images, prompt=prompt), ["ego", "wrist_left", "wrist_right"], 32)
    item = dataset[0]
    views = " ".join(f"{v}: <|vision_start|><|image_pad|><|vision_end|>"
                     for v in ("face_view", "left_wrist_view", "right_wrist_view"))
    assert item["text"] == (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\nObservation: {views}\nInstruction: {prompt}\n"
        "Predict the next action in robot action.\nProprioception: <|propri|>\n<|im_end|>\n"
        "<|im_start|>assistant\n<|action_fast|><|im_end|>\n" + "<|action|>" * 32)
    # DataCollator strips the FAST slot when no action tokenizer is configured.
    assert upstream.utils.replace_action_token([item["text"]], None, None)[0].endswith(
        "<|im_start|>assistant\n" + "<|action|>" * 32)
    # Images are resized to 448 pixels wide, then snapped to multiples of 28 by smart_resize.
    for camera, resized in zip(("ego", "wrist_left", "wrist_right"), item["image_inputs"], strict=True):
        expected = Image.fromarray(images[camera][0]).resize((448, 325)).resize((448, 336))
        assert resized.size == (448, 336) and np.array_equal(np.asarray(resized), np.asarray(expected))
    np.testing.assert_array_equal(item["agent_pos"].numpy(), wall.to_wall(state))
    placeholder = item["action"].numpy()  # Relative form of staying at the state; it only sets dof_mask.
    assert placeholder.shape == (32, 20) and np.isfinite(placeholder).all()
    np.testing.assert_allclose(placeholder[:, 3:9], np.tile([1, 0, 0, 0, 1, 0], (32, 1)), atol=1e-6)


def test_asset_paths_expand_and_fail_loudly(tmp_path, monkeypatch):
    """Asset paths resolve relative to a base folder or through environment variables, and missing files
    or unset variables raise."""
    (tmp_path / "native-0.yaml").write_text("x")
    monkeypatch.setenv("WALL_TEST_DIR", str(tmp_path))
    assert wall.asset(tmp_path, "native-0.yaml") == (tmp_path / "native-0.yaml").resolve()
    assert wall.asset("/elsewhere", "${WALL_TEST_DIR}/native-0.yaml") == (tmp_path / "native-0.yaml").resolve()
    with pytest.raises(FileNotFoundError):
        wall.asset(tmp_path, "missing.yaml")
    with pytest.raises(ValueError, match="environment"):
        wall.asset(tmp_path, "${WALL_TEST_UNSET_VARIABLE}/native-0.yaml")
