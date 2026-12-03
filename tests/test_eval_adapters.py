"""NumPy checks for the XR1, WALL and LingBot open-loop evaluation adapters (no model weights)."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_spaces import trajectory
from test_wall_lingbot_spaces import HORIZON, native_chunk

from robot_policy_suite.data import spaces, xr1
from robot_policy_suite.data.export.wall_lingbot_spaces import lingbot_robot, vectors, wall_layout
from robot_policy_suite.evaluation import open_loop as action_spaces
from robot_policy_suite.methods.lingbot import runtime as lingbot
from robot_policy_suite.methods.wall import runtime as wall


def xr1_episode(n=40, seed=0):
    """Return an `n`-frame random-walk XR1 array for both arms, with large rotations."""
    rng = np.random.default_rng(seed)
    groups = {}
    for group in ("proprios", "actions"):
        container = {"waist_pos": np.zeros((n, 1))}
        for side in ("left", "right"):
            container[f"{side}_arm_joint"] = np.cumsum(rng.normal(0, .02, (n, 6)), 0)
            container[f"{side}_gripper_pos"] = rng.uniform(-3, 0, (n, 1))
            container[f"{side}_ee_pos"] = np.cumsum(rng.normal(0, .005, (n, 3)), 0)
            # Large rotations, including ones near pi from the anchor.
            container[f"{side}_ee_rotm"] = Rotation.from_rotvec(np.cumsum(rng.normal(0, .3, (n, 3)), 0)).as_matrix().reshape(n, 9)
        groups[group] = container
    return xr1.snapshot(groups)


def test_xr1_decode_inverts_encode_and_matches_end_effector_layout():
    """Decoding recovers the recorded action poses, and the end-effector view uses RPS's 20-column layout."""
    # Columns 60:86 of the XR1 array hold the state pose and 86:112 the action pose, 13 columns per arm.
    array = xr1_episode()
    for anchor in (0, 7, 25):
        _, action, mask = xr1.sample(array, anchor, 30)
        steps = int(mask[:, 0].sum())
        poses = xr1.decode(array[anchor, 60:86], action)
        np.testing.assert_allclose(poses[:steps], array[anchor:anchor + steps, 86:112], atol=2e-5)
        ee = xr1.end_effector(poses)
        assert ee.shape == (30, 20)
        for side, start in ((0, 0), (13, 10)):
            rotation = array[anchor:anchor + steps, 86 + side + 3:86 + side + 12].reshape(-1, 3, 3)
            np.testing.assert_allclose(ee[:steps, start:start + 3], array[anchor:anchor + steps, 86 + side:89 + side], atol=2e-5)
            np.testing.assert_allclose(ee[:steps, start + 3:start + 6], rotation[:, :, 0], atol=2e-5)
            np.testing.assert_allclose(ee[:steps, start + 6:start + 9], rotation[:, :, 1], atol=2e-5)
            np.testing.assert_allclose(ee[:steps, start + 9], array[anchor:anchor + steps, 86 + side + 12], atol=2e-5)
    with pytest.raises(ValueError, match="26"):
        xr1.decode(np.zeros(20), np.zeros((30, 14)))


def test_xr1_scoring_reports_end_effector_errors_and_hold_baseline():
    array = xr1_episode(seed=1)
    state, action, mask = xr1.sample(array, 5, 30)
    pose = array[5, 60:86]
    valid = mask.any(-1).astype(bool)
    target = action_spaces.absolute(xr1.SCHEMA, state, action, pose)
    exact = action_spaces.errors(xr1.SCHEMA, action_spaces.absolute(xr1.SCHEMA, state, action, pose), target, valid)
    assert set(exact) == {f"{s}/{k}" for s in ("left", "right") for k in ("position_mm", "rotation_deg", "gripper")}
    assert all(v.max() < 1e-2 for v in exact.values())
    shifted = action.copy()
    shifted[:, 0] += 0.01  # 1 cm along the left end-effector x axis.
    moved = action_spaces.errors(xr1.SCHEMA, action_spaces.absolute(xr1.SCHEMA, state, shifted, pose), target, valid)
    np.testing.assert_allclose(moved["left/position_mm"], 10, atol=1e-2)
    held = action_spaces.hold(xr1.SCHEMA, state, pose, 30)
    np.testing.assert_allclose(held[0], xr1.end_effector(pose), atol=0)
    baseline = action_spaces.errors(xr1.SCHEMA, held, target, valid)
    expected = np.linalg.norm(array[5:35, 86:89] - array[5, 60:63], axis=-1) * 1000
    np.testing.assert_allclose(baseline["left/position_mm"], expected[:valid.sum()], atol=1e-2)


def test_xr1_defaults_fill_only_missing_policy_fields():
    from robot_policy_suite.methods.xr1.runtime import defaults
    cfg = defaults(dict(policy=dict(name="xr1", execution_horizon=20)))
    assert cfg["policy"] == dict(name="xr1", horizon=30, execution_horizon=20, n_obs_steps=1)


def test_xr1_space_layout_matches_the_training_plugin():
    """The serving runtime builds the same 60-D state, action mask and prompt as the XR1 training plugin."""
    from robot_policy_suite.data.xr1_native import space_sample
    from robot_policy_suite.methods.xr1 import runtime as runtime
    array = trajectory(n=40, seed=2)
    for schema in spaces.SCHEMAS:
        state, _, _ = spaces.sample(array, 3, 30, schema)
        state60, _, mask60 = space_sample(array, 3, 30, schema)
        np.testing.assert_array_equal(runtime.state60(schema, state), state60)
        np.testing.assert_array_equal(runtime.action_mask(schema, 30), mask60)
        assert runtime.layout(schema)[0] == sorted(np.flatnonzero(mask60[0]).tolist())
    assert runtime.layout(xr1.SCHEMA)[0] == xr1.XR1_ACTION_INDICES
    with pytest.raises(ValueError, match="60D"):
        runtime.state60(xr1.SCHEMA, np.zeros(14))
    turns = runtime.conversation("pick up the object")
    assert turns[0]["value"].endswith("Generate robot actions for the task:\npick up the object /no_cot")
    assert turns[0]["value"].count("<image>") == 3 and turns[1] == {"from": "gpt", "value": "<cot></cot>"}


@pytest.mark.parametrize("schema", spaces.SCHEMAS)
def test_wall_space_chunk_inverts_the_loader_target(schema):
    """The loader's training target at every anchor maps back to the RPS action.

    For delta schemas, only steps k >= 1 are compared after the first anchor, as in the export.
    """
    array = trajectory(n=9, seed=3)
    _, mode = spaces.parse(schema)
    state_native, _ = vectors(array, schema, "wall")
    assert wall.layouts(schema)[0] == {k: v for k, v in wall_layout(schema)[0].items() if k != "action_padding"}
    for anchor in range(len(array)):
        state, expected, mask = spaces.sample(array, anchor, HORIZON, schema)
        np.testing.assert_array_equal(state_native[anchor], state)
        actual = wall.space_chunk(native_chunk(array, schema, "wall", anchor), state, schema)
        rows = mask[:, 0].astype(bool)
        if mode == "delta" and anchor:
            rows[0] = False
        np.testing.assert_allclose(actual[rows], expected[rows], atol=2e-5)


def test_wall_predict_sample_returns_the_space_action():
    """A WALL model trained on an action space returns that space's actions for the client."""
    torch = pytest.importorskip("torch")
    from test_wall_lingbot_spaces import wall_relative
    array = trajectory(n=40, seed=4)
    state, expected, _ = spaces.sample(array, 2, 32, "ee_rel")
    states, actions = vectors(array, "ee_rel", "wall")
    native = wall_relative(actions[2:34], states[2], wall_layout("ee_rel")[0])

    class Model:
        def generate_flow_action(self, **kwargs):
            tail = np.full((32, 6), 7.0, np.float32)  # Output for the virtual action_padding block; must be dropped.
            return {"predict_action": torch.from_numpy(np.concatenate([native, tail], -1))[None]}

    runtime = wall.Wall.__new__(wall.Wall)
    runtime.model, runtime.horizon, runtime.action_dim, runtime.execution_horizon = Model(), 32, 26, 30
    runtime.schema = "ee_rel"
    runtime.batch = lambda sample: {}
    out = runtime.predict_sample(dict(state=state, images={}, prompt="p"))
    assert out.shape == (30, 20)
    np.testing.assert_allclose(out, expected[:30], atol=2e-5)


@pytest.mark.parametrize("schema", spaces.SCHEMAS)
def test_lingbot_space_action_maps_the_restored_chunk(schema):
    """LingBot's unapply restores the exported action rows (absolute values, or per-frame steps for delta
    schemas), and `space_action` maps them back to the RPS action."""
    array = trajectory(n=9, seed=5)
    kind, mode = spaces.parse(schema)
    state_native, action_native = vectors(array, schema, "lingbot")
    for anchor in range(len(array) - HORIZON + 1):
        state, expected, _ = spaces.sample(array, anchor, HORIZON, schema)
        restored = action_native[anchor:anchor + HORIZON]
        actual = lingbot.space_action(restored, state, schema, HORIZON)
        rows = np.ones(HORIZON, bool)
        if mode == "delta" and anchor:
            rows[0] = False
        np.testing.assert_allclose(actual[rows], expected[rows], atol=2e-5)
        obs = lingbot.observation(dict(state=state, images={}, prompt="p"), [], schema)
        np.testing.assert_allclose(obs["observation.state"], state_native[anchor], atol=1e-6)
    with pytest.raises(ValueError, match="shape"):
        lingbot.space_action(np.zeros((HORIZON, 15)), state, schema, HORIZON)


@pytest.mark.parametrize("schema", ["joint_rel", "ee6d20_anchor"])
def test_lingbot_resolves_export_assets_and_validates(tmp_path, schema):
    """Serving finds the training config, robot config, statistics and base model of a LingBot run."""
    import json

    import yaml
    dataset, train_dir = tmp_path / "native_data", tmp_path / "train"
    (dataset / "robot_configs").mkdir(parents=True)
    train_dir.mkdir()
    (tmp_path / "qwen3-vl4b").mkdir()
    robot = lingbot_robot("joint_rel" if schema == "joint_rel" else "ee_rel", dataset / "normalize.json")
    (dataset / "robot_configs/rps.yaml").write_text(yaml.safe_dump(robot, sort_keys=False))
    stats = {"norm_stats": {"action.arm.position": dict(mean=[0.0] * 12), "action.effector.position": dict(mean=[0.0] * 2),
                            "observation.state.arm.position": dict(mean=[0.0] * 12),
                            "observation.state.effector.position": dict(mean=[0.0] * 2)}}
    if schema == "ee6d20_anchor":
        stats = {"norm_stats": {k: dict(mean=[0.0] * w) for k, w in lingbot.WIDTHS.items()}}
    (dataset / "normalize.json").write_text(json.dumps(stats))
    train = dict(model=dict(tokenizer_path=str(tmp_path / "qwen3-vl4b")),
                 data=dict(cameras=list(lingbot.CAMERAS.values())), train=dict(chunk_size=50))
    (train_dir / "lingbotvla_cli.yaml").write_text(yaml.safe_dump(train))
    (tmp_path / "hf").mkdir()
    (tmp_path / "hf/EXPORT_COMPLETE.json").write_text("{}")
    cfg = dict(policy=dict(name="lingbot", horizon=50, execution_horizon=30),
               data=dict(cameras=list(lingbot.CAMERAS), action_schema=schema),
               upstream=dict(lingbot=dict(dataset=str(dataset), config="unused.yaml")))
    paths = lingbot.assets(cfg, train_dir)
    assert paths == dict(train_config=train_dir / "lingbotvla_cli.yaml", robot_config=dataset / "robot_configs/rps.yaml",
                         norm_stats=dataset / "normalize.json", base_model=tmp_path / "qwen3-vl4b")


def test_lingbot_predict_sample_with_fake_server():
    array = trajectory(n=60, seed=6)
    _, action_native = vectors(array, "ee_rel", "lingbot")
    state, expected, _ = spaces.sample(array, 3, 50, "ee_rel")

    class Server:
        def infer(self, obs):
            assert obs["observation.state"].shape == (16,)
            return {"action": action_native[3:53]}

    model = lingbot.Lingbot.__new__(lingbot.Lingbot)
    model.cfg = dict(data=dict(cameras=[], action_schema="ee_rel"), policy=dict(execution_horizon=30))
    model.server = Server()
    np.testing.assert_allclose(model.predict_sample(dict(state=state, images={}, prompt="p")), expected[:30], atol=2e-5)
