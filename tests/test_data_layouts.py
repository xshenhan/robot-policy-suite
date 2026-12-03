"""The action-space table, shared geometry, episode tails, instructions, camera checks and prepared layouts."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robot_policy_suite.config import write_json
from robot_policy_suite.data import action_spaces, actions, geometry, prepared, spaces, xr1
from robot_policy_suite.data.instructions import episode_prompt

CAMERAS = ["ego", "wrist_left", "wrist_right"]


def test_one_table_names_every_action_space_and_one_error():
    assert set(action_spaces.SPACES) == {actions.SCHEMA, xr1.SCHEMA, *spaces.SCHEMAS}
    assert action_spaces.dimensions(xr1.SCHEMA) == (xr1.ACTION_DIM, xr1.STATE_DIM)
    for name in spaces.SCHEMAS:
        assert action_spaces.dimensions(name) == spaces.dimensions(name)
    assert actions.dimensions() == (20, 20)
    for call in (lambda: actions.dimensions("ee_relative"), lambda: spaces.parse("ee_relative")):
        with pytest.raises(ValueError, match=r"Unknown action space 'ee_relative' in data.action_schema"):
            call()
    with pytest.raises(ValueError, match="not a joint/end-effector action space"):
        spaces.parse(xr1.SCHEMA)


def test_geometry_packs_ee20_once_for_every_layout():
    """Every reader packs the same 20-D end-effector vector: position, two rotation columns and gripper."""
    n = 5
    rotations = Rotation.from_euler("xyz", np.random.default_rng(0).normal(size=(n, 3))).as_matrix()
    container = {}
    for side, sign in (("left", 1), ("right", -1)):
        container[f"{side}_ee_pos"] = (sign * np.arange(n * 3).reshape(n, 3) / 10).tolist()
        container[f"{side}_ee_rotm"] = (rotations if sign > 0 else rotations.transpose(0, 2, 1)).reshape(n, 9).tolist()
        container[f"{side}_gripper_pos"] = [[sign * i] for i in range(n)]
    ee = geometry.ee20(container)
    np.testing.assert_array_equal(ee, actions.sequence(container))
    np.testing.assert_array_equal(ee[3], actions.vector(container, 3))
    np.testing.assert_allclose(ee[:, 3:6], rotations[:, :, 0], atol=1e-7)
    np.testing.assert_array_equal(geometry.ee20_from_poses(xr1.poses(container)), ee)
    # Both rotation readers agree; only the strict one rejects a degenerate vector.
    np.testing.assert_allclose(actions.matrix_from_6d(ee[:, 3:9]), spaces._rotm(ee[:, 3:9]), atol=1e-6)
    with pytest.raises(ValueError, match="Degenerate"):
        actions.matrix_from_6d(np.zeros(6))
    assert np.isfinite(geometry.matrix_from_rot6d(np.zeros(6))).all()


def test_tail_policy_is_explicit():
    """Targets past the episode end repeat the last frame and are flagged as not real; only known tail
    policies are accepted."""
    frames, real = actions.target_frames(8, 4, 10)
    assert frames.tolist() == [8, 9, 9, 9] and real.tolist() == [True, True, False, False]
    assert actions.tail_policy({}) == "complete" and actions.tail_policy({"tail_policy": "masked_repeat"})
    with pytest.raises(ValueError, match="data.tail_policy"):
        actions.tail_policy({"tail_policy": "masked-repeat"})


def test_both_instruction_layouts_and_a_clear_error():
    """The XR1 prompt source reads one whole-episode instruction and rejects other layouts clearly."""
    converter = {"instruction": {"general": {"instruction": [" pick up the cup "]}}}
    assert episode_prompt(converter, {"prompt_source": "xr1"}, "task") == "pick up the cup"
    with pytest.raises(ValueError, match="one whole-episode instruction"):
        episode_prompt({"instruction": {"general": {"instruction": ["a", "b"]}}}, {"prompt_source": "xr1"}, "t")
    with pytest.raises(ValueError, match="reads the episode's instruction as"):
        episode_prompt({"instruction": "pick"}, {"prompt_source": "xr1"}, "t")


@pytest.mark.parametrize("name, engine, cameras, message", [
    ("pi05", "openpi_pytorch", ["front", "wrist_left", "wrist_right"], "OpenPI reads exactly the cameras"),
    ("lingbot", None, ["wrist_left", "ego", "wrist_right"], "LingBot exports map the cameras"),
    ("xr1", None, ["wrist_left", "ego", "wrist_right"], r"XR1 reads exactly the cameras .* \(in this order\)"),
])
def test_fixed_camera_names_fail_before_preparing(tmp_path, name, engine, cameras, message):
    cfg = dict(task="t", prompt="p", data=dict(action_schema="ee6d20_anchor", cameras=cameras),
               policy=dict(name=name, horizon=40, **({"engine": engine} if engine else {})), train=dict(seed=0))
    with pytest.raises(ValueError, match=message):
        prepared.prepare(cfg, tmp_path / "prep")
    assert not (tmp_path / "prep").exists()


def joint_episode(ep, file):
    """Add joint readings and an XR1-style instruction to the fixture episode, without waist or base."""
    for group in ("proprios", "actions"):
        for side in ("left", "right"):
            ep[group][f"{side}_arm_joint"] = [[0.01 * i + j for j in range(6)] for i in range(ep["num_frames"])]
    ep["instruction"] = {"general": {"instruction": ["Pick banana."]}}
    write_json(file, ep)


def test_openpi_jax_prepares_xr1_layout_arrays(episode, tmp_path):
    """OpenPI JAX preparation writes XR1-layout arrays and samples the state, action chunk and prompt."""
    from robot_policy_suite.data.openpi import OpenPIDataset
    ep, file, cfg = episode
    joint_episode(ep, file)
    cfg["data"].update(image_size=[16, 16], prompt_source="xr1")
    cfg.update(policy=dict(name="pi0", engine="openpi_jax", horizon=4), train=dict(seed=0, max_steps=1))
    out = prepared.prepare(cfg, tmp_path / "prep")
    manifest = json.loads((out / "manifest.json").read_text())
    array = np.load(manifest["episodes"][0]["array_path"])
    assert array.shape == (ep["num_frames"], 112) and np.all(array[:, 16] == 0)  # Zero waist where none was recorded.
    # Past the episode end the last target repeats, unmasked (tail policy `repeat`).
    sample = OpenPIDataset(out / "manifest.json", actions.SCHEMA, 4, (16, 16))[10]
    np.testing.assert_allclose(sample["observation.state"], actions.vector(ep["proprios"], 10), atol=1e-7)
    np.testing.assert_allclose(sample["action"], actions.sequence(ep["actions"])[[10, 11, 11, 11]], atol=1e-7)
    assert sample["prompt"] == "Pick banana."


def test_parity_gate_is_opt_in_and_names_what_it_needs(episode, tmp_path):
    ep, file, cfg = episode
    joint_episode(ep, file)
    cfg["data"]["reference"] = {}
    cfg.update(policy=dict(name="pi0", engine="openpi_jax", horizon=30), train=dict(seed=0, max_steps=1))
    with pytest.raises(ValueError, match="needs data.reference .* and data.source_manifest"):
        prepared.prepare(cfg, tmp_path / "prep")


def test_lerobot_export_is_generic_and_wall_lingbot_conventions_are_shared(episode, tmp_path):
    """The LeRobot export carries no RPS-specific files, and LingBot shares one robot config per space."""
    from robot_policy_suite.data.export import lerobot, wall_lingbot, wall_lingbot_spaces
    from robot_policy_suite.data.manifest import create
    ep, file, cfg = episode
    cfg["policy"] = dict(name="act", horizon=4)
    cfg["data"].update(image_size=[16, 16], robot_type="my_dual_arm")
    create(cfg, tmp_path / "manifest.json", 4)
    output = lerobot.export(cfg, tmp_path / "manifest.json", tmp_path / "lerobot")
    marker = json.loads((output / "RPS_EXPORT.json").read_text())
    assert "horizon" not in marker["contract"] and marker["contract"]["format"] == "lerobot"
    assert not (output / "rps_modality.py").exists() and not (output / "meta/modality.json").exists()
    assert json.loads((output / "meta/info.json").read_text())["robot_type"] == "my_dual_arm"
    # The ee6d20_anchor LingBot config equals the ee_rel one: the export is absolute and the loader
    # subtracts the anchor once.
    robot = wall_lingbot_spaces.lingbot_robot("ee_rel", "/n.json")
    assert wall_lingbot.robot_config("ee", True, "/n.json") == robot
    assert set(wall_lingbot.WALL_ROTATION) == {"rows", "columns"}
    cfg["data"]["action_schema"] = "ee_rel"
    with pytest.raises(ValueError, match="joint/end-effector spaces are exported"):
        lerobot.export(cfg, tmp_path / "manifest.json", tmp_path / "other")


def test_prepare_compiles_space_arrays_without_flag(episode, tmp_path):
    """A joint/end-effector action space gets its arrays prepared without an opt-in flag."""
    ep, file, cfg = episode
    joint_episode(ep, file)
    cfg["data"].update(action_schema="ee_rel", image_size=[16, 16])
    cfg.update(policy=dict(name="pi0", engine="openpi_jax", horizon=4), train=dict(seed=0, max_steps=1))
    output = prepared.prepare(cfg, tmp_path / "prepared")
    manifest = json.loads((output / "manifest.json").read_text())
    array = np.load(manifest["episodes"][0]["array_path"])
    assert array.shape == (ep["num_frames"], 68)


