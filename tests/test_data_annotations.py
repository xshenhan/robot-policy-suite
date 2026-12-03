"""Episode metadata checks during manifest creation, and the stats reference in exported recipes."""

import json

import pytest

from robot_policy_suite.data import manifest


def test_expected_camera_type_applies_to_retained_episodes(episode, tmp_path):
    recorded, path, cfg = episode
    recorded["meta"] = {"camera_type": "rectified"}
    path.write_text(json.dumps(recorded))
    # Three frames is shorter than the horizon of 4, so this episode is dropped before its
    # mismatching camera type would matter.
    short = path.with_name("short.json")
    short.write_text(json.dumps(dict(recorded, num_frames=3, meta={"camera_type": "fisheye"})))
    cfg["data"]["expected_camera_type"] = "rectified"
    result = manifest.create(cfg, tmp_path / "manifest.json", 4)
    assert [row["path"] for row in result["episodes"]] == [str(path)]
    cfg["data"]["expected_camera_type"] = "fisheye"
    with pytest.raises(ValueError, match=r"ep.json.*camera_type 'rectified'.*data.expected_camera_type 'fisheye'"):
        manifest.create(cfg, tmp_path / "manifest.json", 4)


def test_lingbot_space_export_uses_run_stats_placeholder(joint_episode, tmp_path):
    """The exported recipe refers to the normalization stats of the training run, not a fixed file."""
    import yaml

    from robot_policy_suite.data.export.wall_lingbot_spaces import export

    cfg = dict(task="test", prompt="Pick", policy=dict(horizon=4), data=dict(
        roots=[str(joint_episode / "source")], action_schema="joint_rel", fps=30,
        cameras=["ego", "wrist_left", "wrist_right"], image_size=[16, 16]))
    manifest_path = tmp_path / "prepared/manifest.json"
    manifest.create(cfg, manifest_path, 4)
    output = export(cfg, manifest_path, tmp_path / "lingbot", "lingbot")
    recipe = yaml.safe_load((output / "robot_configs/rps.yaml").read_text())
    assert recipe["norm_stats"] == "<run>/normalize.json"
