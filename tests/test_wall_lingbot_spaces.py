"""WALL and LingBot exports of the six joint and end-effector action spaces.

`wall_relative` and `lingbot_relative` restate the upstream loader transforms at the pinned revisions
(wall-x ce2a1ae `PreprocessedDataset._to_relative_action`; lingbot-vla-v2 be969b8
`FeatureTransform.convert_features/apply` with `relative_pose_quaternion`).
"""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from test_spaces import trajectory

from robot_policy_suite.data import spaces
from robot_policy_suite.data.export.wall_lingbot import RUN_NORM_STATS, convert_vectors
from robot_policy_suite.data.export.wall_lingbot_spaces import lingbot_robot, vectors, wall_layout

HORIZON = 5


def wall_rows(six):
    """Rebuild rotation matrices like wall-x `so3_to_matrix_batch_nb`: Gram-Schmidt over the two stored rows."""
    r1 = six[..., :3] / (np.linalg.norm(six[..., :3], axis=-1, keepdims=True) + 1e-12)
    r2 = six[..., 3:6] - np.sum(r1 * six[..., 3:6], -1, keepdims=True) * r1
    r2 = r2 / (np.linalg.norm(r2, axis=-1, keepdims=True) + 1e-12)
    return np.stack([r1, r2, np.cross(r1, r2)], axis=-2)


def wall_relative(action, state, dof_config):
    """Apply wall-x's relative transform to the DOF blocks whose key contains "relative"."""
    parts, cur = [], 0
    for key, dim in dof_config.items():
        if key == "action_padding":
            continue
        value, anchor = action[:, cur:cur + dim], state[cur:cur + dim]
        if "relative" not in key:
            parts.append(value)
        elif "rotation" in key:
            parts.append((wall_rows(value) @ wall_rows(anchor).T)[:, :2, :].reshape(-1, 6))  # R_abs @ R_state^T.
        else:
            parts.append(value - anchor)
        cur += dim
    return np.concatenate(parts, 1)


def quat_mul(a, b):
    """Hamilton product of quaternions stored as (x, y, z, w)."""
    x1, y1, z1, w1 = np.moveaxis(a, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(b, -1, 0)
    return np.stack([w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2,
                     w1*z2 + x1*y2 - y1*x2 + z1*w2, w1*w2 - x1*x2 - y1*y2 - z1*z2], -1)


def lingbot_relative(action, state, robot):
    """Gather each feature's source slices, then subtract the state as `FeatureTransform.apply` does."""
    def gather(vector, group, name):
        info = next(entry[name] for entry in robot[group] if name in entry)
        return np.concatenate([vector[..., s["start"]:s["end"]] for item in info["origin_keys"] for s in item.values()], -1)

    out = {}
    for entry in robot["actions"]:
        (name, info), = entry.items()
        value = gather(action, "actions", name)
        if info["subtract_state"]:
            anchor = gather(state, "states", name.replace("action.", "observation.state."))
            if info.get("relative_type", "quaternion_local") in ("quaternion", "quaternion_world", "quaternion_local"):
                # Per 7-wide pose: position minus state, and conj(q_state) * q_action with w kept non-negative.
                parts = []
                for s in range(0, value.shape[-1], 7):
                    sq = anchor[s + 3:s + 7] / np.linalg.norm(anchor[s + 3:s + 7])
                    aq = value[:, s + 3:s + 7] / np.linalg.norm(value[:, s + 3:s + 7], axis=-1, keepdims=True)
                    q = quat_mul(sq * [-1, -1, -1, 1], aq)
                    parts += [value[:, s:s + 3] - anchor[s:s + 3], q * np.where(q[:, 3:] < 0, -1, 1)]
                value = np.concatenate(parts, -1)
            else:
                value = value - anchor
        out[name] = value
    return out


def native_chunk(array, schema, backend, anchor):
    """Return what the upstream loader trains on: LeRobot clamps indices to the episode, then transforms."""
    state, action = vectors(array, schema, backend)
    chunk = action[np.minimum(np.arange(anchor, anchor + HORIZON), len(action) - 1)]
    if backend == "wall":
        return wall_relative(chunk, state[anchor], wall_layout(schema)[0])
    return lingbot_relative(chunk, state[anchor], lingbot_robot(schema, "normalize.json"))


def rps_as_native(values, schema, backend):
    """Convert an RPS chunk to the backend's feature layout for comparison."""
    kind, _ = spaces.parse(schema)
    if backend == "wall":
        return values
    if kind == "joint":
        return {"action.arm.position": values[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]],
                "action.effector.position": values[:, [6, 13]]}
    native = convert_vectors(values, "lingbot")
    return {"action.end.position": native[:, :14], "action.effector.position": native[:, 14:]}


def assert_close(actual, expected, rows):
    """Compare two arrays, or two dicts of arrays, on the selected rows."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            np.testing.assert_allclose(actual[key][rows], expected[key][rows], atol=2e-5)
    else:
        np.testing.assert_allclose(actual[rows], expected[rows], atol=2e-5)


@pytest.mark.parametrize("backend", ["wall", "lingbot"])
@pytest.mark.parametrize("schema", spaces.SCHEMAS)
def test_upstream_transform_reproduces_rps_spaces(schema, backend):
    """The upstream training transforms reproduce every RPS action space at every anchor."""
    array = trajectory(n=9, seed=3)
    _, mode = spaces.parse(schema)
    for anchor in range(len(array)):
        _, expected, mask = spaces.sample(array, anchor, HORIZON, schema)
        valid = mask[:, 0].astype(bool)
        actual = native_chunk(array, schema, backend, anchor)
        expected = rps_as_native(expected, schema, backend)
        if mode != "delta" or anchor == 0:
            assert_close(actual, expected, valid)
            continue
        # Per-frame deltas: k >= 1 match exactly; k = 0 is a[t] against the previous target a[t-1],
        # where RPS uses the measured state s[t].
        rows = valid.copy()
        rows[0] = False
        assert_close(actual, expected, rows)
        kind, _ = spaces.parse(schema)
        columns = spaces.JOINT if kind == "joint" else spaces.EE
        targets = array[anchor - 1:anchor + 1, spaces.WIDTH:][:, columns]
        first = spaces.encode(schema, targets[0], targets[1:])
        head = {k: v[:1] for k, v in actual.items()} if isinstance(actual, dict) else actual[:1]
        assert_close(head, rps_as_native(first, schema, backend), np.array([True]))
        # It therefore differs from RPS at k = 0 whenever the target lags the measured state.
        with pytest.raises(AssertionError):
            assert_close(head, {k: v[:1] for k, v in expected.items()} if isinstance(expected, dict)
                         else expected[:1], np.array([True]))


def test_wall_relative_rotation_layout_is_the_rps_body_frame_rotation():
    # Storing RPS columns makes WALL's world-frame R_a R_s^T on rows equal RPS R_s^T R_a on columns.
    array = trajectory(n=4, seed=5)
    state, action = vectors(array, "ee_rel", "wall")
    relative = wall_relative(action, state[0], wall_layout("ee_rel")[0])
    for start in (0, 10):
        expected = spaces._rotm(state[0, start + 3:start + 9]).T @ spaces._rotm(action[:, start + 3:start + 9])
        np.testing.assert_allclose(spaces._rotm(relative[:, start + 3:start + 9]), expected, atol=1e-5)


def test_layouts_match_pretraining_widths_and_only_rel_is_relative():
    """Every space fills the pretrained 26-wide layout, and only `rel` spaces subtract the state."""
    for schema in spaces.SCHEMAS:
        kind, mode = spaces.parse(schema)
        dof, agent = wall_layout(schema)
        assert sum(dof.values()) == sum(agent.values()) == 26
        assert dof["action_padding"] == agent["action_padding"] == 26 - spaces.KINDS[kind]
        assert [k.replace("_relative", "") for k in dof] == list(agent)
        assert any("relative" in k for k in dof) == (mode == "rel")
        assert not any("gripper_relative" in k for k in dof)
        robot = lingbot_robot(schema, "/data/normalize.json")
        main, grip = (next(iter(entry.values())) for entry in robot["actions"])
        assert main["subtract_state"] == (mode == "rel") and grip["subtract_state"] is False
        # The upstream default (quaternion_local) asserts on joint features; joints subtract plainly.
        assert main["relative_type"] == (None if kind == "joint" else "quaternion_world")
        assert robot["norm_stats"] == "/data/normalize.json"


@pytest.mark.parametrize("backend", ["wall", "lingbot"])
@pytest.mark.parametrize("schema", ["joint_rel", "ee_delta"])
def test_export_writes_upstream_vectors_and_trains_from_them(joint_episode, tmp_path, monkeypatch, backend, schema):
    """The export stores the exact state and action vectors, and the training plan built from it uses the
    export's layout."""
    import pyarrow.parquet as pq

    from robot_policy_suite.data.export.wall_lingbot_spaces import export
    from robot_policy_suite.data.manifest import create
    from robot_policy_suite.upstream.launch import render
    policy = yaml.safe_load(Path(f"configs/policies/{backend}.yaml").read_text())
    cfg = dict(task="test", prompt="Pick up the object.", **policy, data=dict(
        roots=[str(joint_episode / "source")], action_schema=schema, fps=30, cameras=["ego", "wrist_left", "wrist_right"],
        image_size=[16, 16], min_frames=1))
    manifest = tmp_path / "prepared/manifest.json"
    create(cfg, manifest, cfg["policy"]["horizon"])
    output = export(cfg, manifest, tmp_path / "native", backend)
    assert export(cfg, manifest, output, backend) == output
    array = np.load(json.loads(manifest.read_text())["episodes"][0]["array_path"])
    state, action = vectors(array, schema, backend)
    table = pq.read_table(output / "data/chunk-000/episode_000000.parquet")
    np.testing.assert_array_equal(np.array(table["observation.state"].to_pylist(), np.float32), state)
    np.testing.assert_array_equal(np.array(table["action"].to_pylist(), np.float32), action)
    assert (output / "videos/chunk-000/observation.images.ego/episode_000000.mp4").is_file()
    marker = json.loads((output / "RPS_NATIVE_EXPORT.json").read_text())
    assert marker["action_schema"] == schema and marker["backend"] == backend
    info = json.loads((output / "meta/info.json").read_text())
    assert info["features"]["action"]["shape"] == [action.shape[1]] and info["total_frames"] == len(array)

    # Upstream training plan from the export: layout, scratch initialization and gradient accumulation.
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *args: None)
    cfg["policy"].update(init="scratch", pretrained=str(tmp_path / "base"))
    cfg["train"].update(batch_size=4 if backend == "wall" else 8, gradient_accumulation=4 if backend == "wall" else 2,
                        global_batch_size=128)
    cfg["upstream"][backend] = dict(dataset=str(output), config=str(Path(f"configs/upstream/{backend}.yaml").resolve()))
    site = dict(backends={backend: dict(repo=str(tmp_path), python="python")}, training=dict(nodes=1, gpus_per_node=8))
    plan = render(cfg, site, "train", tmp_path / "run")
    assert not (tmp_path / "run").exists()  # Rendering a plan writes nothing.
    plan["prepare"]()
    recipe = yaml.safe_load((tmp_path / "run/recipe-node0.yaml").read_text())
    if backend == "wall":
        assert recipe["task"]["dof_config"] == marker["layout"]["dof_config"] == recipe["task"]["ar_dof_config"]
        assert recipe["task"]["agent_pos_config"] == marker["layout"]["agent_pos_config"]
        assert recipe["checkpoint"]["resume_from"] is None and recipe["model"]["pretrained_path"] is None
        assert recipe["hyperparams"]["gradient_accumulation_steps"] == 4
    else:
        robot = yaml.safe_load((output / "robot_configs/rps.yaml").read_text())
        assert robot == lingbot_robot(schema, RUN_NORM_STATS)
        robot_root = tmp_path / "run/robot_configs"
        assert recipe["data"]["robot_config_root"] == str(robot_root)
        run_robot = yaml.safe_load((robot_root / "rps.yaml").read_text())
        assert run_robot == robot | {"norm_stats": str(tmp_path / "run/normalize.json")}
        assert "model_path" not in recipe["model"] and recipe["model"]["config_path"] == cfg["policy"]["pretrained"]
        assert recipe["train"]["gradient_accumulation_steps"] == 2 and recipe["train"]["chunk_size"] == 50
