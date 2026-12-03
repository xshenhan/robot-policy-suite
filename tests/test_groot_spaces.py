"""GR00T export, targets and serving for the six joint/end-effector action spaces (NumPy only unless noted)."""
import ast

import numpy as np
import pytest
from test_spaces import trajectory

from robot_policy_suite.data import spaces
from robot_policy_suite.data.export import groot

H = 6  # Action horizon used throughout.


def window(array, schema, anchor):
    """Return GR00T's state at `anchor` and the action chunk of length `H` starting there."""
    state, action = groot.space_columns(schema, array)
    return state[anchor], action[anchor:anchor + H]


def homogeneous_rows6d(vector):
    """Return the 4x4 pose of an XYZ_ROT6D vector, re-implementing GR00T's EndEffectorPose independently.

    The 6D rotation holds two matrix rows, orthonormalized by Gram-Schmidt.
    """
    rows = np.asarray(vector[3:9], np.float64).reshape(2, 3)
    a = rows[0] / np.linalg.norm(rows[0])
    b = rows[1] - a @ rows[1] * a
    b /= np.linalg.norm(b)
    t = np.eye(4)
    t[:3, :3] = np.stack([a, b, np.cross(a, b)])
    t[:3, 3] = vector[:3]
    return t


def test_layouts_and_representations():
    """Each space has its GR00T groups and action representations, and its modality source is valid Python."""
    assert list(groot.space_groups("joint_rel")) == ["left_arm", "left_gripper", "right_arm", "right_gripper"]
    assert groot.space_groups("ee_abs")["right_gripper"] == (19, 20)
    assert groot.space_groups("ee_rel")["right_gripper"] == (25, 26)  # ee_rel uses 9-D rotation groups.
    configs = groot.space_action_configs("ee_rel")
    assert configs["left_position"] == ("RELATIVE", "NON_EEF", "DEFAULT")
    assert configs["left_rotation"] == ("RELATIVE", "EEF", "XYZ_ROT6D")
    assert configs["left_gripper"] == ("ABSOLUTE", "NON_EEF", "DEFAULT")
    assert groot.space_action_configs("joint_rel")["left_arm"][0] == "RELATIVE"
    for schema in ("joint_abs", "joint_delta", "ee_abs", "ee_delta"):
        assert {c[0] for c in groot.space_action_configs(schema).values()} == {"ABSOLUTE"}
    for schema in spaces.SCHEMAS:
        source = groot.space_modality_source(schema, ["ego"], 40)
        ast.parse(source)
        assert repr(list(groot.space_groups(schema))) in source


def test_groot_layout_round_trip():
    """Conversion to GR00T's layout and back is lossless; ee_rel leaves the rotation groups' translation
    slots at zero."""
    array = trajectory()
    for schema in spaces.SCHEMAS:
        columns = spaces.JOINT if spaces.parse(schema)[0] == "joint" else spaces.EE
        vectors = array[:, spaces.WIDTH:][:, columns]
        native = groot.to_groot(schema, vectors)
        assert native.shape[1] == max(hi for _, hi in groot.space_groups(schema).values())
        np.testing.assert_allclose(groot.from_groot(schema, native), vectors, atol=1e-6)
    native = groot.to_groot("ee_rel", array[:, spaces.WIDTH:][:, spaces.EE])
    assert not native[:, 3:6].any() and not native[:, 16:19].any()


def test_groot_targets_match_spaces_exactly_except_delta_step_zero():
    array = trajectory(n=16)
    for schema in spaces.SCHEMAS:
        _, mode = spaces.parse(schema)
        for anchor in (0, 1, 5, 10):
            state, chunk = window(array, schema, anchor)
            rps = groot.groot_to_space(schema, groot.groot_targets(schema, state, chunk))
            _, expected, _ = spaces.sample(array, anchor, H, schema)
            if mode != "delta" or anchor == 0:
                np.testing.assert_allclose(rps, expected, atol=1e-5, err_msg=f"{schema}@{anchor}")
                continue
            np.testing.assert_allclose(rps[1:], expected[1:], atol=1e-5, err_msg=schema)
            # Step 0 references the previous commanded target instead of the measured state.
            columns = spaces.JOINT if spaces.parse(schema)[0] == "joint" else spaces.EE
            previous = array[anchor - 1, spaces.WIDTH:][columns]
            np.testing.assert_allclose(rps[0], spaces.encode(schema, previous, array[anchor:anchor + 1, spaces.WIDTH:][:, columns])[0],
                                       atol=1e-5)


def test_ee_rel_rotation_mirrors_gr00t_eef_relative():
    array = trajectory(n=10)
    state, chunk = window(array, "ee_rel", 2)
    targets = groot.groot_targets("ee_rel", state, chunk)
    for lo, hi in (groot.space_groups("ee_rel")["left_rotation"], groot.space_groups("ee_rel")["right_rotation"]):
        reference = homogeneous_rows6d(state[lo:hi])
        for k in range(H):
            relative = np.linalg.inv(reference) @ homogeneous_rows6d(chunk[k, lo:hi])
            np.testing.assert_allclose(targets[k, lo:lo + 3], relative[:3, 3], atol=1e-6)  # Both are exactly zero.
            np.testing.assert_allclose(targets[k, lo + 3:hi], relative[:2, :3].reshape(6), atol=1e-6)
    assert np.abs(targets[:, 3:6]).max() < 1e-7


def test_serving_decodes_processor_output_into_the_space():
    """The serving runtime turns GR00T's processor output into the space's actions and builds its state."""
    from robot_policy_suite.methods.groot.runtime import observation, space_action
    array = trajectory(n=12)
    for schema in spaces.SCHEMAS:
        kind, mode = spaces.parse(schema)
        columns = spaces.JOINT if kind == "joint" else spaces.EE
        state, expected, _ = spaces.sample(array, 0, H, schema)
        native_state, chunk = window(array, schema, 0)
        # unapply_action returns absolute targets for ABSOLUTE/RELATIVE keys, raw values otherwise.
        output = {k: chunk[None, :, lo:hi] for k, (lo, hi) in groot.space_groups(schema).items()}
        np.testing.assert_allclose(space_action(output, state, 4, schema), expected[:4], atol=1e-5)
        obs = observation(dict(state=state, images={"ego": np.zeros((1, 4, 4, 3), np.uint8)}, prompt="p"), schema)
        for key, (lo, hi) in groot.space_groups(schema).items():
            np.testing.assert_allclose(obs["state"][key][0, 0], native_state[lo:hi], atol=1e-6)
        assert columns.stop - columns.start == len(state)


def test_scratch_copy_parameters_replaces_every_tensor():
    """Scratch init copies every parameter in the target's dtype and fails when the modules differ."""
    torch = pytest.importorskip("torch")
    from robot_policy_suite.methods.groot.upstream_entry import copy_parameters
    torch.manual_seed(0)
    target, source = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.LayerNorm(4)), None
    torch.manual_seed(1)
    source = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.LayerNorm(4))
    with torch.no_grad():
        source[1].weight.uniform_()
    target.half()
    assert copy_parameters(target, source) == 4
    for (name, a), (_, b) in zip(target.named_parameters(), source.named_parameters(), strict=True):
        assert a.dtype == torch.float16
        torch.testing.assert_close(a.float(), b.half().float(), msg=name)
    with pytest.raises(RuntimeError, match="differ"):
        copy_parameters(target, torch.nn.Sequential(torch.nn.Linear(3, 4)))


def test_render_scratch_and_space_contract(tmp_path, monkeypatch):
    """A scratch GR00T plan trains from scratch and tunes the whole model; a pretrained plan does neither."""
    pytest.importorskip("cv2")
    import json

    from prepared_records import export_contract

    from robot_policy_suite.config import write_json
    from robot_policy_suite.methods.groot.launch import render
    dataset = tmp_path / "dataset"
    write_json(dataset / "meta/info.json", dict(fps=30))
    cfg = dict(task="t", prompt="p", data=dict(action_schema="joint_delta", cameras=["ego"], image_size=[16, 16]),
               policy=dict(name="groot", horizon=40, pretrained="base", init="scratch"),
               train=dict(batch_size=4, gradient_accumulation=8, global_batch_size=64, max_steps=10000,
                          save_interval=2000, workers=0, learning_rate=1e-4, weight_decay=1e-5, warmup_steps=500),
               upstream=dict(groot=dict(dataset=str(dataset))))
    contract = dict(export_contract(cfg), horizon=40, image_size=[16, 16], space_export=1)
    write_json(dataset / "RPS_EXPORT.json", dict(contract=contract, cache_key="k", files={}))
    site = dict(backends=dict(groot=dict(repo=str(tmp_path), python="python")), training=dict(nodes=1, gpus_per_node=2))
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda repo, method: "pinned")
    plan = render(cfg, site, "train", tmp_path / "run")
    assert not (tmp_path / "run").exists()  # Rendering writes nothing.
    plan["prepare"]()
    argv = plan["argv"]
    assert argv[argv.index("robot_policy_suite.methods.groot.upstream_entry") + 1] == "--scratch"
    assert argv[-2:] == ["--tune-llm", "--tune-visual"]
    assert json.loads((tmp_path / "run/experiment.json").read_text())["policy"]["init"] == "scratch"
    cfg["policy"]["init"] = "pretrained"
    plan = render(cfg, site, "train", tmp_path / "pretrained")
    assert "--scratch" not in plan["argv"] and "--tune-llm" not in plan["argv"]
