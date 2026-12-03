"""XR1-native preparation, statistics, trainer overrides, plans and resume, and task-level checks."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from robot_policy_suite.config import experiment
from robot_policy_suite.data import spaces, xr1, xr1_native
from robot_policy_suite.data.xr1_native import HORIZON, PROMPT_HEADER, prepare, prepare_task, space_sample
from robot_policy_suite.methods.xr1.launch import source_files, trainer_overrides
from robot_policy_suite.upstream.launch import render

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def episode(root, name, n, seed):
    """Write a random `n`-frame episode with joint, gripper, pose and waist streams and three black videos.

    Returns:
        The path of the episode JSON under `root/data`.
    """
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(seed)
    ep = dict(num_frames=n, proprios={}, actions={}, observations={}, instruction=dict(general="pick up the object"))
    for group in ("proprios", "actions"):
        for side in ("left", "right"):
            ep[group][f"{side}_arm_joint"] = np.cumsum(rng.normal(0, .02, (n, 6)), 0).tolist()
            ep[group][f"{side}_gripper_pos"] = rng.uniform(-3, 0, (n, 1)).tolist()
            ep[group][f"{side}_ee_pos"] = np.cumsum(rng.normal(0, .005, (n, 3)), 0).tolist()
            ep[group][f"{side}_ee_rotm"] = Rotation.from_rotvec(np.cumsum(rng.normal(0, .05, (n, 3)), 0)).as_matrix().reshape(n, 9).tolist()
        ep[group]["waist_pos"] = [[0.0]] * n
    for camera in ("ego", "wrist_left", "wrist_right"):
        video = root / "videos" / name / f"{camera}.mp4"
        video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (24, 16))
        assert writer.isOpened()
        for _ in range(n):
            writer.write(np.zeros((16, 24, 3), dtype=np.uint8))
        writer.release()
        ep["observations"][camera] = [dict(path=str(video), start=0, end=n, fps=30)]
    path = root / "data" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ep))
    return path


def test_prepare_xr1_layout_statistics_and_holdout(tmp_path):
    source = tmp_path / "source"
    paths = [episode(source, f"ep{i}", 40 + 5 * i, i) for i in range(3)]
    (source / "holdout.txt").write_text(str(paths[1]) + "\n")
    out = tmp_path / "xr1"
    report = prepare(source, out, [source / "holdout.txt"])
    assert report["action_excluded_dims"]["ee_rel"] == list(range(20, 60))
    assert report["action_excluded_dims"][xr1.SCHEMA] == sorted(set(range(60)) - set(xr1.XR1_ACTION_INDICES))
    assert report["action_excluded_dims"]["joint_abs"] == report["action_excluded_dims"][xr1.SCHEMA]
    assert report["episodes"] == 2 and report["frames"] == 40 + 50 and report["excluded"] == ["ep1.json"]
    assert sorted(p.name for p in (out / "data").glob("*.json")) == ["ep0.json", "ep2.json"]
    counts = json.loads((out / "frame_counts.json").read_text())
    assert counts == {str(out / "data/ep0.json"): 40, str(out / "data/ep2.json"): 50}
    converted = json.loads((out / "data/ep0.json").read_text())
    assert converted["action_excluded_dims"] == [16, 17, 18, 19]
    assert converted["actions"]["base_vel"] == [[0.0, 0.0, 0.0]] * 40
    prompt = converted["instruction"]["general"][0]
    assert prompt["conversations"][0]["value"] == PROMPT_HEADER + "pick up the object"
    assert prompt["images"] == ["observations.ego", "observations.wrist_left", "observations.wrist_right"]
    # xr1_arms_delta14 statistics: XR1's per-horizon moments over complete windows, scattered to slots.
    native = json.loads((out / "normalize.json").read_text())
    chunks = np.concatenate([xr1.complete_chunks(xr1.snapshot(json.loads(p.read_text())), HORIZON)
                             for p in (paths[0], paths[2])])
    assert len(chunks) == 11 + 21 and report["statistics"][xr1.SCHEMA]["windows"] == 32
    mean = np.asarray(native["mean"])
    assert mean.shape == (HORIZON, 60) and np.asarray(native["q01"]).shape == (1, 60)
    np.testing.assert_allclose(mean[:, xr1.XR1_ACTION_INDICES], chunks.mean(0), atol=1e-6)
    np.testing.assert_allclose(np.asarray(native["std"])[:, xr1.XR1_ACTION_INDICES], chunks.std(0), atol=1e-5)
    assert not np.any(mean[:, [7, 15, 16, 17, 18, 19]]) and np.asarray(native["q99"])[0, 16] == 0
    configs = {p.stem: yaml.safe_load(p.read_text()) for p in (out / "configs").glob("*.yaml")}
    assert set(configs) == {xr1.SCHEMA, *spaces.SCHEMAS}
    data = configs[xr1.SCHEMA]["data"]
    assert data["type"] == "robot_policy_suite.methods.xr1.datamodule.XR1DataModule"
    assert data["params"]["train_datasets"]["paths"] == [str(out / "data")]
    assert data["params"]["train_datasets"]["action_excluded_dims"] == [16, 17, 18, 19]
    assert data["params"]["train_datasets"]["normalize_path"] == str(out / "normalize.json")
    space = configs["ee_delta"]["data"]
    assert space["type"] == "robot_policy_suite.methods.xr1.datamodule.SpaceDataModule"
    assert space["params"]["action_schema"] == "ee_delta"
    stats = json.loads((out / "normalize_ee_delta.json").read_text())
    assert np.asarray(stats["std"])[:, :20].min() >= spaces.STD_FLOOR and not np.any(np.asarray(stats["std"])[:, 20:])
    with pytest.raises(FileExistsError):
        prepare(source, out)


def test_space_slots_match_xr1_layout():
    path_free = dict(proprios={}, actions={})
    rng = np.random.default_rng(3)
    for group in path_free:
        for side in ("left", "right"):
            path_free[group][f"{side}_arm_joint"] = rng.normal(size=(35, 6))
            path_free[group][f"{side}_gripper_pos"] = rng.normal(size=(35, 1))
            path_free[group][f"{side}_ee_pos"] = rng.normal(size=(35, 3))
            path_free[group][f"{side}_ee_rotm"] = Rotation.random(35, random_state=1).as_matrix().reshape(35, 9)
    array = spaces.snapshot(path_free)
    state, action, mask = space_sample(array, 20, HORIZON, "joint_abs")
    np.testing.assert_allclose(state[[0, 5, 7, 8, 15]], array[20, [0, 5, 6, 7, 13]])
    np.testing.assert_allclose(action[0, [6, 14]], array[20, [34 + 6, 34 + 13]])
    assert mask[:15, xr1.XR1_ACTION_INDICES].all() and not mask[15:].any() and not mask[:, [7, 15, 20]].any()
    state, action, mask = space_sample(array, 0, HORIZON, "ee_rel")
    assert mask[0, :20].all() and not mask[:, 20:].any() and np.any(state[:20])


def test_trainer_overrides_initialization_space_and_resume(tmp_path):
    native = dict(data=dict(params=dict()))
    space = dict(data=dict(params=dict(action_schema="joint_abs")))
    cfg = dict(policy=dict(pretrained="/ckpt/model_states.pt"), data=dict(action_schema=xr1.SCHEMA))
    assert trainer_overrides(cfg, native, tmp_path) == ["model.params.pretrained=/ckpt/model_states.pt"]
    cfg = dict(policy=dict(init="scratch"), data=dict(action_schema="joint_abs"))
    assert trainer_overrides(cfg, space, tmp_path) == ["model.params.pretrained=null", "model.params.model.freq_excluded_dims=[]"]
    with pytest.raises(ValueError, match="set the environment variable XR1_PRETRAINED"):
        trainer_overrides(dict(policy=dict(pretrained="${XR1_PRETRAINED}"), data=dict(action_schema=xr1.SCHEMA)), native, tmp_path)
    checkpoint = tmp_path / "epoch=0-step=2000.ckpt"
    (checkpoint / "global_step2000").mkdir(parents=True)
    (checkpoint / "latest").write_text("global_step2000")
    (checkpoint / "global_step2000/mp_rank_00_model_states.pt").write_bytes(b"x")
    for rank in range(8):
        (checkpoint / f"global_step2000/rank{rank}_optim_states.pt").write_bytes(b"x")
    # A checkpoint without a completion marker (one not written through methods.xr1.upstream_entry) must not be
    # silently trained over.
    with pytest.raises(ValueError, match="No resumable XR1 checkpoint"):
        trainer_overrides(cfg, space, tmp_path)
    (checkpoint / "COMPLETED.json").write_text(json.dumps(dict(step=2000, world_size=8)))
    assert trainer_overrides(cfg, space, tmp_path)[-1] == f"trainer.ckpt_path='{checkpoint}'"
def xr1_experiment(schema, pretrained, data, learning_rate):
    """Return configs/policies/xr1.yaml on 8 GPUs (global batch 96), training `schema` from XR1 data prepared
    under `data`."""
    cfg = experiment(FIXTURES / "space_task.yaml", "configs/policies/xr1.yaml")
    cfg["data"]["action_schema"] = schema
    cfg["policy"]["pretrained"] = pretrained
    if pretrained is None:
        cfg["policy"]["init"] = "scratch"
    cfg["train"].update(global_batch_size=96, learning_rate=learning_rate, min_learning_rate=learning_rate / 10)
    cfg["upstream"] = dict(xr1=dict(data_config=str(data / f"configs/{schema}.yaml")))
    return cfg


def test_xr1_plans_for_pretrained_and_scratch_runs(tmp_path, monkeypatch):
    source = tmp_path / "source"
    episode(source, "ep0", 40, 0)
    out = tmp_path / "xr1"
    prepare(source, out, schemas=[xr1.SCHEMA, "ee_abs"])
    repo = tmp_path / "backend"
    (repo / "tools").mkdir(parents=True)
    (repo / "tools/train.py").write_text("")
    monkeypatch.setattr("robot_policy_suite.methods.xr1.launch.verify_checkout", lambda *args: None)
    monkeypatch.setenv("RPS_TEST_DATA", str(source))
    site = dict(backends=dict(xr1=dict(repo=str(repo), python="/env/bin/python", env=dict(HF_HUB_OFFLINE="1"))),
                training=dict(nodes=1, gpus_per_node=8))
    plan = render(xr1_experiment(xr1.SCHEMA, "/ckpt/model_states.pt", out, 1e-5), site, "train", tmp_path / "pretrained")
    assert "model.params.pretrained=/ckpt/model_states.pt" in plan["argv"] and "data.params.max_steps=10000" in plan["argv"]
    assert "--nproc-per-node=8" in plan["argv"] and plan["env"]["HF_HUB_OFFLINE"] == "1"
    plan = render(xr1_experiment("ee_abs", None, out, 1e-4), site, "train", tmp_path / "scratch")
    assert "model.params.pretrained=null" in plan["argv"] and "trainer.scheduler.params.max_lr=0.0001" in plan["argv"]
    plan["prepare"]()
    task = yaml.safe_load((tmp_path / "scratch/code/configs/data/rps_task.yaml").read_text())
    assert task["data"]["params"]["action_schema"] == "ee_abs"


def test_source_snapshot_without_git(tmp_path):
    (tmp_path / "mibot/__pycache__").mkdir(parents=True)
    (tmp_path / "outputs/run").mkdir(parents=True)
    (tmp_path / "mibot/a.py").write_text("")
    (tmp_path / "mibot/__pycache__/a.pyc").write_text("")
    (tmp_path / "outputs/run/model.pt").write_text("")
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/train.py").write_text("")
    assert source_files(tmp_path) == ["mibot/a.py", "tools/train.py"]


def test_constant_state_slots_become_padding(tmp_path):
    source = tmp_path / "source"
    path = episode(source, "ep0", 40, 0)
    ep = json.loads(path.read_text())
    for row in ep["proprios"]["left_arm_joint"]:
        row[3] = -0.8  # An idle joint.
    path.write_text(json.dumps(ep))
    report = prepare(source, tmp_path / "xr1", schemas=[xr1.SCHEMA, "joint_rel", "ee_rel"])
    assert report["statistics"][xr1.SCHEMA]["constant_state_slots"] == [3]
    assert report["statistics"]["joint_rel"]["constant_state_slots"] == [3]
    assert report["statistics"]["ee_rel"]["constant_state_slots"] == []
    native = json.loads((tmp_path / "xr1/normalize.json").read_text())
    assert native["q01"][0][3] == native["q99"][0][3] == 0 and native["q99"][0][2] > native["q01"][0][2]


@pytest.mark.parametrize("nodes, gpus_per_node", [(1, 8), ("1", "8")])
def test_render_resumes_from_xr1_project_directory(tmp_path, monkeypatch, nodes, gpus_per_node):
    source = tmp_path / "source"
    episode(source, "ep0", 40, 0)
    out = tmp_path / "xr1"
    prepare(source, out, schemas=[xr1.SCHEMA])
    repo = tmp_path / "backend"
    (repo / "tools").mkdir(parents=True)
    (repo / "tools/train.py").write_text("")
    monkeypatch.setattr("robot_policy_suite.methods.xr1.launch.verify_checkout", lambda *args: None)
    monkeypatch.setenv("RPS_TEST_DATA", str(source))
    site = dict(backends=dict(xr1=dict(repo=str(repo), python="/env/bin/python")),
                training=dict(nodes=nodes, gpus_per_node=gpus_per_node))
    cfg = xr1_experiment(xr1.SCHEMA, None, out, 1e-4)
    run = tmp_path / "run"
    render(cfg, site, "train", run)["prepare"]()
    checkpoint = run / "outputs/project_rps/run/epoch=0-step=4000.ckpt"
    (checkpoint / "global_step4000").mkdir(parents=True)
    (checkpoint / "latest").write_text("global_step4000")
    (checkpoint / "global_step4000/mp_rank_00_model_states.pt").write_bytes(b"x")
    for rank in range(8):
        (checkpoint / f"global_step4000/zero_pp_rank_{rank}_mp_rank_00_optim_states.pt").write_bytes(b"x")
    (checkpoint / "COMPLETED.json").write_text(json.dumps(dict(step=4000, world_size=8)))
    plan = render(cfg, site, "train", run)
    assert plan["argv"][-1] == f"trainer.ckpt_path='{checkpoint}'"
    plan["prepare"]()
    assert (run / "code/tools/train.py").is_file()
    # torchrun runs XR1's tools/train.py through the entry that writes commit markers.
    module = plan["argv"].index("robot_policy_suite.methods.xr1.upstream_entry")
    assert plan["argv"][module - 1] == "-m" and plan["argv"][module - 2].startswith("--master-port=")

def test_convert_episode_accepts_an_instruction_list_and_no_waist(tmp_path):
    from robot_policy_suite.data.xr1_native import convert_episode
    ep = json.loads(episode(tmp_path, "ep", 12, 0).read_text())
    ep["instruction"] = {"general": {"instruction": ["pick up the object"]}}
    for group in ("proprios", "actions"):
        del ep[group]["waist_pos"]  # Arms-only robots record no waist.
    converted = convert_episode(ep, videos=False)
    assert converted["instruction"]["general"][0]["conversations"][0]["value"] == PROMPT_HEADER + "pick up the object"
    assert converted["proprios"]["waist_pos"] == [[0.0]] * 12
    np.testing.assert_array_equal(xr1.states(ep["proprios"])[:, 16], 0)  # The waist defaults to 0 here too.
    ep["observations"]["ego"][0]["xr1_fisheye_fov"] = 105
    with pytest.raises(ValueError, match="rectified videos"):
        convert_episode(ep, videos=False)


def test_statistics_files_excluded_dimensions_and_loss_mask(tmp_path):
    stats = {key: [[float(i)]] for i, key in enumerate(xr1_native.STATISTICS)}
    (tmp_path / "normalize.json").write_text(json.dumps(stats))
    data = dict(normalize_path=str(tmp_path / "normalize.json"), mean="inline values are ignored")
    assert xr1_native.load_statistics(data) == ([[0.0]], [[1.0]], [[2.0]], [[3.0]])
    assert xr1_native.load_statistics({}, dict(normalize_path=str(tmp_path / "normalize.json")))[3] == [[3.0]]
    assert xr1_native.load_statistics(dict(stats))[1] == [[1.0]]  # XR1's own configs inline them.
    with pytest.raises(ValueError, match="has no q01, q99"):
        xr1_native.load_statistics(dict(mean=1, std=1))
    assert xr1_native.excluded_dims(None) == () and xr1_native.excluded_dims([19, 16, 16]) == (16, 19)
    mask = xr1_native.action_mask(HORIZON, xr1_native.MOTION_DIMS)
    assert mask.shape == (HORIZON, 60) and mask.dtype == np.int32
    assert (np.flatnonzero(mask[0]) == xr1.XR1_ACTION_INDICES).all() and (mask == mask[0]).all()
    assert np.flatnonzero(xr1_native.action_mask(2)[1]).tolist() == xr1_native.ACTION_SLOTS
    from robot_policy_suite.methods.xr1.runtime import action_mask
    np.testing.assert_array_equal(action_mask(xr1.SCHEMA, HORIZON, [16, 17, 18, 19]), mask)
    assert np.flatnonzero(action_mask("ee_rel", HORIZON)[0]).tolist() == list(range(20))


def test_task_preparation_names_the_keys_to_set(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(xr1_native, "prepare", lambda *a, **k: calls.append((a, k)))
    cfg = dict(prompt="Pick up the object", data=dict(roots=[str(tmp_path / "out/data")], exclude_files=["held.txt"], exclude_dates=[],
                         cameras=list(xr1_native.CAMERAS)), train=dict(max_steps=7))
    prepare_task(cfg, "ee_rel", tmp_path / "prep")
    assert calls == [((tmp_path / "out", tmp_path / "prep", ["held.txt"], ["ee_rel"]), dict(max_steps=7, task_config=cfg))]
    for update, message in ((dict(roots=["a/data", "b/data"]), r"set data.roots to \[<dir>/data\]"),
                            (dict(roots=["a/episodes"]), "one converter output"),
                            (dict(cameras=["wrist_left", "ego", "wrist_right"]), "set data.cameras to")):
        with pytest.raises(ValueError, match=message):
            prepare_task(dict(cfg, data=dict(cfg["data"], **update)), "ee_rel", tmp_path / "prep")


def test_preparation_errors_name_the_source(tmp_path):
    source = tmp_path / "source"
    (source / "data").mkdir(parents=True)
    with pytest.raises(ValueError, match="holds no episode JSON files"):
        prepare(source, tmp_path / "out")
    episode(source, "ep0", 40, 0)
    (tmp_path / "held.txt").write_text("/elsewhere/data/ep0.json\n")
    with pytest.raises(ValueError, match="leaves out every episode"):
        prepare(source, tmp_path / "out", [tmp_path / "held.txt"])


@pytest.mark.parametrize(("source", "expected"), [
    ("task", "Task instruction"),
    ("field", "Field instruction"),
    ("xr1", "Recorded instruction"),
])
def test_xr1_task_preparation_resolves_episode_prompt(tmp_path, source, expected):
    root = tmp_path / "converter"
    annotation = episode(root, "demo", HORIZON, 0)
    recorded = json.loads(annotation.read_text())
    recorded["instruction"] = {"general": {"instruction": ["Recorded instruction"]}}
    recorded["meta"] = {"label": "Field instruction"}
    if source == "task":
        del recorded["instruction"]
    annotation.write_text(json.dumps(recorded))
    cfg = dict(prompt="Task instruction", train=dict(max_steps=1),
               data=dict(roots=[str(root / "data")], prompt_source=source, prompt_key="meta.label"))
    output = tmp_path / "prepared"
    prepare_task(cfg, xr1.SCHEMA, output)
    converted = json.loads((output / "data" / annotation.name).read_text())
    assert converted["instruction"]["general"][0]["conversations"][0]["value"] == PROMPT_HEADER + expected


def test_xr1_checks_frame_count_and_grouped_prompts(tmp_path):
    source = tmp_path / "source"
    for i, label in enumerate(("first instruction", "second instruction")):
        path = episode(source, f"part{i}", 35, i)
        path.write_text(json.dumps(dict(json.loads(path.read_text()), source_id="same bag", label=label)))
    cfg = dict(data=dict(roots=[str(source / "data")], expected_frames=69, source_episode_key="source_id",
                         prompt_source="field", prompt_key="label"),
               train=dict(max_steps=7), prompt="default")
    cfg["data"]["fps"] = 30
    with pytest.raises(ValueError, match="data.expected_frames.*70"):
        prepare_task(cfg, xr1.SCHEMA, tmp_path / "out")
    cfg["data"]["expected_frames"] = 70
    with pytest.raises(ValueError, match="same bag, data.source_episode_key.*different instructions"):
        prepare_task(cfg, xr1.SCHEMA, tmp_path / "grouped")


def test_xr1_preparation_writes_config_paths(tmp_path):
    from robot_policy_suite.data import prepared

    source = tmp_path / "source"
    episode(source, "ep0", 35, 0)
    cfg = dict(task="test", prompt="pick up the object", policy=dict(name="xr1"),
               data=dict(roots=[str(source / "data")], action_schema=xr1.SCHEMA), train=dict(max_steps=7))
    output = prepared.prepare(cfg, tmp_path / "prepared")
    config = yaml.safe_load(Path(prepared.locate(cfg, output)["data_config"]).read_text())
    paths = config["data"]["params"]["train_datasets"]
    assert paths["paths"] == [str(output / "xr1/data")]
    assert Path(paths["frame_counts_path"]).is_file()
    assert Path(paths["normalize_path"]).is_file()
    assert json.loads(Path(paths["frame_counts_path"]).read_text()) == {str(output / "xr1/data/ep0.json"): 35}


def test_xr1_parity_compiles_arrays_and_reuses_output(tmp_path, monkeypatch):
    from robot_policy_suite.config import write_json
    from robot_policy_suite.data import prepare_aligned

    path = episode(tmp_path / "source", "demo", HORIZON, 0)
    annotation = json.loads(path.read_text())
    del annotation["actions"]["waist_pos"]
    write_json(path, annotation)
    frozen = tmp_path / "frozen.json"
    write_json(frozen, dict(kept=[dict(target=str(path), frames=HORIZON)]))
    stats = tmp_path / "reference.json"
    stats.touch()
    tool = tmp_path / prepare_aligned.TOOL
    tool.parent.mkdir()
    tool.touch()
    reference = dict(code=str(tmp_path), normalize=str(stats), action_windows=1)

    # Stand in for the parity check: only confirm that the arrays were compiled.
    def check_arrays(manifest, stats, reference):
        row = json.loads(manifest.read_text())["episodes"][0]
        assert np.load(row["array_path"]).shape == (HORIZON, 112)
        return {}

    monkeypatch.setattr(prepare_aligned, "reference_parity", check_arrays)
    cfg = dict(task="demo", prompt="Pick", policy=dict(horizon=HORIZON),
               data=dict(source_manifest=str(frozen), reference=reference, fps=30, cameras=list(xr1_native.CAMERAS),
                         action_schema="ee6d20_anchor"))
    output = tmp_path / "prepared"
    ready = prepare_aligned.prepare(cfg, output)
    assert ready["action_schema"] == xr1.SCHEMA
    assert cfg["data"]["action_schema"] == "ee6d20_anchor"
    assert prepare_aligned.prepare(cfg, output) == ready


def test_prepare_task_computes_only_requested_xr1_statistics(tmp_path, monkeypatch):
    source = tmp_path / "source"
    episode(source, "demo", HORIZON, 0)

    def unexpected_snapshot(*args):
        pytest.fail("xr1_arms_delta14 statistics should not be computed for ee_rel")

    monkeypatch.setattr(xr1, "snapshot", unexpected_snapshot)
    cfg = dict(prompt="Pick", data=dict(roots=[str(source / "data")]), train=dict(max_steps=1))
    output = tmp_path / "prepared"
    report = prepare_task(cfg, "ee_rel", output)
    assert set(report["statistics"]) == {"ee_rel"}
    assert sorted(path.name for path in output.glob("normalize*.json")) == ["normalize_ee_rel.json"]


@pytest.mark.parametrize("schema", spaces.SCHEMAS)
def test_openpi_statistics_match_per_anchor_windows(tmp_path, schema):
    from robot_policy_suite.data.openpi import chunk_statistics

    path = episode(tmp_path / "source", "demo", 4, 0)
    array = spaces.snapshot(json.loads(path.read_text()), schema)
    horizon = 6
    samples = [spaces.sample(array, i, horizon, schema) for i in range(len(array))]
    expected_states = np.stack([state for state, _, _ in samples])
    expected_actions = np.stack([action for _, action, _ in samples])
    offsets = list(chunk_statistics(array, schema, horizon))
    assert len(offsets) == horizon
    for offset, (states, actions) in enumerate(offsets):
        np.testing.assert_array_equal(states, expected_states)
        np.testing.assert_allclose(actions, expected_actions[:, offset], atol=1e-7, rtol=0)


def test_xr1_end_effector_preparation_accepts_seven_joints(tmp_path):
    root = tmp_path / "converter"
    annotation = episode(root, "seven_joints", HORIZON, 0)
    recorded = json.loads(annotation.read_text())
    for group in ("proprios", "actions"):
        for side in ("left", "right"):
            for joints in recorded[group][f"{side}_arm_joint"]:
                joints.append(0.0)
    annotation.write_text(json.dumps(recorded))
    cfg = dict(prompt="Pick", train=dict(max_steps=1), data=dict(roots=[str(root / "data")]))
    report = prepare_task(cfg, "ee_rel", tmp_path / "end_effector")
    assert report["statistics"]["ee_rel"]["windows"] == 1
    with pytest.raises(ValueError, match=r"proprios.left_arm_joint.*six arm joints"):
        prepare_task(cfg, "joint_rel", tmp_path / "joint")



def test_xr1_task_ignores_rps_tail_policy_and_reports_malformed_annotations(tmp_path):
    source = tmp_path / "source"
    annotation = episode(source, "demo", HORIZON, 0)
    bad = annotation.with_name("bad.json")
    bad.write_text("{")
    holdout = tmp_path / "holdout.txt"
    holdout.write_text(f"{bad}\n")
    cfg = dict(prompt="Pick", data=dict(roots=[str(source / "data")], tail_policy="complete",
                                        exclude_files=[str(holdout)]), train=dict(max_steps=1))
    prepare_task(cfg, xr1.SCHEMA, tmp_path / "prepared")
    del cfg["data"]["exclude_files"]
    with pytest.raises(ValueError, match=r"Cannot parse JSON in .*bad\.json.*Fix the file"):
        prepare_task(cfg, xr1.SCHEMA, tmp_path / "unfiltered")
