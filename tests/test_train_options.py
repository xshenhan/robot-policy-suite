"""Training keys each trainer reads, completion markers, WALL resume and retention, and side-effect-free renders."""
import json
from pathlib import Path

import pytest
import yaml
from prepared_records import export_contract, manifest_record

from robot_policy_suite.config import experiment, write_json
from robot_policy_suite.training import options
from robot_policy_suite.training.checkpoints import COMPLETED, completed, mark_completed

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tests/fixtures/task.yaml"
POLICIES = sorted(p.name for p in (ROOT / "configs/policies").glob("*.yaml") if p.name != "xr1.yaml")


@pytest.mark.parametrize("policy", POLICIES)
def test_every_example_policy_passes_its_trainers_key_check(policy, monkeypatch):
    from robot_policy_suite.config import UNSET_VARIABLE

    path = ROOT / "configs/policies" / policy
    settings = yaml.safe_load(path.read_text())["policy"]
    for key in ("pretrained", "tokenizer"):
        for name in UNSET_VARIABLE.findall(settings.get(key, "")):
            monkeypatch.setenv(name, "/models/base")
    assert experiment(TASK, path)["policy"]["name"]


def policy_with(policy, **train):
    """Load an example policy config and update its `train` section with `train`."""
    cfg = yaml.safe_load((ROOT / "configs/policies" / policy).read_text())
    cfg["train"].update(train)
    return cfg


@pytest.mark.parametrize("policy, extra, message", [
    ("act.yaml", dict(ema_decay=0.99), "The RPS training loop does not read train.ema_decay"),
    ("act.yaml", dict(ema_power=0.5), "does not read train.ema_power"),  # ACT keeps no EMA.
    ("lingbot.yaml", dict(warmup_steps=1000), "recipe's train section"),
    ("groot.yaml", dict(resume=True), "resume_from_checkpoint"),
    ("pi05_openpi_pytorch.yaml", dict(fsdp_devices=8), "The OpenPI PyTorch trainer does not read train.fsdp_devices"),
    ("pi0_rps.yaml", dict(scheduler="multistep"), "needs train.decay_milestones"),
    ("pi0_rps.yaml", dict(sampling="epoch"), "uniform or epochs"),
])
def test_keys_a_trainer_would_ignore_are_rejected(tmp_path, policy, extra, message):
    path = tmp_path / policy
    path.write_text(yaml.safe_dump(policy_with(policy, **extra)))
    with pytest.raises(ValueError, match=message):
        experiment(TASK, path)


def test_ema_keys_belong_to_methods_with_an_ema(tmp_path, monkeypatch):
    """EMA keys are accepted for a backend that keeps an EMA, and the RPS trainer requires train.seed."""
    from robot_policy_suite import backends

    backends.available()
    monkeypatch.setitem(
        backends._REGISTRY,
        "ema_plugin",
        backends.Backend(
            "ema_plugin",
            "EMA plugin",
            build_training="plugin:build",
            validate="robot_policy_suite.methods.validation:rps_loop",
            use_ema=True,
        ),
    )
    cfg = policy_with("act.yaml", ema_power=0.5, ema_max_decay=0.999)
    cfg["policy"] = dict(name="ema_plugin", horizon=32, execution_horizon=30, n_obs_steps=1)
    path = tmp_path / "ema_plugin.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert experiment(TASK, path)["train"]["ema_power"] == 0.5
    with pytest.raises(ValueError, match="Set train.seed"):
        options.check({k: 1 for k in options.TRAINERS["rps"].required - {"seed"}}, "rps")


def test_default_ema_schedule_is_unchanged():
    torch = pytest.importorskip("torch")
    from robot_policy_suite.training.loop import EMA
    ema = EMA(torch.nn.Linear(1, 1))
    for step in (1, 10, 1000, 10**8):
        assert ema.decay(step) == min(0.9999, 1 - (1 + step) ** -0.75)


def test_completion_marker_reads_wall_checkpoints_of_earlier_runs(tmp_path):
    """Markers are written as COMPLETED.json, and the older RPS_CHECKPOINT_COMPLETE.json form is still read."""
    mark_completed(tmp_path / "new", 12, world=2)
    assert completed(tmp_path / "new") == dict(step=12, world=2)
    assert json.loads((tmp_path / "new" / COMPLETED).read_text())["step"] == 12
    (tmp_path / "old").mkdir()
    (tmp_path / "old/RPS_CHECKPOINT_COMPLETE.json").write_text(json.dumps({"completed_steps": 7}))
    assert completed(tmp_path / "old")["step"] == 7
    assert completed(tmp_path) is None


def wall_checkpoint(output, name, step, marker=COMPLETED):
    """Create a WALL checkpoint folder with all its files and a completion marker for `step`."""
    directory = output / name
    directory.mkdir(parents=True)
    for f in ("model.safetensors", "optimizer.pt", "scheduler.pt", "global_step.pth"):
        (directory / f).touch()
    key = "completed_steps" if marker != COMPLETED else "step"
    (directory / marker).write_text(json.dumps({key: step}))
    return directory


def test_wall_resumes_the_newest_complete_checkpoint_and_never_a_pretrained_directory(tmp_path):
    from robot_policy_suite.methods._wall_lingbot.launch import latest_wall_checkpoint, wall_recipe
    assert latest_wall_checkpoint(tmp_path / "missing") is None
    wall_checkpoint(tmp_path, "0_10000", 10001, "RPS_CHECKPOINT_COMPLETE.json")
    newest = wall_checkpoint(tmp_path, "0_20000", 20001)
    (tmp_path / "0_30000").mkdir()  # A save cut short leaves no marker.
    assert latest_wall_checkpoint(tmp_path) == newest
    cfg = policy_with("wall.yaml")
    cfg["policy"]["pretrained"] = "/models/wall"
    recipe = yaml.safe_load((ROOT / "configs/upstream/wall.yaml").read_text())
    with pytest.raises(ValueError, match="weights file"):
        wall_recipe(recipe, cfg, {}, tmp_path / "data", tmp_path, None)
    cfg["policy"]["pretrained"] = "/models/wall/model.safetensors"
    assert wall_recipe(recipe, cfg, {}, tmp_path / "data", tmp_path, None)["checkpoint"]["resume_from"] == \
        "/models/wall/model.safetensors"
    assert wall_recipe(recipe, cfg, {}, tmp_path / "data", tmp_path, newest)["checkpoint"]["resume_from"] == str(newest)


def test_wall_retention_keeps_milestones_and_the_newest_others(tmp_path):
    """Pruning keeps milestone steps and the newest other checkpoints, and leaves unfinished and foreign
    folders alone."""
    from robot_policy_suite.methods._wall_lingbot.upstream_entry import parse, prune_checkpoints
    for step in (10000, 12000, 14000, 16000, 18000, 20000):
        wall_checkpoint(tmp_path, f"0_{step + 1}", step)
    (tmp_path / "0_22000").mkdir()  # Unfinished: never counted or deleted.
    # A folder without the full set of WALL files is not treated as a WALL checkpoint.
    foreign = wall_checkpoint(tmp_path, "other-trainer", 1)
    (foreign / "scheduler.pt").unlink()
    # Without a milestone interval or a keep count, nothing is deleted.
    prune_checkpoints(tmp_path, None, None)
    assert len(list(tmp_path.iterdir())) == 8
    prune_checkpoints(tmp_path, 10000, 2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0_10001", "0_16001", "0_18001", "0_20001", "0_22000", "other-trainer"]
    args = parse(["--trainer", "wall", "--keep-last-checkpoints", "3", "train_fsdp.py", "--config", "r.yaml"])
    assert args.script == "train_fsdp.py" and args.arguments == ["--config", "r.yaml"] and args.output is None


def openpi_site(tmp_path, script):
    """Return a site config whose openpi checkout fails if `script` is ever executed."""
    repo = tmp_path / "openpi"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / script).write_text("raise RuntimeError('must not execute')")
    return dict(backends={k: dict(repo=str(repo), python="python") for k in ("pi0", "pi05")},
                training=dict(nodes=1, gpus_per_node=8))


def test_openpi_renders_write_nothing_until_the_plan_runs(tmp_path, monkeypatch, capsys):
    """Rendering and previewing openpi plans writes nothing; `prepare` then records the experiment with
    relative upstream paths made absolute."""
    from robot_policy_suite.upstream.launch import launch, render
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *args: None)
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    base = tmp_path / "base"
    (base / "params").mkdir(parents=True)
    (base / "params/_METADATA").write_text("{}")
    jax = dict(task="t", prompt="p", data=dict(action_schema="ee6d20_anchor"),
               policy=dict(name="pi0", engine="openpi_jax", pretrained=str(base), horizon=30),
               train=dict(batch_size=32, gradient_accumulation=1, global_batch_size=256),
               upstream=dict(pi0=dict(manifest="prepared/manifest.json")))
    torch = dict(task="t", prompt="p", data=dict(action_schema="joint_rel", cameras=["ego"]),
                 policy=dict(name="pi05", engine="openpi_pytorch", horizon=50),
                 train=dict(batch_size=32, gradient_accumulation=1, global_batch_size=256),
                 upstream=dict(pi05=dict(manifest="prepared/joint_manifest.json")))
    torch_export = dict(torch, data=dict(torch["data"], action_schema="ee6d20_anchor"),
                        upstream=dict(pi05=dict(dataset="dataset")))
    jax_manifest = manifest_record(jax, action_schema="xr1_arms_delta14")
    jax_manifest["selection"].update(action_schema="xr1_arms_delta14", compile_arrays=True)
    (prepared / "manifest.json").write_text(json.dumps(jax_manifest))
    (prepared / "joint_manifest.json").write_text(json.dumps(manifest_record(torch)))
    (dataset / "RPS_EXPORT.json").write_text(json.dumps(dict(contract=export_contract(torch_export))))
    for index, (cfg, script) in enumerate(((jax, "train.py"), (torch, "train_pytorch.py"),
                                           (torch_export, "train_pytorch.py"))):
        output = tmp_path / f"output-{index}"
        site = openpi_site(tmp_path / f"site-{index}", script)
        plan = render(cfg, site, "train", output)
        launch(plan, execute=False)
        assert not output.exists()
        plan["prepare"]()
        model = cfg["policy"]["name"]
        key, relative_path = next(iter(cfg["upstream"][model].items()))
        assert not Path(relative_path).is_absolute()
        expected = dict(cfg, upstream={model: {key: str(tmp_path / relative_path)}})
        assert json.loads((output / "experiment.json").read_text()) == expected
        assert render(cfg, site, "train", output)
    capsys.readouterr()


def test_pi_engines_answer_what_their_trainer_reads():
    from robot_policy_suite.data import prepared
    from robot_policy_suite.methods.pi import ENGINES, prepared_inputs
    for engine, value in ENGINES.items():
        for model in value.models:
            for schema in ("ee6d20_anchor", "joint_rel"):
                cfg = dict(policy=dict(name=model, engine=engine), data=dict(action_schema=schema))
                assert prepared_inputs(cfg) == prepared.inputs(cfg)


def test_backend_entry_points_name_functions_that_exist():
    """Every "module:function" string names a top-level function of an existing module (read, not imported)."""
    import ast
    import importlib.util

    from robot_policy_suite import backends
    for backend in backends.available():
        for field in ("build_training", "load_runtime", "load_upstream_runtime", "upstream_launcher", "validate"):
            value = getattr(backend, field)
            if not isinstance(value, str):
                continue
            module, function = value.split(":")
            tree = ast.parse(Path(importlib.util.find_spec(module).origin).read_text())
            assert function in {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}, value


def test_groot_names_a_lerobot_export_instead_of_failing_on_a_missing_key(tmp_path, monkeypatch):
    from robot_policy_suite.methods.groot.launch import render
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *args: "rev")
    dataset = tmp_path / "lerobot"
    write_json(dataset / "RPS_EXPORT.json", dict(contract=dict(format="lerobot", action_schema="ee6d20_anchor"),
                                                cache_key="k", files={}))
    cfg = dict(task="t", prompt="p", data=dict(action_schema="ee6d20_anchor", cameras=["ego"], image_size=[16, 16]),
               policy=dict(name="groot", horizon=40, pretrained="base"), train=dict(policy_with("groot.yaml")["train"]),
               upstream=dict(groot=dict(dataset=str(dataset))))
    site = dict(backends=dict(groot=dict(repo=str(tmp_path), python="python")), training=dict(nodes=1, gpus_per_node=1))
    with pytest.raises(ValueError, match="not a GR00T export .*configs/policies/groot.yaml"):
        render(cfg, site, "train", tmp_path / "run")


@pytest.mark.parametrize(("policy", "key", "overrides"), [
    ("act.yaml", "backbone_repo", {}),
    ("act.yaml", "backbone_weights", {}),
    ("act.yaml", "text_encoder", {}),
    ("groot.yaml", "pretrained", {"init": "scratch"}),
    ("lingbot.yaml", "pretrained", {"init": "scratch"}),
    ("openvla.yaml", "pretrained", {"init": "scratch"}),
    ("pi0_openpi_jax.yaml", "pretrained", {}),
    ("smolvla.yaml", "pretrained", {"tokenizer": "/models/tokenizer"}),
    ("pi05_openpi_pytorch.yaml", "pretrained", {}),
    ("wall.yaml", "pretrained", {}),
])
def test_model_paths_report_unset_environment_variables(tmp_path, monkeypatch, policy, key, overrides):
    monkeypatch.delenv("RPS_TEST_MODEL_PATH", raising=False)
    cfg = policy_with(policy)
    cfg["policy"].update(overrides, **{key: "${RPS_TEST_MODEL_PATH}"})
    path = tmp_path / policy
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match=rf"policy.{key}.*set the environment variable RPS_TEST_MODEL_PATH"):
        experiment(TASK, path)
