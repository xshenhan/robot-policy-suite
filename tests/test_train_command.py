"""`rps prepare` writes what the policy's trainer reads; `rps train --data` runs that trainer."""
import json
import os
import shlex
import sys
import types

import pytest
import yaml
from prepared_records import export_contract, manifest_record

from robot_policy_suite import cli
from robot_policy_suite.backends import Backend, upstream_trainer
from robot_policy_suite.data import prepared
from robot_policy_suite.data.manifest import trainer_allows_short_episodes
from robot_policy_suite.training.checkpoints import mark_completed
from robot_policy_suite.upstream.launch import site_backend

TRAIN = dict(batch_size=2, gradient_accumulation=1, global_batch_size=8, max_steps=10, seed=0)


def config(name, engine=None, schema="ee6d20_anchor", **upstream):
    """Return a minimal experiment config for policy `name`, with optional engine and upstream settings."""
    cfg = dict(task="t", prompt="p", data=dict(action_schema=schema, fps=30), policy=dict(name=name, horizon=40),
               train=dict(TRAIN))
    if engine:
        cfg["policy"]["engine"] = engine
    if upstream:
        cfg["upstream"] = {name: upstream}
    return cfg


@pytest.mark.parametrize("name, engine, upstream", [
    ("act", None, False), ("openvla", None, False), ("smolvla", None, False),
    ("groot", None, True), ("wall", None, True), ("lingbot", None, True), ("xr1", None, True),
    ("pi05", "rps", False), ("pi05", "openpi_pytorch", True), ("pi05", "openpi_jax", True),
    ("pi0", "rps", False), ("pi0", "openpi_jax", True),
])
def test_policy_selects_the_trainer(name, engine, upstream):
    assert upstream_trainer(config(name, engine)) is upstream


@pytest.mark.parametrize("name, engine, schema, reads", [
    ("act", None, "ee6d20_anchor", [("manifest", "manifest"), ("normalize", "normalize")]),
    ("pi05", "rps", "ee_rel", [("manifest", "manifest"), ("normalize", "normalize")]),
    ("groot", None, "ee_rel", [("dataset", "groot")]),
    ("wall", None, "ee6d20_anchor", [("dataset", "wall")]),
    ("lingbot", None, "joint_abs", [("dataset", "lingbot")]),
    ("xr1", None, "ee_rel", [("data_config", "xr1")]),
    ("pi05", "openpi_pytorch", "ee6d20_anchor", [("dataset", "lerobot")]),
    ("pi05", "openpi_pytorch", "ee_rel", [("manifest", "manifest")]),
    ("pi0", "openpi_jax", "joint_rel", [("manifest", "manifest")]),
])
def test_each_trainer_reads_one_kind_of_prepared_data(name, engine, schema, reads):
    assert prepared.inputs(config(name, engine, schema)) == reads


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """Keep cache variables and launcher settings from leaking between tests; return a 1 x 4 GPU site file."""
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for key in ("LOCAL_RANK", "RPS_NODE_RANK", "NODE_RANK", "RANK", "RPS_MASTER_ADDR", "MASTER_ADDR",
                "RPS_MASTER_PORT", "MASTER_PORT"):
        os.environ.pop(key, None)
    site = tmp_path / "site.yaml"
    site.write_text(yaml.safe_dump(dict(training=dict(nodes=1, gpus_per_node=4), backends={})))
    return site


def use(monkeypatch, cfg):
    """Make the CLI load `cfg` whatever task and policy it is given."""
    monkeypatch.setattr(cli, "experiment", lambda task, policy: cfg)


def capture_launch(monkeypatch):
    """Record `(plan, execute)` for each launch instead of running it."""
    calls = []
    monkeypatch.setattr("robot_policy_suite.upstream.launch.launch",
                        lambda plan, execute=False: calls.append((plan, execute)))
    return calls


def capture_render(monkeypatch):
    """Record a copy of the config and the mode of each render instead of rendering."""
    rendered = []
    monkeypatch.setattr("robot_policy_suite.upstream.launch.render",
                        lambda c, site, mode, output: rendered.append((json.loads(json.dumps(c)), mode)) or {})
    return rendered


def fake_prepare(monkeypatch, written):
    """Replace the manifest, statistics and exporters with stand-ins that append what was asked for to
    `written`."""
    def manifest(cfg, path, horizon, *, allow_short=False):
        assert allow_short is trainer_allows_short_episodes(cfg)
        arrays = path.parent / "arrays"
        arrays.mkdir()
        array = arrays / "episode.npy"
        array.touch()
        record = manifest_record(cfg, episodes=[dict(array_path=str(array), num_frames=horizon)],
                                 total_frames=horizon)
        path.write_text(json.dumps(record))
        written.append("manifest")
        return record

    def normalize(manifest, output, horizon, max_samples, seed):
        output.write_text("{}")
        written.append("normalize")

    def export(kind):
        def run(cfg, manifest, output):
            (output / "meta").mkdir(parents=True)
            (output / "meta/info.json").write_text(json.dumps(dict(fps=cfg["data"]["fps"])))
            (output / "RPS_EXPORT.json").write_text(json.dumps(dict(contract=export_contract(cfg))))
            written.append(kind)
        return run

    def converted_export(source, output, backend, kind, cfg):
        assert output.name == backend
        (output / "meta").mkdir(parents=True)
        (output / "meta/info.json").write_text(json.dumps(dict(fps=cfg["data"]["fps"])))
        (output / "RPS_NATIVE_EXPORT.json").write_text(json.dumps(dict(contract=export_contract(cfg), source=str(source))))
        written.append(kind)

    def wall_lingbot(source, output, backend):
        assert (source / "meta/info.json").is_file()
        output.mkdir()
        written.append("wall_lingbot")

    def wall_lingbot_spaces(cfg, manifest, output, backend, *, published_manifest=None):
        converted_export(manifest, output, backend, "wall_lingbot_spaces", cfg)

    monkeypatch.setattr("robot_policy_suite.data.manifest.create", manifest)
    monkeypatch.setattr("robot_policy_suite.data.normalize.compute", normalize)
    monkeypatch.setattr("robot_policy_suite.data.export.groot.export", export("groot"))
    monkeypatch.setattr("robot_policy_suite.data.export.lerobot.export", export("lerobot"))
    monkeypatch.setattr("robot_policy_suite.data.export.wall_lingbot.export", wall_lingbot)
    monkeypatch.setattr("robot_policy_suite.data.export.wall_lingbot_spaces.export", wall_lingbot_spaces)


@pytest.mark.parametrize("name, engine, schema, steps, files", [
    ("act", None, "ee6d20_anchor", ["manifest", "normalize"], ["manifest", "normalize"]),
    ("groot", None, "ee_rel", ["manifest", "groot"], ["groot", "manifest"]),
    ("pi05", "openpi_pytorch", "ee6d20_anchor", ["manifest", "lerobot"], ["lerobot", "manifest"]),
    ("pi05", "openpi_pytorch", "ee_rel", ["manifest"], ["manifest"]),
    ("wall", None, "ee_rel", ["manifest", "wall_lingbot_spaces"], ["manifest", "wall"]),
    ("lingbot", None, "ee6d20_anchor", ["manifest", "lerobot", "wall_lingbot"], ["lerobot", "lingbot", "manifest"]),
])
def test_prepare_writes_what_the_trainer_reads(monkeypatch, tmp_path, name, engine, schema, steps, files):
    written = []
    fake_prepare(monkeypatch, written)
    cfg = config(name, engine, schema)
    prepared.prepare(cfg, tmp_path / "prep")
    marker = json.loads((tmp_path / "prep" / prepared.MARKER).read_text())
    assert written == steps and sorted(marker["files"]) == files
    output = tmp_path / "prep"
    assert prepared.locate(cfg, output) == {key: str(output / marker["files"][kind])
                                            for key, kind in prepared.inputs(cfg)}
    assert all((output / path).exists() for path in marker["files"].values())
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["episodes"][0]["array_path"] == str(output / "arrays/episode.npy")


def test_prepare_refuses_to_overwrite(monkeypatch, tmp_path):
    fake_prepare(monkeypatch, [])
    prepared.prepare(config("act"), tmp_path)
    with pytest.raises(FileExistsError, match="new output directory"):
        prepared.prepare(config("act"), tmp_path)


def test_xr1_prepares_its_own_layout_from_one_converter_output(monkeypatch, tmp_path):
    calls = []

    def prepare_xr1(source, output, exclude_files=(), schemas=None, videos=True, xr1_repo=None, max_steps=10000,
                    *, task_config=None):
        calls.append((source, output, exclude_files, schemas, max_steps, task_config))
        (output / "configs").mkdir(parents=True)
        (output / "report.json").write_text(json.dumps(export_contract(task_config)))
        (output / "configs/ee_rel.yaml").write_text(yaml.safe_dump(dict(paths=[str(output / "data")])))

    monkeypatch.setattr("robot_policy_suite.data.xr1_native.prepare", prepare_xr1)
    cfg = config("xr1", schema="ee_rel")
    holdout = tmp_path / "holdout.txt"
    holdout.write_text("held_out_episode.json\n")
    cfg["data"].update(roots=[str(tmp_path / "converted/data")], exclude_files=[str(holdout)])
    prepared.prepare(cfg, tmp_path / "prep")
    assert calls == [(tmp_path / "converted", tmp_path / "prep/xr1", [str(holdout)], ["ee_rel"],
                      TRAIN["max_steps"], cfg)]
    published_config = tmp_path / "prep/xr1/configs/ee_rel.yaml"
    assert prepared.locate(cfg, tmp_path / "prep") == dict(data_config=str(published_config))
    assert yaml.safe_load(published_config.read_text()) == dict(paths=[str(tmp_path / "prep/xr1/data")])
    cfg["data"]["roots"] = ["a/data", "b/data"]
    with pytest.raises(ValueError, match="one converter output"):
        prepared.prepare(cfg, tmp_path / "other")


def test_prepared_data_must_fit_the_trainer(monkeypatch, tmp_path):
    fake_prepare(monkeypatch, [])
    prepared.prepare(config("groot", schema="ee_rel"), tmp_path / "groot")
    with pytest.raises(ValueError, match="has no normalize data for act"):
        prepared.locate(config("act", schema="ee_rel"), tmp_path / "groot")
    with pytest.raises(ValueError, match="records data.action_schema='ee_rel', expected 'joint_rel'"):
        prepared.locate(config("groot", schema="joint_rel"), tmp_path / "groot")
    with pytest.raises(ValueError, match="PREPARED.json is missing"):
        prepared.locate(config("act"), tmp_path / "empty")


def test_prepare_prints_the_train_command(monkeypatch, isolated, tmp_path, capsys):
    fake_prepare(monkeypatch, [])
    use(monkeypatch, config("groot", schema="ee_rel"))
    task, policy, data = "task with spaces.yaml", "policy's.yaml", str(tmp_path / "prep dir")
    cli.main(["prepare", "--task", task, "--policy", policy, "--output", data])
    command = capsys.readouterr().out.split("Train with:\n", 1)[1]
    assert shlex.split(command) == [
        "rps", "train", "--task", task, "--policy", policy, "--data", data, "--site", "SITE.yaml",
        "--output", "RUN_DIR",
    ]


def test_upstream_trainer_reads_prepared_data(monkeypatch, isolated, tmp_path):
    fake_prepare(monkeypatch, [])
    cfg = config("groot", schema="ee_rel")
    prepared.prepare(cfg, tmp_path / "prep")
    use(monkeypatch, cfg)
    rendered, calls = capture_render(monkeypatch), capture_launch(monkeypatch)
    base = ["train", "--task", "t", "--policy", "p", "--site", str(isolated), "--output", str(tmp_path / "run")]
    cli.main(base + ["--data", str(tmp_path / "prep"), "--dry-run"])
    cli.main(base + ["--data", str(tmp_path / "prep")])
    assert [mode for _, mode in rendered] == ["train", "train"] and [e for _, e in calls] == [False, True]
    assert rendered[0][0]["upstream"]["groot"]["dataset"] == str(tmp_path / "prep/groot")


def test_policy_yaml_paths_still_work_without_data(monkeypatch, isolated, tmp_path):
    use(monkeypatch, config("groot", schema="ee_rel", dataset="/exports/groot"))
    rendered = capture_render(monkeypatch)
    capture_launch(monkeypatch)
    cli.main(["train", "--task", "t", "--policy", "p", "--site", str(isolated), "--output", str(tmp_path)])
    assert rendered[0][0]["upstream"]["groot"]["dataset"] == "/exports/groot"


@pytest.mark.parametrize("cfg, message", [
    (config("groot"), r"Set upstream.groot.dataset; or pass --data"),
    (config("groot", dataset="${RPS_GROOT_DATASET}"), r"set the environment variable RPS_GROOT_DATASET"),
    (config("wall", dataset="/w", config="${RPS_WALL_RECIPE}"), "configs/upstream/wall.yaml"),
])
def test_missing_upstream_inputs_are_named(monkeypatch, isolated, tmp_path, cfg, message):
    use(monkeypatch, cfg)
    capture_render(monkeypatch)
    with pytest.raises(ValueError, match=message):
        cli.main(["train", "--task", "t", "--policy", "p", "--site", str(isolated), "--output", str(tmp_path)])


@pytest.mark.parametrize("extra, message", [
    ([], "--site"), (["--manifest", "m", "--normalize", "n"], "instead of --manifest"), (["--resume-latest"], "--resume")])
def test_upstream_trainer_rejects_rps_training_options(monkeypatch, isolated, tmp_path, extra, message):
    use(monkeypatch, config("xr1", data_config="/xr1.yaml"))
    site = [] if not extra else ["--site", str(isolated)]
    with pytest.raises(ValueError, match=message):
        cli.main(["train", "--task", "t", "--policy", "p", "--output", str(tmp_path), *site, *extra])


def test_rps_loop_needs_prepared_data(monkeypatch, isolated, tmp_path):
    use(monkeypatch, config("act"))
    with pytest.raises(ValueError, match="pass --data"):
        cli.main(["train", "--task", "t", "--policy", "p", "--output", str(tmp_path)])


def test_rps_loop_reads_prepared_data(monkeypatch, isolated, tmp_path, capsys):
    fake_prepare(monkeypatch, [])
    prepared.prepare(config("act"), tmp_path / "prep")
    capsys.readouterr()
    use(monkeypatch, config("act"))
    monkeypatch.setitem(sys.modules, "robot_policy_suite.training.loop", None)  # Importing it would fail.
    cli.main(["train", "--task", "t", "--policy", "p", "--data", str(tmp_path / "prep"), "--output",
              str(tmp_path / "run"), "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["trainer"] == "rps" and plan["manifest"] == str(tmp_path / "prep/manifest.json")
    assert plan["normalize"] == str(tmp_path / "prep/normalize.json")


def test_site_starts_one_rps_worker_per_gpu(monkeypatch, isolated, tmp_path):
    use(monkeypatch, config("act"))
    calls = capture_launch(monkeypatch)
    mark_completed(tmp_path / "run/step_000001", 1)
    cli.main(["train", "--task", "t", "--policy", "p", "--manifest", "m", "--normalize", "n",
              "--site", str(isolated), "--output", str(tmp_path / "run"), "--resume-latest"])
    (plan, execute), = calls
    argv = plan["argv"]
    assert execute and argv[0] == sys.executable and "torch.distributed.run" in argv and "--nproc-per-node=4" in argv
    worker = argv[argv.index("-m", argv.index("torch.distributed.run") + 1):]
    assert worker == ["-m", "robot_policy_suite.cli", "train", "--task", "t", "--policy", "p", "--manifest", "m",
                      "--normalize", "n", "--output", str(tmp_path / "run"), "--resume-latest"]
    assert plan["env"]["TMPDIR"] == str(tmp_path / "run/cache/tmp")


def test_rps_loop_dry_run_shows_resolved_resume(monkeypatch, tmp_path, capsys):
    use(monkeypatch, config("act"))
    checkpoint = tmp_path / "step_000007"
    mark_completed(checkpoint, 7)
    monkeypatch.setitem(sys.modules, "robot_policy_suite.training.loop", None)
    cli.main(["train", "--task", "t", "--policy", "p", "--manifest", "m", "--normalize", "n",
              "--output", str(tmp_path), "--resume-latest", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["resume"] == str(checkpoint)


def test_resume_latest_without_a_checkpoint_starts_fresh(monkeypatch, tmp_path, capsys):
    # The same command launches a run and restarts it after a preemption before its first checkpoint.
    use(monkeypatch, config("act"))
    cli.main(["train", "--task", "t", "--policy", "p", "--manifest", "m", "--normalize", "n",
              "--output", str(tmp_path), "--resume-latest", "--dry-run"])
    out = capsys.readouterr().out
    assert "No completed checkpoint found" in out
    assert json.loads(out[out.index("{"):])["resume"] is None


def test_site_batch_must_match_the_allocation(monkeypatch, isolated, tmp_path):
    cfg = config("act")
    cfg["train"]["global_batch_size"] = 16
    use(monkeypatch, cfg)
    capture_launch(monkeypatch)
    with pytest.raises(ValueError, match="Allocation and accumulation do not match explicit GBS"):
        cli.main(["train", "--task", "t", "--policy", "p", "--manifest", "m", "--normalize", "n",
                  "--site", str(isolated), "--output", str(tmp_path)])


def test_workers_train_in_process(monkeypatch, isolated, tmp_path):
    cfg = config("act")
    use(monkeypatch, cfg)
    trained = []
    loop = types.SimpleNamespace(train=lambda *a: trained.append(a))
    monkeypatch.setitem(sys.modules, "robot_policy_suite.training.loop", loop)
    os.environ["LOCAL_RANK"] = "0"  # Set by torchrun in every worker.
    cli.main(["train", "--task", "t", "--policy", "p", "--manifest", "m", "--normalize", "n",
              "--site", str(isolated), "--output", str(tmp_path)])
    assert trained == [(cfg, "m", "n", str(tmp_path), None)]


def test_site_interpreter_is_required():
    with pytest.raises(ValueError, match=r"Set backends\.groot\.python .*envs/setup.sh"):
        site_backend({"backends": {"groot": {"repo": "checkout"}}}, "groot")
    backend = dict(repo="checkout", python="/envs/groot/bin/python")
    assert site_backend({"backends": {"groot": backend}}, "groot") == backend


def write_task(root, schema):
    """Write a task file that reads the episodes under `root/source` in action space `schema`."""
    path = root / f"task_{schema}.yaml"
    path.write_text(yaml.safe_dump(dict(task="demo", prompt="pick up the object", data=dict(
        roots=[str(root / "source")], action_schema=schema, fps=30, cameras=["ego", "wrist_left", "wrist_right"],
        image_size=[16, 16], compile_arrays=True, min_frames=1))))
    return str(path)


def test_rps_loop_from_prepare_to_train(joint_episode, isolated, capsys):
    task, policy, data = write_task(joint_episode, "joint_rel"), "configs/policies/act.yaml", str(joint_episode / "prep")
    cli.main(["prepare", "--task", task, "--policy", policy, "--output", data])
    cli.main(["validate", "--task", task, "--policy", policy, "--data", data])
    capsys.readouterr()
    cli.main(["train", "--task", task, "--policy", policy, "--data", data, "--output", str(joint_episode / "run"),
              "--dry-run"])
    assert json.loads(capsys.readouterr().out)["normalize"] == str(joint_episode / "prep/normalize.json")


def test_upstream_trainer_from_prepare_to_train(joint_episode, isolated, monkeypatch):
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *args: None)
    os.environ.update(RPS_NODE_RANK="0", MASTER_ADDR="10.0.0.1", WALL_PRETRAINED="/models/wall")
    (joint_episode / "repo").mkdir()
    site = joint_episode / "wall_site.yaml"  # wall.yaml: 4 nodes x 8 GPUs x batch 4 = global batch 128.
    interpreter = joint_episode / "python"
    interpreter.symlink_to(sys.executable)
    site.write_text(yaml.safe_dump(dict(backends=dict(wall=dict(repo="repo", python="./python")),
                                        training=dict(nodes=4, gpus_per_node=8))))
    task, policy, data = write_task(joint_episode, "joint_rel"), "configs/policies/wall.yaml", str(joint_episode / "prep")
    cli.main(["prepare", "--task", task, "--policy", policy, "--output", data])
    calls = capture_launch(monkeypatch)
    cli.main(["train", "--task", task, "--policy", policy, "--data", data, "--site", str(site),
              "--output", str(joint_episode / "run")])
    (plan, execute), = calls
    plan["prepare"]()
    recipe = yaml.safe_load((joint_episode / "run/recipe-node0.yaml").read_text())
    assert recipe["data"]["lerobot_config"]["root"] == str(joint_episode / "prep/wall")
    experiment = json.loads((joint_episode / "run/experiment.json").read_text())
    assert experiment["upstream"]["wall"]["dataset"] == str(joint_episode / "prep/wall")  # Serving finds the export here.
    assert execute and plan["argv"][0] == str(interpreter)
    assert plan["cwd"] == str(joint_episode / "repo")


def test_site_training_accepts_unequal_rank_batches_only_for_rps(monkeypatch, isolated, tmp_path):
    from robot_policy_suite.upstream.distributed import launcher

    cfg = config("act")
    cfg["train"].update(rank_batch_sizes=[2, 2, 1, 1], global_batch_size=6)
    use(monkeypatch, cfg)
    calls = capture_launch(monkeypatch)
    cli.main(["train", "--task", "t", "--policy", "p", "--manifest", "m", "--normalize", "n",
              "--site", str(isolated), "--output", str(tmp_path)])
    assert "--nproc-per-node=4" in calls[0][0]["argv"]
    with pytest.raises(ValueError, match="Batch mismatch"):
        launcher(sys.executable, dict(nodes=1, gpus_per_node=4), cfg["train"])


def test_plugin_upstream_trainer_uses_experiment_paths(monkeypatch, isolated, tmp_path):
    from robot_policy_suite import backends

    def render(cfg, site, mode, output, checkpoint, host, port):
        return {"dataset": cfg["upstream"]["custom"]["dataset"], "mode": mode}

    backends.available()
    monkeypatch.setitem(backends._REGISTRY, "custom", Backend("custom", "Custom", upstream_launcher=render))
    use(monkeypatch, config("custom", dataset="custom-data"))
    calls = capture_launch(monkeypatch)
    args = ["train", "--task", "t", "--policy", "p", "--site", str(isolated), "--output", str(tmp_path), "--dry-run"]
    cli.main(args)
    assert calls == [({"dataset": "custom-data", "mode": "train"}, False)]


@pytest.mark.parametrize("target,schema,flag,required", [
    ("wall", "joint_abs", "--source", "--manifest"),
    ("lingbot", "ee6d20_anchor", "--manifest", "--source"),
    ("groot", "ee_rel", "--source", "--manifest"),
])
def test_export_reports_action_schema_and_required_input(monkeypatch, isolated, tmp_path, target, schema, flag, required):
    use(monkeypatch, config("groot", schema=schema))
    with pytest.raises(ValueError, match=f"data.action_schema={schema!r}.*{required}"):
        cli.main(["export", "--task", "t", "--policy", "p", "--output", str(tmp_path / "export"),
                  "--format", target, flag, "input"])


def test_prepare_rejects_unsupported_upstream_plugin(monkeypatch, tmp_path):
    from robot_policy_suite import backends

    backends.available()
    backend = backends.Backend("custom", "Custom trainer", upstream_launcher="plugin:launch")
    monkeypatch.setitem(backends._REGISTRY, backend.name, backend)
    cfg = config(backend.name)
    cfg["data"]["roots"] = ["${MISSING_DATA}"]
    use(monkeypatch, cfg)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=r"RPS does not prepare data for custom.*rps train.*without --data"):
        prepared.prepare(cfg, output)
    assert list(tmp_path.iterdir()) == []


def test_dual_trainer_lists_both_trainers(capsys):
    cli.main(["backends"])
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["pi05"]["trainer"] == "RPS training loop or upstream trainer (policy.engine)"


@pytest.mark.parametrize("batch_settings, site", [
    (dict(global_batch_size=2), False),
    (dict(global_batch_size=8), True),
    (dict(global_batch_size=3, rank_batch_sizes=[2, 1]), True),
])
def test_prepare_prints_site_for_rps_multi_device_batches(monkeypatch, isolated, tmp_path, capsys, batch_settings, site):
    fake_prepare(monkeypatch, [])
    cfg = config("act")
    cfg["train"].update(batch_settings)
    use(monkeypatch, cfg)
    cli.main(["prepare", "--task", "t", "--policy", "p", "--output", str(tmp_path / "prep")])
    output = capsys.readouterr().out
    command = shlex.split(output.split("Train with:\n", 1)[1])
    assert ("--site" in command) is site
    if site:
        assert command[command.index("--site") + 1] == "<site.yaml>"
        assert "batch settings require multiple devices" in output
