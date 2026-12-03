"""Upstream launch plans, dry-run previews, robot client scripts and resume pointers."""

import json
import sys
from pathlib import Path
from subprocess import CompletedProcess

import pytest
import yaml

from robot_policy_suite.client.script import plan as script_plan
from robot_policy_suite.config import experiment
from robot_policy_suite.methods.xr1.launch import render as render_xr1
from robot_policy_suite.methods.xr1.launch import resolve_inputs
from robot_policy_suite.upstream.distributed import launcher
from robot_policy_suite.upstream.launch import launch, render

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_xr1_training_plan_translates_the_budget_and_writes_nothing_until_run(tmp_path, monkeypatch, capsys):
    """The XR1 plan maps RPS's steps, nodes, batch and learning rate to Hydra overrides, and writes
    nothing before `prepare` runs."""
    monkeypatch.setenv("XR1_PRETRAINED", "/checkpoints/xr1/model_states.pt")
    monkeypatch.setenv("RPS_NODE_RANK", "0")
    monkeypatch.setenv("RPS_MASTER_ADDR", "master.service")
    repo = tmp_path / "backend"
    (repo / "configs/data").mkdir(parents=True)
    data = repo / "configs/data/task.yaml"
    data.write_text("data:\n  params:\n    train_datasets:\n      paths: [data/selected]\n      normalize_path: data/selected/normalize.json\n")
    monkeypatch.setattr("robot_policy_suite.methods.xr1.launch.verify_checkout", lambda *args: None)
    site = dict(backends=dict(xr1=dict(repo=str(repo), python="/env/bin/python")), training=dict(nodes="4", gpus_per_node="8"))
    cfg = experiment(FIXTURES / "xr1_task.yaml", "configs/policies/xr1.yaml")
    cfg.setdefault("upstream", {})["xr1"] = dict(data_config=str(data))
    plan = render(cfg, site, "train", tmp_path / "run")
    argv = plan["argv"]
    assert "trainer.max_steps=10000" in argv and "trainer.num_nodes=4" in argv
    assert "--nproc-per-node=8" in argv and "data.params.train_datasets.batch_size=12" in argv
    assert "trainer.scheduler.params.max_lr=1e-05" in argv
    launch(plan, execute=False)  # As with --dry-run: print the plan and write nothing.
    assert not (tmp_path / "run").exists() and "methods.xr1.upstream_entry" in capsys.readouterr().out
    plan["prepare"]()
    task = yaml.safe_load((tmp_path / "run/code/configs/data/rps_task.yaml").read_text())
    assert task["data"]["params"]["train_datasets"]["paths"] == [str(repo / "data/selected")]
    with pytest.raises(ValueError, match="Batch mismatch"):
        render(cfg, {**site, "training": dict(nodes=2, gpus_per_node=8)}, "train", tmp_path / "bad")
    # Relative input paths resolve against the XR1 checkout.
    assert resolve_inputs(dict(paths=["data/task"], norm_file_path="data/norm.safetensors"), repo)["norm_file_path"] == str(repo / "data/norm.safetensors")

def test_client_script_uses_lan_bind_without_starting_script(tmp_path, monkeypatch, capsys):
    """The robot script gets a web control bound to all interfaces and the model server's address;
    --dry-run only prints the environment."""
    from robot_policy_suite.cli import main
    script = tmp_path / "run.sh"
    script.write_text("#!/bin/bash\nexit 88\n")
    plan = script_plan(script, "10.1.2.3", 7009)
    assert plan["env"]["WEB_CONTROL_HOST"] == "0.0.0.0"
    assert plan["env"]["MODEL_SERVER_HOST"] == "10.1.2.3"
    assert plan["argv"] == ["bash", str(script)]
    monkeypatch.setattr("os.execvpe", lambda *args: pytest.fail("dry-run started the robot script"))
    main(["client", "--script", str(script), "--server-host", "10.1.2.3", "--dry-run"])
    text = capsys.readouterr().out
    assert "export MODEL_SERVER_HOST=10.1.2.3" in text and "export MODEL_SERVER_PORT=7009" in text
    for missing in (["--script", str(script)], ["--server-host", "h"]):
        with pytest.raises(SystemExit):
            main(["client", *missing, "--dry-run"])


@pytest.mark.parametrize("policy", [
    dict(name="pi0", engine="openpi_jax"),
    dict(name="pi05", engine="openpi_pytorch"),
    dict(name="wall"),
    dict(name="lingbot"),
    dict(name="xr1"),
    dict(name="act"),
])
def test_training_only_launchers_reject_site_serving(policy):
    with pytest.raises(ValueError, match=r"rps serve --checkpoint.*without --site"):
        render(dict(policy=policy), {}, "serve", None, "checkpoint", runtime_args=("--device", "cpu"))


def test_resume_recovers_committed_step_after_stale_pointer(tmp_path):
    """A stale latest.json pointer and a partial save are ignored in favor of the newest completed step."""
    import json

    from robot_policy_suite.training.resume import latest_checkpoint
    for step in [2000, 4000]:
        path = tmp_path / f"step_{step:06d}"
        path.mkdir()
        (path / "COMPLETED.json").write_text(json.dumps(dict(step=step)))
    (tmp_path / "latest.json").write_text(json.dumps(dict(checkpoint=str(tmp_path / "step_002000"))))
    (tmp_path / ".step_006000.partial").mkdir()
    assert latest_checkpoint(tmp_path) == str(tmp_path / "step_004000")


def test_groot_site_serve_forwards_rps_options_and_requires_cache_output(tmp_path, monkeypatch):
    """GR00T site serving needs --output, rejects --config, runs from the checkout with the site's
    interpreter, and forwards RPS's serve options."""
    from robot_policy_suite import cli

    monkeypatch.chdir(tmp_path)
    cfg = dict(task="matching", policy=dict(name="groot"))
    monkeypatch.setattr(cli, "experiment", lambda task, policy: cfg)
    (tmp_path / "experiment.json").write_text(json.dumps(cfg))
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda repo, name: "pinned")
    plans = []
    monkeypatch.setattr("robot_policy_suite.upstream.launch.launch", lambda plan, execute: plans.append(plan))
    site = tmp_path / "machine" / "site.yaml"
    site.parent.mkdir()
    interpreter = site.parent / "python"
    interpreter.symlink_to(sys.executable)
    site.write_text(yaml.safe_dump(dict(backends=dict(groot=dict(repo="checkout", python="./python")))))
    args = ["serve", "--site", str(site), "--task", "task.yaml", "--policy", "policy.yaml",
            "--checkpoint", "checkpoint", "--transport", "zmq", "--record-dir", "recordings",
            "--device", "cuda:1", "--max-joint-step", "0", "--dry-run"]
    with pytest.raises(ValueError, match="GR00T site serving needs --output"):
        cli.main(args)
    with pytest.raises(ValueError, match="Remove --config.*GR00T"):
        cli.main([*args, "--output", "run", "--config", "deployment.yaml"])
    cli.main([*args, "--output", "run"])
    argv = plans[0]["argv"]
    assert plans[0]["cwd"] == str(site.parent / "checkout")
    assert argv[0] == str(interpreter)
    assert argv[argv.index("--transport"):] == [
        "--transport", "zmq", "--record-dir", str(tmp_path / "recordings"), "--max-joint-step", "0.0"]
    assert argv[argv.index("--device") + 1] == "cuda:1"


def test_groot_site_serve_forwards_explicit_experiment_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda repo, name: "pinned")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    cfg = dict(task="pick", policy=dict(name="groot"))
    bundled = checkpoint / "experiment.json"
    bundled.write_text(json.dumps(cfg))
    override = tmp_path / "experiment.json"
    override.write_text(json.dumps(dict(cfg, task="other")))
    site = dict(backends=dict(groot=dict(repo=str(tmp_path), python=sys.executable)))
    args = (cfg, site, "serve", tmp_path / "run", checkpoint)
    options = dict(runtime_args=("--experiment-dir", str(tmp_path)))
    assert render(*args, **options)["argv"][-2:] == list(options["runtime_args"])


def test_dry_run_describes_preparation_and_locked_commands(tmp_path, capsys):
    # The preview quotes the docstring of `prepare`, so that docstring is part of the expected output.
    def prepare():
        """Write the run configuration."""
        pytest.fail("dry-run called prepare")

    lock = tmp_path / "output.lock"
    launch(dict(argv=["train"], cwd=str(tmp_path), env={}, prepare=prepare,
                before=[["stats"]], before_lock=str(lock), distributed_before=[["distributed-stats"]]))
    preview = capsys.readouterr().out
    assert "# Preview only." in preview
    assert "# Arguments may change during launch preparation: Write the run configuration." in preview
    assert f"# The next 1 command(s) run under the lock {lock}.\nstats\ndistributed-stats" in preview
    assert not lock.exists()


def test_xr1_training_plan_rejects_wrong_checkout_revision(tmp_path, monkeypatch):
    """A checkout at another revision is rejected with instructions for checking out the pinned one."""
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.subprocess.run",
                        lambda argv, **kwargs: CompletedProcess(argv, 0, "unexpected"))
    site = dict(backends=dict(xr1=dict(repo=str(tmp_path), python=sys.executable)))
    with pytest.raises(ValueError, match=r"xr1 checkout .* unexpected; RPS supports") as error:
        render_xr1({}, site, "train", tmp_path / "run")
    assert "python3 envs/checkout.py xr1 NEW_CHECKOUT_DIR" in str(error.value)
    assert "new directory, then set backends.xr1.repo" in str(error.value)


def test_launch_previews_removed_environment_variables(monkeypatch, tmp_path, capsys):
    """The preview unsets, before the command, variables the plan's environment drops, and omits
    unchanged ones."""
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("RPS_KEEP", "same")
    launch(dict(argv=["train"], cwd=str(tmp_path), env={"RPS_KEEP": "same"}))
    preview = capsys.readouterr().out.splitlines()
    assert preview.index("unset JAX_PLATFORMS") < preview.index("train")
    assert all("RPS_KEEP" not in line for line in preview)


@pytest.mark.parametrize("site, message", [
    ({"backends": {"groot": {}}}, r"Set backends\.groot\.repo"),
    ({"backends": {"groot": {"repo": "${RPS_ENVS}/groot"}}},
     r"backends\.groot\.repo .*set the environment variable RPS_ENVS"),
    ({"backends": {"groot": {"repo": "missing", "python": "${RPS_ENVS}/bin/python"}}},
     r"backends\.groot\.python .*set the environment variable RPS_ENVS"),
])
def test_site_backend_reports_config_errors_before_probing_checkout(site, message, tmp_path, monkeypatch):
    monkeypatch.delenv("RPS_ENVS", raising=False)
    with pytest.raises(ValueError, match=message):
        render(dict(policy=dict(name="groot")), site, "serve", tmp_path)


def test_launch_prints_and_executes_prepared_argv(tmp_path, monkeypatch, capsys):
    """When executing, the printed and executed command are the arguments as rewritten by `prepare`."""
    plan = dict(argv=["train", "initial"], cwd=str(tmp_path), env={})

    def prepare():
        plan["argv"] = ["train", "updated"]

    calls = []
    monkeypatch.setattr("os.chdir", lambda path: None)
    monkeypatch.setattr("os.execvpe", lambda command, argv, env: calls.append(argv))
    launch(dict(plan, prepare=prepare), execute=False)
    assert "Arguments may change" in capsys.readouterr().out
    plan["prepare"] = prepare
    launch(plan, execute=True)
    result = capsys.readouterr().out
    assert "updated" in result and "initial" not in result
    assert calls == [["train", "updated"]]


def test_launcher_accepts_site_counts_from_placeholders(tmp_path, monkeypatch):
    from robot_policy_suite.config import load

    monkeypatch.setenv("RPS_TEST_GPUS", "2")
    site = tmp_path / "site.yaml"
    site.write_text("training:\n  nodes: '1'\n  gpus_per_node: ${RPS_TEST_GPUS}\n")
    cmd = launcher("python", load(site)["training"], dict(
        batch_size=2, gradient_accumulation=1, global_batch_size=4))
    assert "--nnodes=1" in cmd and "--nproc-per-node=2" in cmd


@pytest.mark.parametrize("site_tmp", [False, True])
def test_groot_site_serve_preserves_resolved_tmpdir_in_child(tmp_path, monkeypatch, site_tmp):
    """The served child sees TMPDIR as resolved from the site's tmp_dir, or else from RPS_TMPDIR."""
    import os

    from robot_policy_suite import cli

    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda repo, name: "pinned")
    node_tmp = tmp_path / "node"
    monkeypatch.setenv("RPS_TMPDIR", str(node_tmp))
    backend = dict(repo=str(tmp_path), python=sys.executable)
    if site_tmp:
        backend["tmp_dir"] = str(tmp_path / "site")
    cfg = dict(task="test", policy=dict(name="groot"))
    (tmp_path / "experiment.json").write_text(json.dumps(cfg))
    plan = render(cfg, dict(backends=dict(groot=backend)), "serve",
                  tmp_path / "run", tmp_path / "checkpoint", runtime_args=("--experiment-dir", str(tmp_path)))
    expected = backend.get("tmp_dir", str(node_tmp))
    assert plan["env"]["TMPDIR"] == expected
    # Run the planned CLI arguments in-process under the planned environment.
    for key, value in plan["env"].items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr("robot_policy_suite.serve.server.serve", lambda **options: os.environ["TMPDIR"])
    assert cli.main(plan["argv"][4:]) == expected
