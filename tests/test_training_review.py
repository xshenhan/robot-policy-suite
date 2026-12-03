"""Training and serving edge cases: complete-chunk losses, progress, resume, launch inputs and validation."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from prepared_records import export_contract, manifest_record

from robot_policy_suite.config import experiment
from robot_policy_suite.training.progress import ProgressWriter

ROOT = Path(__file__).resolve().parents[1]


def test_lerobot_loss_and_ddp_weight_use_complete_chunks():
    import torch

    from robot_policy_suite.methods._lerobot_vla.model import LerobotVLA
    from robot_policy_suite.training.batches import ddp_loss_scale

    model = LerobotVLA.__new__(LerobotVLA)
    torch.nn.Module.__init__(model)
    model.inputs = lambda batch: {}
    model.policy = SimpleNamespace(forward=lambda inputs, reduction: (inputs["action"], None))
    batches = [
        dict(action=torch.tensor([2., 7.]), complete=torch.tensor([True, False])),
        dict(action=torch.tensor([4., 6., 8.]), complete=torch.tensor([True, True, False])),
    ]
    weights = [model.loss_denominator(batch).item() for batch in batches]
    assert weights == [1, 2]
    mean = sum(model(batch) * ddp_loss_scale(weight, sum(weights), 2)
               for batch, weight in zip(batches, weights, strict=True)) / 2
    # Only the complete chunks 2, 4 and 6 count, and their mean is 4.
    assert mean.item() == pytest.approx(4)


def test_openpi_jax_requires_params_only_for_pretrained(tmp_path, monkeypatch):
    from robot_policy_suite.methods.pi.openpi_jax import launch

    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *args: None)
    script = tmp_path / "scripts/train.py"
    script.parent.mkdir()
    script.touch()
    site = dict(backends=dict(pi0=dict(repo=str(tmp_path), python="python")),
                training=dict(nodes=1, gpus_per_node=1))
    manifest = tmp_path / "manifest.json"
    cfg = dict(task="test", prompt="pick", data=dict(action_schema="joint_abs"),
               policy=dict(name="pi0", init="scratch", engine="openpi_jax", horizon=50),
               train=dict(batch_size=2, global_batch_size=2, gradient_accumulation=1),
               upstream=dict(pi0=dict(manifest=str(manifest))))
    manifest.write_text(json.dumps(manifest_record(cfg, total_frames=1)))
    assert launch.render(cfg, site, "train", tmp_path / "output")["argv"]
    cfg["policy"]["init"] = "pretrained"
    with pytest.raises(ValueError, match="Set policy.pretrained"):
        launch.render(cfg, site, "train", tmp_path / "output")
    cfg["policy"]["pretrained"] = str(tmp_path / "base")
    with pytest.raises(FileNotFoundError, match="params/_METADATA"):
        launch.render(cfg, site, "train", tmp_path / "output")


def test_lingbot_recipe_uses_policy_horizon_for_anchor_export(tmp_path):
    from robot_policy_suite.methods._wall_lingbot.launch import lingbot_recipe

    recipe = yaml.safe_load((ROOT / "configs/upstream/lingbot.yaml").read_text())
    cfg = yaml.safe_load((ROOT / "configs/policies/lingbot.yaml").read_text())
    cfg["data"] = dict(action_schema="ee6d20_anchor")
    cfg["policy"].update(horizon=17, pretrained=str(tmp_path / "base"))
    assert lingbot_recipe(recipe, cfg, tmp_path / "data", tmp_path)["train"]["chunk_size"] == 17


@pytest.mark.parametrize("asset", ["backbone_repo", "backbone_weights"])
def test_act_missing_configured_dino_asset_fails(tmp_path, monkeypatch, asset):
    import torch

    from robot_policy_suite.methods.act.model import upstream_model

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    repo, weights = tmp_path / "facebookresearch_dinov2_main", tmp_path / "checkpoints/dinov2_vits14_pretrain.pth"
    repo.mkdir()
    weights.parent.mkdir()
    weights.touch()
    cfg = yaml.safe_load((ROOT / "configs/policies/act.yaml").read_text())
    cfg["data"] = dict(action_schema="ee6d20_anchor", cameras=["ego"])
    cfg["policy"][asset] = str(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match=f"missing at .*missing; set policy.{asset}"):
        upstream_model(cfg)


def test_warmup_steps_is_required_only_by_cosine(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs/policies/act.yaml").read_text())
    policy = tmp_path / "act.yaml"
    task = ROOT / "tests/fixtures/task.yaml"
    cfg["train"].update(scheduler="multistep", decay_milestones=[100])
    policy.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="multistep does not read train.warmup_steps"):
        experiment(task, policy)
    cfg["train"].pop("warmup_steps")
    policy.write_text(yaml.safe_dump(cfg))
    assert experiment(task, policy)["train"]["scheduler"] == "multistep"
    cfg["train"].pop("decay_milestones")
    cfg["train"].pop("scheduler")
    policy.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="Set train.warmup_steps"):
        experiment(task, policy)


def test_progress_omits_first_rate_without_start_baseline(tmp_path):
    times = iter([10., 14., 21., 27., 30.])
    writer = ProgressWriter(tmp_path, 32, clock=lambda: next(times))
    assert "seconds_per_step" not in writer.log(100, {"loss": 1})
    assert writer.log(102, {"loss": 1})["seconds_per_step"] == 2
    writer = ProgressWriter(tmp_path, 32, clock=lambda: next(times))
    assert "seconds_per_step" not in writer.log(200, {"loss": 1})
    writer.begin(201)
    assert writer.log(202, {"loss": 1})["seconds_per_step"] == 3


def test_openvla_training_and_serving_reject_wrong_per_sample_token_counts(monkeypatch):
    import sys

    import torch

    from robot_policy_suite.methods.openvla.model import OpenVLA

    monkeypatch.setitem(sys.modules, "prismatic.training.train_utils", SimpleNamespace(
        get_current_action_mask=lambda labels: labels > 0, get_next_actions_mask=lambda labels: labels < 0))
    model = OpenVLA.__new__(OpenVLA)
    torch.nn.Module.__init__(model)
    model.cfg, model.action_dim = dict(policy=dict(horizon=1, execution_horizon=1)), 2
    model.projector = None
    model.backbone = lambda **kwargs: SimpleNamespace(hidden_states=[torch.zeros(2, 6, 4)])
    model.base_model = lambda: SimpleNamespace(vision_backbone=SimpleNamespace(
        get_num_patches=lambda: 1, get_num_images_in_input=lambda: 1))
    batch = dict(input_ids=None, attention_mask=None, pixel_values=None, state=None,
                 labels=torch.tensor([[0, 1, 1, 1], [0, 1, 0, 0]]))
    for predict in (model, model.predict):
        with pytest.raises(ValueError, match="action-token mask"):
            predict(batch)


def test_openpi_launchers_use_the_same_site_pythonpath(tmp_path, monkeypatch):
    from robot_policy_suite.methods.pi.openpi_jax import launch as jax
    from robot_policy_suite.methods.pi.openpi_pytorch import launch as pytorch

    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *args: None)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for script in ("train.py", "train_pytorch.py"):
        (scripts / script).touch()
    manifest = tmp_path / "manifest.json"
    data = dict(action_schema="joint_abs", cameras=["ego"])
    cfg = dict(task="test", prompt="pick", policy=dict(name="pi05", init="scratch", engine="openpi_jax", horizon=50), data=data,
               train=dict(batch_size=2, global_batch_size=2, gradient_accumulation=1),
               upstream=dict(pi05=dict(manifest=str(manifest))))
    manifest.write_text(json.dumps(manifest_record(cfg, total_frames=1)))
    backend = dict(repo=str(tmp_path), python="python", pythonpath=[str(tmp_path / "overlay")],
                   env=dict(PYTHONPATH=str(tmp_path / "extra")))
    site = dict(backends=dict(pi05=backend), training=dict(nodes=1, gpus_per_node=1))
    jax_paths = jax.render(cfg, site, "train", tmp_path / "jax")["env"]["PYTHONPATH"].split(os.pathsep)
    cfg = dict(cfg, policy=dict(cfg["policy"], engine="openpi_pytorch"))
    torch_paths = pytorch.render(cfg, site, "train", tmp_path / "torch")["env"]["PYTHONPATH"].split(os.pathsep)
    assert jax_paths == torch_paths == [str(tmp_path / "overlay"), str(ROOT / "src"),
                                      str(tmp_path / "src"), str(tmp_path), str(tmp_path / "extra")]


def test_lerobot_prints_missing_pretrained_tensors(tmp_path, monkeypatch, capsys):
    import importlib

    import torch
    from safetensors.torch import save_file

    from robot_policy_suite.methods._lerobot_vla import model

    class Policy(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.model = torch.nn.Linear(1, 1)

    expected = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda name: SimpleNamespace(SmolVLAPolicy=Policy)
                        if name == model.POLICIES["smolvla"][0] else expected(name))
    monkeypatch.setattr(model, "policy_config", lambda cfg: None)
    checkpoint = tmp_path / "model.safetensors"
    save_file({"model.weight": torch.ones(1, 1)}, checkpoint)
    cfg = dict(policy=dict(name="smolvla", pretrained=str(tmp_path), execution_horizon=1), data=dict(cameras=[]))
    model.LerobotVLA(cfg)
    assert f"{checkpoint}: ['model.bias']" in capsys.readouterr().out


def test_xr1_snapshot_is_reused(tmp_path):
    from robot_policy_suite.methods.xr1.launch import snapshot

    repo, work = tmp_path / "repo", tmp_path / "snapshot"
    work.mkdir()
    (work / "train.py").write_text("existing source")
    snapshot(repo, work)
    assert (work / "train.py").read_text() == "existing source"


@pytest.mark.parametrize("engine, files", [
    ("openpi_jax", ("model.safetensors",)),
    ("openpi_jax", ("params/_METADATA", "model.safetensors")),
    ("openpi_pytorch", ("params/_METADATA",)),
])
def test_openpi_runtime_rejects_checkpoint_format_mismatch(tmp_path, engine, files):
    from robot_policy_suite.methods.pi.runtime import OpenPIRuntime

    for name in files:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    cfg = dict(policy=dict(name="pi05", engine=engine))
    with pytest.raises(ValueError, match="checkpoint format mismatch"):
        OpenPIRuntime(cfg, tmp_path, "cpu")


def test_equal_rank_allocations_weight_loss_by_the_same_denominator(monkeypatch):
    import torch

    from robot_policy_suite.training import loop
    from robot_policy_suite.training.batches import rank_batches

    # Each rank gets two samples, but only two chunks on rank zero and one on rank one are complete.
    monkeypatch.setattr(loop.dist, "all_reduce", lambda total: total.add_(1))
    model = SimpleNamespace(loss_denominator=lambda batch: batch["complete"].sum())
    train = dict(batch_size=2, gradient_accumulation=1, global_batch_size=4)
    allocations = [train, dict(train, rank_batch_sizes=[2, 2])]
    scales = []
    for allocation in allocations:
        batch = dict(complete=torch.ones(rank_batches(allocation, 2)[0], dtype=torch.bool))
        scales.append(loop.loss_scales(model, [batch], "cpu", 2))
    assert scales[0] == scales[1] == pytest.approx([4 / 3])


@pytest.mark.parametrize("engine", ["openpi_jax", "openpi_pytorch"])
@pytest.mark.parametrize("cameras", [
    ["ego", "wrist_left"],
    ["ego", "wrist_left", "other"],
    ["ego", "wrist_left", "wrist_right", "ego"],
])
def test_openpi_validation_rejects_missing_unknown_and_duplicate_cameras(tmp_path, engine, cameras, monkeypatch):
    monkeypatch.setenv("PI05_JAX_BASE", "/models/base")
    monkeypatch.setenv("PI05_PRETRAINED", "/models/base")
    task = yaml.safe_load((ROOT / "tests/fixtures/task.yaml").read_text())
    task["data"]["cameras"] = cameras
    path = tmp_path / "task.yaml"
    path.write_text(yaml.safe_dump(task))
    with pytest.raises(ValueError, match="data.cameras.*ego, wrist_left, wrist_right.*once each"):
        experiment(path, ROOT / f"configs/policies/pi05_{engine}.yaml")


@pytest.fixture
def wall_launch_inputs(tmp_path, monkeypatch):
    """Return a scratch WALL config, a one-GPU site and a minimal exported dataset ready to render."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from robot_policy_suite.data.export.wall_lingbot import MARKER

    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *args: None)
    monkeypatch.setenv("WALL_PRETRAINED", "/models/base")
    (tmp_path / "holdout.txt").touch()
    monkeypatch.setenv("RPS_TEST_DATA", str(tmp_path))
    cfg = experiment(ROOT / "tests/fixtures/space_task.yaml", ROOT / "configs/policies/wall.yaml")
    cfg["policy"]["init"] = "scratch"
    cfg["train"].update(batch_size=1, gradient_accumulation=1, global_batch_size=1)
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    data = cfg["data"]
    (dataset / "meta/info.json").write_text(json.dumps(dict(codebase_version="v2.1", fps=data.get("fps"))))
    contract = export_contract(cfg)
    (dataset / MARKER).write_text(json.dumps(dict(backend="wall", action_schema="ee_rel", source_cache_key="test",
        contract=contract,
        layout=dict(dof_config=dict(position_relative=1), agent_pos_config=dict(position=1)))))
    (dataset / "data").mkdir()
    pq.write_table(pa.table({"observation.state": [[0.], [0.]], "action": [[1.], [3.]], "episode_index": [0, 0]}),
                   dataset / "data/episode.parquet")
    cfg["upstream"]["wall"].update(dataset=str(dataset), config=str(ROOT / "configs/upstream/wall.yaml"))
    site = dict(backends=dict(wall=dict(repo=str(tmp_path), python="python")), training=dict(nodes=1, gpus_per_node=1))
    return cfg, site, dataset


def test_wall_runs_keep_horizon_statistics_separate(tmp_path, wall_launch_inputs):
    from robot_policy_suite.methods._wall_lingbot.launch import render
    from robot_policy_suite.methods._wall_lingbot.stats import compute

    cfg, site, dataset = wall_launch_inputs
    for horizon, expected_mean in ((1, 2.), (2, 2.5)):
        output = tmp_path / f"run-{horizon}"
        cfg["policy"].update(horizon=horizon, execution_horizon=1)
        render(cfg, site, "train", output)["prepare"]()
        recipe = yaml.safe_load((output / "recipe-node0.yaml").read_text())
        assert compute(recipe) == output / "normalize.json"
        assert json.loads((output / "normalize.json").read_text())["norm_stats"]["action"]["mean"] == [expected_mean]
    assert not (dataset / "normalize.json").exists()
    assert json.loads((tmp_path / "run-1/normalize.json").read_text())["norm_stats"]["action"]["mean"] == [2.]


def test_wall_progress_starts_at_the_restored_completed_updates(tmp_path, monkeypatch):
    import sys
    from unittest.mock import Mock

    from robot_policy_suite.methods._wall_lingbot import upstream_entry

    class Trainer:
        def _resume_from_training_checkpoint(self):
            return True

        def load_dataset(self):
            self.global_step = 10  # WALL resumes after checkpoint label 9.

        training_log = save_checkpoint = _wrap_model = Mock()

    monkeypatch.setattr(upstream_entry, "limit_video_decoder_threads", lambda threads: None)
    monkeypatch.setitem(sys.modules, "wall_x.trainer.fsdp_trainer.fsdp_trainer", SimpleNamespace(FSDPTrainer=Trainer))
    writer = ProgressWriter(tmp_path, 32)
    for step in (10, 12):
        writer.log(step, {"loss": step})
    writer = ProgressWriter(tmp_path, 32)
    upstream_entry.patch_wall(SimpleNamespace(video_decode_threads=1), writer, rank=0)
    Trainer().load_dataset()
    assert writer.step == 10


@pytest.mark.parametrize("explicit_start", [True, False])
def test_progress_retry_without_checkpoint_resets_metrics(tmp_path, explicit_start):
    writer = ProgressWriter(tmp_path, 32)
    writer.log(1, {"loss": 5})
    writer.log(2, {"loss": 3})

    retry = ProgressWriter(tmp_path, 32)
    if explicit_start:
        retry.begin(0)
        assert not (tmp_path / "progress.json").exists()
    row = retry.log(1, {"loss": 4})
    assert [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()] == [row]
    assert json.loads((tmp_path / "progress.json").read_text()) == {"step": 1}


@pytest.mark.parametrize("name", ["pi0", "pi05", "smolvla"])
def test_complete_chunk_training_requires_at_least_one_long_enough_episode(name):
    from robot_policy_suite.training.loop import check_complete_chunks

    policy = dict(name=name, horizon=4)
    with pytest.raises(ValueError, match="episode of 4 frames"):
        check_complete_chunks(policy, [dict(num_frames=3), dict(num_frames=3)])
    check_complete_chunks(policy, [dict(num_frames=3), dict(num_frames=4)])
    check_complete_chunks(dict(policy, name="act"), [dict(num_frames=3)])


def test_rps_training_skips_batches_without_supervision(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import torch

    from robot_policy_suite import backends
    from robot_policy_suite.training import loop

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))
            self.forwards = 0

        def forward(self, batch):
            self.forwards += 1
            return self.weight.square()

    model = Model()
    torch_api = Mock(wraps=torch)
    torch_api.float64 = torch.float64
    torch_api.bfloat16 = torch.bfloat16
    torch_api.device.return_value = torch.device("cpu")
    torch_api.cuda.is_available.return_value = True
    torch_api.cuda.set_device.return_value = None
    monkeypatch.setattr(loop, "torch", torch_api)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(loop, "use_cache_env", lambda output: None)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(episodes=[dict(num_frames=4)])))
    monkeypatch.setattr(loop, "Normalizer", lambda path: None)
    monkeypatch.setattr(loop, "SCHEDULES", {"uniform": lambda *args, **kwargs: []})
    monkeypatch.setattr(loop, "RobotDataset", lambda *args: type(
        "Dataset", (list,), {"schema": "test", "cameras": ["ego"]})([None]))
    monkeypatch.setattr(loop, "DataLoader", lambda *args, **kwargs: [
        {"action_mask": torch.zeros(1)}, {"action_mask": torch.ones(1)},
    ])
    monkeypatch.setattr(backends, "get", lambda name: SimpleNamespace(
        build_training="builder", use_ema=False, autocast_bf16=False))
    monkeypatch.setattr(backends, "resolve", lambda name: lambda *args: (model, None))
    checkpoint = Mock()
    monkeypatch.setattr(loop, "checkpoint", checkpoint)
    factor = Mock(wraps=loop.learning_rate_factor)
    monkeypatch.setattr(loop, "learning_rate_factor", factor)
    cfg = dict(policy=dict(name="pi0", horizon=4, n_obs_steps=1),
               data=dict(action_schema="test", cameras=["ego"], image_size=[32, 32]),
               train=dict(seed=0, batch_size=1, gradient_accumulation=1, global_batch_size=1,
                          max_steps=2, workers=0, learning_rate=.01, weight_decay=.1,
                          warmup_steps=2, log_interval=1, save_interval=2))
    loop.train(cfg, manifest, tmp_path / "normalize.json", tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [row["loss"] for row in rows] == [None, 1.0]
    assert model.forwards == 1
    assert model.weight.item() == pytest.approx(.989)
    factor.assert_called_once_with(cfg["train"], 1)


def test_empty_local_batch_still_participates_when_another_rank_has_supervision(monkeypatch):
    import torch

    from robot_policy_suite.training import loop

    batch = dict(action_mask=torch.zeros(1))
    monkeypatch.setattr(loop.dist, "all_reduce", lambda total: None)
    assert loop.loss_scales(None, [batch], "cpu", 2) is None
    monkeypatch.setattr(loop.dist, "all_reduce", lambda total: total.add_(1))
    assert loop.loss_scales(None, [batch], "cpu", 2) == [0.0]


def test_xr1_serving_requires_completion_for_rps_runs(tmp_path, capsys):
    from robot_policy_suite.methods.xr1.runtime import checkpoint_weights

    run = tmp_path / "outputs/project_rps/run"
    checkpoint = run / "last.ckpt"
    weights = checkpoint / "checkpoint/mp_rank_00_model_states.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    (run / "config.py").touch()
    assert checkpoint_weights(checkpoint) == (run, weights)

    (tmp_path / "experiment.json").write_text("{}")
    with pytest.raises(ValueError, match="needs COMPLETED.json"):
        checkpoint_weights(checkpoint)
    (checkpoint / "COMPLETED.json").write_text('{"step": 10, "world_size": 2}')
    assert checkpoint_weights(checkpoint) == (run, weights)


def test_lingbot_training_and_serving_use_run_local_statistics(tmp_path, monkeypatch):
    from robot_policy_suite.data.export.wall_lingbot import MARKER
    from robot_policy_suite.methods._wall_lingbot import launch, stats
    from robot_policy_suite.methods.lingbot.runtime import assets

    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *args: None)
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    export = dataset / MARKER
    robot = dataset / "robot_configs/rps.yaml"
    robot.parent.mkdir()
    shared_stats = dataset / "normalize.json"
    shared_stats.write_text('{"old": true}')
    robot.write_text(yaml.safe_dump(dict(norm_stats=str(shared_stats))))
    monkeypatch.setenv("LINGBOT_PRETRAINED", "/models/base")
    (tmp_path / "holdout.txt").touch()
    monkeypatch.setenv("RPS_TEST_DATA", str(tmp_path))
    cfg = experiment(ROOT / "tests/fixtures/space_task.yaml", ROOT / "configs/policies/lingbot.yaml")
    (dataset / "meta/info.json").write_text(json.dumps(dict(codebase_version="v2.1", fps=cfg["data"]["fps"])))
    contract = export_contract(cfg)
    export.write_text(json.dumps(dict(backend="lingbot", action_schema="ee_rel", source_cache_key="test",
                                      contract=contract)))
    cfg["train"].update(batch_size=1, gradient_accumulation=1, global_batch_size=1)
    cfg["upstream"]["lingbot"].update(dataset=str(dataset), config=str(ROOT / "configs/upstream/lingbot.yaml"))
    site = dict(backends=dict(lingbot=dict(repo=str(tmp_path), python="python")),
                training=dict(nodes=1, gpus_per_node=1))
    calls = []

    def compute(command, *, env, check):
        assert env["WORLD_SIZE"] == "1" and check
        recipe = yaml.safe_load(Path(command[command.index("scripts/compute_norm_stats.py") + 1]).read_text())
        horizon = recipe["train"]["chunk_size"]
        pending = Path(command[command.index("--data.norm_path") + 1])
        assert pending.parent.name.startswith(".normalize-")
        pending.write_text(json.dumps(dict(norm_stats=dict(action=dict(mean=[horizon])))))
        calls.append(horizon)

    monkeypatch.setattr(stats.subprocess, "run", compute)
    for horizon in (1, 2):
        cfg["policy"]["horizon"] = horizon
        output = tmp_path / f"run-{horizon}"
        plan = launch.render(cfg, site, "train", output)
        assert plan["before_lock"] == str(output / ".stats.lock")
        command, = plan["before"]
        stats_recipe = command[command.index("--config") + 1]
        plan["prepare"]()
        recipe = yaml.safe_load(Path(plan["argv"][-1]).read_text())
        assert recipe["data"]["robot_config_root"] == str(output / "robot_configs")
        assert yaml.safe_load((output / "robot_configs/rps.yaml").read_text())["norm_stats"] == str(
            output / "normalize.json")
        result = stats.compute_lingbot(stats_recipe, "v2.1")
        assert json.loads(result.read_text())["norm_stats"]["action"]["mean"] == [horizon]
        assert stats.compute_lingbot(stats_recipe, "v2.1") == result
        saved = json.loads((output / "experiment.json").read_text())
        saved["upstream"]["lingbot"].update(train_config=plan["argv"][-1], base_model=str(tmp_path))
        assert assets(saved, output)["norm_stats"] == result

    assert calls == [1, 2]
    assert json.loads(shared_stats.read_text()) == {"old": True}
    saved["upstream"]["lingbot"].pop("norm_stats")
    assert assets(saved, output)["norm_stats"] == shared_stats


def test_lingbot_statistics_command_passes_the_version(monkeypatch, capsys):
    from robot_policy_suite.methods._wall_lingbot import stats

    calls = []
    monkeypatch.setattr(stats, "compute_lingbot", lambda *args: calls.append(args) or "normalize.json")
    # The arguments the LingBot launch plan puts in its `before` command.
    monkeypatch.setattr("sys.argv", ["stats", "--config", "stats.yaml", "--lingbot-version", "v2.1"])
    stats.main()
    assert calls == [("stats.yaml", "v2.1")]
    assert capsys.readouterr().out.strip() == "normalize.json"


def test_fresh_run_refuses_an_output_with_a_completed_checkpoint(tmp_path):
    from robot_policy_suite.training.checkpoints import mark_completed
    from robot_policy_suite.training.loop import train

    (tmp_path / "step_000010").mkdir()
    mark_completed(tmp_path / "step_000010", 10)
    with pytest.raises(FileExistsError, match="--resume-latest"):
        train({}, "manifest.json", "normalize.json", tmp_path)
