"""CPU round trips of small DCP checkpoints through the standalone LingBot exporter, and LingBot launch helpers."""
import json

import pytest

from robot_policy_suite.methods.lingbot import export as lingbot_export

torch = pytest.importorskip("torch")
dcp = pytest.importorskip("torch.distributed.checkpoint")
safetensors = pytest.importorskip("safetensors.torch")


def run_checkpoint(run, step=10):
    """Return the checkpoint folder a LingBot run writes at `step`."""
    return run / "checkpoints" / f"global_step_{step}"


@pytest.fixture
def checkpoint(tmp_path):
    """A DCP checkpoint with mixed dtypes, a tied weight and an empty tensor, plus model assets:
    (root, assets, weights)."""
    weights = {
        "encoder.weight": torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).t(),
        "bias": torch.tensor([0.25, -0.5], dtype=torch.float16),
        "counter": torch.tensor(7, dtype=torch.int64),
        "empty": torch.empty(0),
    }
    weights["tied.weight"] = weights["encoder.weight"]
    root = run_checkpoint(tmp_path)
    assert not torch.distributed.is_initialized()
    dcp.save({"state": {"model": weights}}, checkpoint_id=root / "model")
    assets = tmp_path / "model_assets"
    assets.mkdir()
    (assets / "config.json").write_text('{"model_type": "lingbot"}')
    (assets / "tokenizer.model").write_bytes(b"tokenizer asset")
    (assets / "processor").mkdir()
    (assets / "processor" / "config.json").write_text('{"size": 224}')
    # Stale weight files and a stale marker among the assets must not reach the export.
    for name in ("model.safetensors", "model.safetensors.index.json",
                 "model-00001-of-00002.safetensors", "pytorch_model.bin",
                 "pytorch_model.bin.index.json", "EXPORT_COMPLETE.json"):
        (assets / name).write_text("stale")
    return root, assets, weights


@pytest.mark.parametrize("sharded", [False, True])
def test_real_dcp_fp32_round_trip(checkpoint, tmp_path, monkeypatch, sharded):
    """Every tensor is exported as float32 on CPU, in one file or in shards, with the assets copied and
    a completion marker written."""
    root, assets, weights = checkpoint
    output = tmp_path / "export"
    if sharded:
        monkeypatch.setattr(lingbot_export, "SHARD_SIZE", 24)  # 24-byte shards force several files.
    # Cover both supported inputs: the checkpoint root and the model DCP directory itself.
    lingbot_export.export(root if sharded else root / "model", assets, output)
    assert not torch.distributed.is_initialized()
    if sharded:
        index = json.loads((output / "model.safetensors.index.json").read_text())
        assert index["metadata"]["total_size"] == sum(t.numel() * 4 for t in weights.values())
        assert set(index["weight_map"]) == set(weights)
        assert len(set(index["weight_map"].values())) > 1
        for name, filename in index["weight_map"].items():
            assert name in safetensors.load_file(output / filename)
    else:
        assert (output / "model.safetensors").is_file()
        assert not (output / "model.safetensors.index.json").exists()
    restored = {}
    for path in output.glob("*.safetensors"):
        restored.update(safetensors.load_file(path))
    assert set(restored) == set(weights)
    for name, tensor in weights.items():
        assert restored[name].dtype == torch.float32
        assert restored[name].device.type == "cpu"
        torch.testing.assert_close(restored[name], tensor.float())
    for relative in ("config.json", "tokenizer.model", "processor/config.json"):
        assert (output / relative).read_bytes() == (assets / relative).read_bytes()
    assert not (output / "pytorch_model.bin").exists()
    assert not (output / "pytorch_model.bin.index.json").exists()
    assert not list(tmp_path.glob(".export.tmp.*"))
    assert (output / "EXPORT_COMPLETE.json").is_file()
    # A completed export is reusable.
    lingbot_export.export(root, assets, output)


def test_failed_save_does_not_publish_and_can_retry(checkpoint, tmp_path, monkeypatch):
    root, assets, _ = checkpoint
    output = tmp_path / "export"
    monkeypatch.setattr(lingbot_export, "SHARD_SIZE", 24)
    save_file = safetensors.save_file
    calls = 0

    # Writing the second shard fails as if the disk were full.
    def fail_second_shard(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("disk full")
        return save_file(*args, **kwargs)

    monkeypatch.setattr(safetensors, "save_file", fail_second_shard)
    with pytest.raises(OSError, match="disk full"):
        lingbot_export.export(root, assets, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".export.tmp.*"))
    monkeypatch.setattr(safetensors, "save_file", save_file)
    lingbot_export.export(root, assets, output)
    assert (output / "EXPORT_COMPLETE.json").is_file()


@pytest.mark.parametrize("value", [
    "non-tensor", torch.ones(2, dtype=torch.complex64),
    torch.eye(2).to_sparse(), torch.quantize_per_tensor(torch.ones(2), 0.1, 0, torch.qint8),
])
def test_unsupported_entries_fail_without_complete_marker(tmp_path, monkeypatch, value):
    """Non-tensor, complex, sparse and quantized entries fail with the entry's name and publish nothing."""
    from torch.distributed.checkpoint import state_dict_loader

    def load(state, **kwargs):
        state.update({"state": {"model": {"bad.weight": value}}})

    monkeypatch.setattr(state_dict_loader, "_load_state_dict", load)
    assets = tmp_path / "assets"
    assets.mkdir()
    output = tmp_path / "export"
    with pytest.raises(TypeError, match="bad.weight"):
        lingbot_export.export(run_checkpoint(tmp_path), assets, output)
    assert not output.exists()


def test_private_workdir_links_the_checkout_and_keeps_tmp_private(tmp_path):
    """Each run's working directory exposes the checkout's files but has its own empty tmp/."""
    from robot_policy_suite.methods._wall_lingbot.launch import private_workdir
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "scripts" / "compute_norm_stats.py").write_text("print('stats')\n")
    (repo / "tmp").mkdir()
    (repo / "tmp" / "tmp_rps_rank0.txt").write_text("shared\n")
    first, second = private_workdir(repo, tmp_path / "run1"), private_workdir(repo, tmp_path / "run2")
    assert (first / "scripts" / "compute_norm_stats.py").read_text() == "print('stats')\n"
    assert not (first / "tmp").is_symlink() and not any((first / "tmp").iterdir())
    (first / "tmp" / "tmp_rps_rank0.txt").write_text("run1\n")
    assert not (second / "tmp" / "tmp_rps_rank0.txt").exists()
    assert private_workdir(repo, tmp_path / "run1") == first  # A retry reuses the same directory.


def test_lingbot_scratch_recipe_leaves_model_path_unset():
    import yaml

    from robot_policy_suite.methods._wall_lingbot.launch import lingbot_model
    base = {"model_path": "/models/lingbot", "config_path": "/models/lingbot", "tokenizer_path": "/models/qwen3-vl"}
    scratch = lingbot_model(base, True, "/models/lingbot")
    # A YAML null would reach LingBot as the string "null" and be loaded as a weights path.
    assert "model_path" not in scratch and "null" not in yaml.safe_dump(scratch)
    assert scratch["config_path"] == "/models/lingbot" and base["model_path"] == "/models/lingbot"
    assert lingbot_model(base, False, "/models/ft")["model_path"] == "/models/ft"


def test_lingbot_scratch_loader_builds_vla_policies_from_config():
    """Without weights, the patched loader builds the policy from its config with tied embeddings; with
    weights, loading still goes through upstream."""
    torch = pytest.importorskip("torch")
    import types

    from robot_policy_suite.methods._wall_lingbot.upstream_entry import lingbot_scratch_loader

    class Policy(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.embed, self.head = torch.nn.Embedding(4, 3), torch.nn.Linear(3, 4, bias=False)

        def get_input_embeddings(self):
            return self.embed

        def get_output_embeddings(self):
            return self.head
    Policy.__module__ = "lingbotvla.models.vla.lingbot_vla.modeling"

    # Upstream's loader, which rejects these models.
    class Loader:
        def __init__(self, model_cls):
            self.model_cls = model_cls

        def load_model(self, init_kwargs, **kwargs):
            raise ValueError("does not support Flash Attention 2.0 yet")

    module = types.SimpleNamespace(CustomizedModelingLoader=Loader)
    lingbot_scratch_loader(module)
    config = types.SimpleNamespace(tie_word_embeddings=True)
    model = Loader(Policy).load_model(dict(config=config, torch_dtype=torch.float32), weights_path=None, init_device="cpu")
    assert isinstance(model, Policy) and model.head.weight is model.embed.weight
    with pytest.raises(ValueError, match="Flash Attention"):  # Loading weights still goes through upstream.
        Loader(Policy).load_model(dict(config=config, torch_dtype=torch.float32), weights_path="/ckpt", init_device="cpu")


def test_lingbot_norm_type_follows_the_task_normalization():
    from robot_policy_suite.methods._wall_lingbot.launch import lingbot_norm_type
    recipe = [{"arm.position": "meanstd"}, {"end.position": "bounds_99"}, {"effector.position": "meanstd"}]
    assert lingbot_norm_type(recipe, "q01_q99") == [{"arm.position": "bounds_99"}, {"end.position": "bounds_99"},
                                                    {"effector.position": "bounds_99"}]
    assert lingbot_norm_type(recipe, "mean_std") == [{"arm.position": "meanstd"}, {"end.position": "meanstd"},
                                                     {"effector.position": "meanstd"}]
    with pytest.raises(ValueError, match="data.normalization"):
        lingbot_norm_type(recipe, "unknown")
