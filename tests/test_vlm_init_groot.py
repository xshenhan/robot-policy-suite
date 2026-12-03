"""`policy.init: vlm` for GR00T: strict loading of the original VLM into the backbone (needs torch and safetensors)."""
import json
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file  # noqa: E402

from robot_policy_suite.methods.groot.upstream_entry import load_vlm, load_weights, parse, safetensors_files  # noqa: E402


class TinyQwen3VL(torch.nn.Module):
    """A miniature of Qwen3VLForConditionalGeneration: model.visual, model.language_model, and lm_head tied to
    embed_tokens."""

    def __init__(self, layers=4):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.visual = torch.nn.Module()
        self.model.visual.patch_embed = torch.nn.Linear(3, 4)
        self.model.visual.merger = torch.nn.Linear(4, 6)
        self.model.language_model = torch.nn.Module()
        self.model.language_model.embed_tokens = torch.nn.Embedding(10, 6)
        self.model.language_model.layers = torch.nn.ModuleList(torch.nn.Linear(6, 6) for _ in range(layers))
        self.model.language_model.norm = torch.nn.LayerNorm(6)
        self.model.language_model.register_buffer("inv_freq", torch.ones(3), persistent=False)
        self.lm_head = torch.nn.Linear(6, 10, bias=False)
        self.lm_head.weight = self.model.language_model.embed_tokens.weight


class TinyGr00t(torch.nn.Module):
    """A miniature of GR00T: a Qwen3-VL backbone truncated after `select_layer` layers plus an action head."""

    def __init__(self, select_layer=2):
        super().__init__()
        self.config = types.SimpleNamespace(select_layer=select_layer)
        self.backbone = torch.nn.Module()
        self.backbone.model = TinyQwen3VL()
        layers = self.backbone.model.model.language_model.layers
        while len(layers) > select_layer:
            layers.pop(-1)
        self.action_head = torch.nn.Linear(6, 2)


def vlm_checkpoint(directory, sharded=False, edit=None):
    """Write a 4-layer VLM checkpoint whose lm_head differs from its embedding, as Cosmos-Reason2-2B ships.

    Args:
        directory: Output folder.
        sharded: Split the tensors over two files with an index, as large checkpoints do.
        edit: Optional function that changes the state dict before it is saved.

    Returns:
        The saved state dict.
    """
    torch.manual_seed(7)
    state = {name: torch.randn_like(value).to(torch.bfloat16) for name, value in TinyQwen3VL().state_dict().items()}
    state["lm_head.weight"] = torch.randn(10, 6).to(torch.bfloat16)
    if edit:
        edit(state)
    directory.mkdir(parents=True, exist_ok=True)
    if not sharded:
        save_file(state, str(directory / "model.safetensors"))
        return state
    names = sorted(state)
    shards = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    for file, keys in shards.items():
        save_file({key: state[key] for key in keys}, str(directory / file))
    weight_map = {key: file for file, keys in shards.items() for key in keys}
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return state


@pytest.mark.parametrize("sharded", [False, True])
def test_vlm_loads_every_backbone_tensor_and_keeps_action_modules(tmp_path, sharded):
    """All kept backbone tensors are loaded in float32, layers past `select_layer` are dropped, the head stays
    tied, frozen parameters stay frozen and the action head is untouched."""
    state = vlm_checkpoint(tmp_path / "vlm", sharded)
    torch.manual_seed(0)
    model = TinyGr00t()
    model.backbone.model.model.visual.requires_grad_(False)
    action = {name: value.clone() for name, value in model.action_head.state_dict().items()}
    loaded, tied, dropped = load_vlm(model, tmp_path / "vlm")
    # Visual (4), embedding (1), the two kept layers (4) and the norm (2) make 11 tensors.
    assert len(loaded) == 11 and tied == ["lm_head.weight"]
    assert dropped == [f"model.language_model.layers.{i}.{p}" for i in (2, 3) for p in ("bias", "weight")]
    for name, value in model.backbone.model.state_dict().items():
        assert value.dtype == torch.float32
        # transformers ties lm_head to the input embedding, so the checkpoint's own lm_head is not used.
        source = "model.language_model.embed_tokens.weight" if name == "lm_head.weight" else name
        assert torch.equal(value, state[source].float()), name
    vlm = model.backbone.model
    assert vlm.lm_head.weight is vlm.model.language_model.embed_tokens.weight
    assert not any(p.requires_grad for p in vlm.model.visual.parameters())
    for name, value in model.action_head.state_dict().items():
        assert torch.equal(value, action[name]), name


@pytest.mark.parametrize("edit, message", [
    (lambda s: s.pop("model.visual.merger.bias"), "not in the VLM checkpoint"),
    (lambda s: s.update({"model.visual.projector.weight": torch.zeros(2)}), "no place in the backbone"),
    (lambda s: s.update({"model.visual.merger.weight": torch.zeros(6, 5)}), "shape"),
    (lambda s: s.update({"model.language_model.layers.1.extra": torch.zeros(2)}), "no place in the backbone"),
])
def test_vlm_loading_fails_loudly(tmp_path, edit, message):
    vlm_checkpoint(tmp_path / "vlm", edit=edit)
    with pytest.raises(RuntimeError, match=message):
        load_vlm(TinyGr00t(), tmp_path / "vlm")


def test_vlm_truncation_must_match_select_layer(tmp_path):
    vlm_checkpoint(tmp_path / "vlm")
    model = TinyGr00t()
    model.config.select_layer = 3
    with pytest.raises(RuntimeError, match="select_layer"):
        load_vlm(model, tmp_path / "vlm")


def test_tied_tensor_loads_from_any_present_name(tmp_path):
    """A tied pair is filled from whichever of its names the checkpoint holds."""
    state = vlm_checkpoint(tmp_path / "vlm", edit=lambda s: s.pop("model.language_model.embed_tokens.weight"))
    vlm = TinyQwen3VL(layers=4)
    loaded, tied, dropped = load_weights(vlm, safetensors_files(tmp_path / "vlm"))
    assert "lm_head.weight" in loaded and not tied and not dropped
    assert torch.equal(vlm.model.language_model.embed_tokens.weight, state["lm_head.weight"].float())


def test_vlm_directory_needs_safetensors(tmp_path):
    with pytest.raises(FileNotFoundError, match="safetensors"):
        safetensors_files(tmp_path)


def test_parse_initialization_flags():
    """`--scratch` and `--vlm-init PATH` precede the launcher, whose own arguments pass through unchanged."""
    a = parse(["--scratch", "launch.py", "--x"])
    assert (a.vlm_init, a.scratch, a.launcher, a.arguments) == (None, True, "launch.py", ["--x"])
    b = parse(["--vlm-init", "/vlm", "launch.py", "--x"])
    assert (b.vlm_init, b.scratch, b.launcher, b.arguments) == ("/vlm", False, "launch.py", ["--x"])
    c = parse(["launch.py", "--x"])
    assert (c.vlm_init, c.scratch, c.launcher, c.arguments) == (None, False, "launch.py", ["--x"])
    with pytest.raises(SystemExit):
        parse(["--vlm-init"])


def test_render_vlm_passes_the_vlm_and_tunes_the_whole_model(tmp_path, monkeypatch):
    """VLM init passes the absolute VLM path before the launcher and tunes the whole model; a missing or
    unset `policy.vlm` fails."""
    from robot_policy_suite.config import write_json
    from robot_policy_suite.methods.groot.launch import render
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *a, **kw: None)
    dataset = tmp_path / "dataset"
    write_json(dataset / "RPS_EXPORT.json", dict(contract=dict(horizon=40, action_schema="joint_delta", task="t", prompt="p",
               cameras=["ego"], image_size=[16, 16], prompt_source="task", space_export=1), cache_key="k", files={}))
    (tmp_path / "cosmos").mkdir()
    cfg = dict(task="t", prompt="p", data=dict(action_schema="joint_delta", cameras=["ego"], image_size=[16, 16]),
               policy=dict(name="groot", horizon=40, pretrained="base", init="vlm", vlm=str(tmp_path / "cosmos")),
               train=dict(batch_size=4, gradient_accumulation=8, global_batch_size=64, max_steps=10000,
                          save_interval=2000, workers=0, learning_rate=1e-4, weight_decay=1e-5, warmup_steps=500),
               upstream=dict(groot=dict(dataset=str(dataset))))
    site = dict(backends=dict(groot=dict(repo=str(tmp_path), python="python")), training=dict(nodes=1, gpus_per_node=2))
    plan = render(cfg, site, "train", tmp_path / "run")
    plan["prepare"]()
    argv = plan["argv"]
    start = argv.index("robot_policy_suite.methods.groot.upstream_entry") + 1
    root = tmp_path.resolve()
    assert argv[start:start + 3] == ["--vlm-init", str(root / "cosmos"), str(root / "gr00t/experiment/launch_finetune.py")]
    assert argv[argv.index("--base-model-path") + 1] == "base"
    assert argv[-2:] == ["--tune-llm", "--tune-visual"] and "--scratch" not in argv
    assert json.loads((tmp_path / "run/experiment.json").read_text())["policy"]["init"] == "vlm"
    cfg["policy"]["vlm"] = str(tmp_path / "missing")
    with pytest.raises(ValueError, match="not a directory"):
        render(cfg, site, "train", tmp_path / "missing_run")
    del cfg["policy"]["vlm"]
    with pytest.raises(ValueError, match="policy.vlm"):
        render(cfg, site, "train", tmp_path / "no_vlm_run")
