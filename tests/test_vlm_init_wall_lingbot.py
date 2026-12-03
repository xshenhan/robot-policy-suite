"""`policy.init: vlm` for WALL and LingBot: launch recipes, strict base-VLM loading and real-checkpoint checks.

The real checks build the policy on CPU from a vlm-mode recipe rendered by `rps train` and load the base
VLM through the RPS hooks. Under pytest they run when RPS_TEST_{WALL,LINGBOT}_RECIPE and
RPS_TEST_{WALL,LINGBOT}_VLM are set and the backend is importable. The backend environments have no pytest:

    PYTHONPATH=src:$REPO:$REPO/src python tests/test_vlm_init_wall_lingbot.py {wall,lingbot} RECIPE VLM

This module imports without pytest so that this runner works; pytest is imported inside the tests.
"""
import json
import os
import sys
import types
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- Launch recipes

def load(path):
    """Load a YAML or JSON config with RPS's loader."""
    from robot_policy_suite.config import load
    return load(path)


def render_plan(tmp_path, monkeypatch, family, init, **policy):
    """Render a WALL or LingBot training plan with `policy.init` set to `init`."""
    from robot_policy_suite.data.actions import SCHEMA
    from robot_policy_suite.methods._wall_lingbot.launch import render
    monkeypatch.setattr("robot_policy_suite.upstream.provenance.verify_checkout", lambda *args: None)
    dataset = tmp_path / "export"
    (dataset / "meta").mkdir(parents=True, exist_ok=True)
    (dataset / "RPS_NATIVE_EXPORT.json").write_text(json.dumps(dict(backend=family, source_cache_key="key")))
    (dataset / "meta/info.json").write_text(json.dumps(dict(codebase_version="v2.1")))
    (dataset / "normalize.json").write_text("{}")
    if family == "lingbot":
        (dataset / "robot_configs").mkdir(exist_ok=True)
        (dataset / "robot_configs/rps.yaml").write_text("norm_stats: placeholder\n")
    cfg = yaml.safe_load((ROOT / f"configs/policies/{family}.yaml").read_text())
    pretrained = f"/models/{family}-policy.safetensors" if family == "wall" else f"/models/{family}-policy"
    cfg["policy"].update(pretrained=pretrained, init=init, **policy)
    cfg["train"]["global_batch_size"] = 8 * cfg["train"]["batch_size"] * cfg["train"]["gradient_accumulation"]
    cfg["upstream"][family] = dict(config=str(ROOT / f"configs/upstream/{family}.yaml"), dataset=str(dataset))
    cfg.update(task="test", prompt="Pick up the object.", data=dict(action_schema=SCHEMA))
    site = dict(backends={family: dict(repo=str(tmp_path / "repo"), python="python")},
                training=dict(nodes=1, gpus_per_node=8))
    (tmp_path / "repo").mkdir(exist_ok=True)
    output = tmp_path / f"run-{init}"
    plan = render(cfg, site, "train", output)
    plan["prepare"]()
    recipe = yaml.safe_load((output / "recipe-node0.yaml").read_text().replace(str(output), "OUTPUT"))
    return plan, recipe, output


def test_wall_vlm_recipe_starts_from_the_base_vlm_only(tmp_path, monkeypatch):
    import pytest
    pretrained, pretrained_recipe, _ = render_plan(tmp_path, monkeypatch, "wall", "pretrained")
    scratch, scratch_recipe, _ = render_plan(tmp_path, monkeypatch, "wall", "scratch")
    vlm, vlm_recipe, output = render_plan(tmp_path, monkeypatch, "wall", "vlm", vlm="/models/qwen2.5-vl")
    example = load(ROOT / "configs/upstream/wall.yaml")
    assert pretrained_recipe["checkpoint"]["resume_from"] == "/models/wall-policy.safetensors"
    assert pretrained_recipe["model"] == example["model"]
    assert scratch_recipe["checkpoint"]["resume_from"] is None and scratch_recipe["model"]["pretrained_path"] is None
    for plan in (pretrained, scratch):
        assert "--vlm-init" not in plan["argv"]
    assert vlm_recipe["model"] == dict(example["model"], pretrained_path="/models/qwen2.5-vl")
    assert vlm_recipe["checkpoint"]["resume_from"] is None
    assert vlm_recipe == dict(scratch_recipe, model=vlm_recipe["model"])
    assert vlm["argv"][vlm["argv"].index("--vlm-init") + 1] == "/models/qwen2.5-vl"
    assert json.loads((output / "experiment.json").read_text())["policy"]["init"] == "vlm"
    checkpoint = output / "0_1000"
    checkpoint.mkdir()
    for name in ("model.safetensors", "optimizer.pt", "scheduler.pt", "global_step.pth"):
        (checkpoint / name).write_text("")
    (checkpoint / "COMPLETED.json").write_text(json.dumps(dict(step=1000)))
    _, resumed, _ = render_plan(tmp_path, monkeypatch, "wall", "vlm", vlm="/models/qwen2.5-vl")
    assert resumed["checkpoint"]["resume_from"] == "OUTPUT/0_1000"
    with pytest.raises(ValueError, match="policy.vlm"):
        render_plan(tmp_path, monkeypatch, "wall", "vlm")


def test_lingbot_vlm_recipe_builds_like_scratch_and_names_the_vlm(tmp_path, monkeypatch):
    pretrained, pretrained_recipe, _ = render_plan(tmp_path, monkeypatch, "lingbot", "pretrained")
    scratch, scratch_recipe, _ = render_plan(tmp_path, monkeypatch, "lingbot", "scratch")
    vlm, vlm_recipe, output = render_plan(tmp_path, monkeypatch, "lingbot", "vlm", vlm="/models/qwen3-vl")
    example = load(ROOT / "configs/upstream/lingbot.yaml")
    assert pretrained_recipe["model"] == dict(example["model"], model_path="/models/lingbot-policy")
    assert "model_path" not in scratch_recipe["model"]
    assert scratch_recipe["model"]["config_path"] == "/models/lingbot-policy"
    assert "--scratch" in scratch["argv"] and "--vlm-init" not in scratch["argv"]
    assert "--scratch" not in pretrained["argv"] and "--vlm-init" not in pretrained["argv"]
    assert vlm_recipe == dict(scratch_recipe, model=dict(scratch_recipe["model"], config_path="/models/qwen3-vl"))
    assert "model_path" not in vlm_recipe["model"] and "null" not in yaml.safe_dump(vlm_recipe["model"])
    assert vlm["argv"][vlm["argv"].index("--vlm-init") + 1] == "/models/qwen3-vl" and "--scratch" not in vlm["argv"]


# ---------------------------------------------------------------- Strict loading with tiny modules

def tied_policy(torch):
    """Return a tiny policy whose VLM head is tied to its embedding, plus one action module."""
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vlm = torch.nn.ModuleDict(dict(embed=torch.nn.Embedding(6, 4), layer=torch.nn.Linear(4, 4),
                                                head=torch.nn.Linear(4, 6, bias=False)))
            self.vlm.head.weight = self.vlm.embed.weight
            self.action = torch.nn.Linear(3, 4)
    return Policy()


def test_report_counts_tied_weights_once_and_rejects_partial_loads(capsys):
    import pytest
    torch = pytest.importorskip("torch")
    from robot_policy_suite.methods._wall_lingbot.upstream_entry import report_vlm_init
    tensors = tied_policy(torch).state_dict(keep_vars=True)
    is_action = lambda name: name.startswith("action.")  # noqa: E731
    vlm = {"vlm.embed.weight", "vlm.layer.weight", "vlm.layer.bias"}
    assert report_vlm_init(tensors, vlm, is_action, "/vlm") == (3, 2)  # vlm.head.weight comes with the embedding.
    assert "3 tensors (0.0M values) loaded from the VLM, 2 action tensors" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match=r"1 VLM tensors are not in the checkpoint: \['vlm.layer.bias'\]"):
        report_vlm_init(tensors, vlm - {"vlm.layer.bias"}, is_action, "/vlm")
    with pytest.raises(RuntimeError, match="land in action modules"):
        report_vlm_init(tensors, vlm | {"action.weight"}, is_action, "/vlm")
    with pytest.raises(RuntimeError, match="match no policy tensor"):
        report_vlm_init(tensors, vlm, is_action, "/vlm", unexpected=["vlm.extra.weight"])
    with pytest.raises(RuntimeError, match="another shape"):
        report_vlm_init(tensors, vlm, is_action, "/vlm", misshaped=["vlm.layer.weight (2, 4) != (4, 4)"])


class LingBotWeightLoader:
    """The methods of lingbotvla.models.loader.LingBotVLAWeightLoader that RPS relies on."""

    def get_vlm_submodule(self, model):
        return model.model.qwenvl_with_expert.qwenvl

    def get_submodule_prefix(self, model, submodule):
        return next(name for name, module in model.named_modules() if module is submodule)

    def map_ckpt_key(self, key, load_vlm_only, post_training):
        if key.startswith("expert_visual.") and not post_training:
            return "model.qwenvl_with_expert." + key
        return "model.qwenvl_with_expert.qwenvl." + key if load_vlm_only else key


def lingbot_classes(torch):
    """Return a tiny LingBot policy class and a stand-in for its loader module."""
    nn = torch.nn

    class Policy(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            vlm = nn.Module()
            vlm.model = nn.Module()
            vlm.model.visual = nn.Linear(3, 4)
            vlm.model.language_model = nn.Embedding(5, 4)
            expert = nn.Module()
            expert.qwenvl, expert.qwen_expert = vlm, nn.Linear(4, 2)
            self.model = nn.Module()
            self.model.qwenvl_with_expert, self.model.state_proj = expert, nn.Linear(2, 2)

        @classmethod
        def get_weight_loader(cls):
            return LingBotWeightLoader()
    Policy.__module__ = "lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2"

    class Loader:
        def __init__(self, model_cls):
            self.model_cls = model_cls

        def load_model(self, init_kwargs, **kwargs):
            raise AssertionError("upstream load path")
    return Policy, types.SimpleNamespace(CustomizedModelingLoader=Loader)


def write_vlm(directory, weights, shards=2):
    """Write `weights` as a sharded safetensors checkpoint with an index; return `directory`."""
    from safetensors.torch import save_file
    directory.mkdir(parents=True, exist_ok=True)
    names, weight_map = sorted(weights), {}
    for index in range(shards):
        file = f"model-{index + 1:05d}-of-{shards:05d}.safetensors"
        part = {name: weights[name].contiguous() for name in names[index::shards]}
        save_file(part, str(directory / file))
        weight_map.update(dict.fromkeys(part, file))
    (directory / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=weight_map)))
    return directory


def test_lingbot_vlm_loader_fills_only_the_vlm(tmp_path, capsys):
    import pytest
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from robot_policy_suite.methods._wall_lingbot.upstream_entry import lingbot_scratch_loader
    Policy, module = lingbot_classes(torch)
    weights = {"model.visual.weight": torch.randn(4, 3, dtype=torch.bfloat16), "model.visual.bias": torch.randn(4),
               "model.language_model.weight": torch.randn(5, 4)}
    vlm = write_vlm(tmp_path / "vlm", weights)
    lingbot_scratch_loader(module, str(vlm))
    config = types.SimpleNamespace(tie_word_embeddings=False)
    torch.manual_seed(0)
    model = module.CustomizedModelingLoader(Policy).load_model(
        dict(config=config, torch_dtype=torch.float32), weights_path=None, init_device="cpu")
    torch.manual_seed(0)
    fresh = Policy(config).state_dict()
    state = model.state_dict()
    for key, tensor in weights.items():
        name = "model.qwenvl_with_expert.qwenvl." + key
        assert state[name].dtype == torch.float32 and torch.equal(state[name], tensor.float())
    for name in ("model.qwenvl_with_expert.qwen_expert.weight", "model.state_proj.bias"):
        assert torch.equal(state[name], fresh[name])  # Action modules keep the scratch initialization.
    assert "3 tensors (0.0M values) loaded from the VLM, 4 action tensors" in capsys.readouterr().out

    def build(directory):
        lingbot_scratch_loader(module, str(directory))
        return module.CustomizedModelingLoader(Policy).load_model(
            dict(config=config, torch_dtype=torch.float32), weights_path=None, init_device="cpu")
    with pytest.raises(RuntimeError, match="VLM tensors are not in the checkpoint"):
        build(write_vlm(tmp_path / "partial", {k: v for k, v in weights.items() if "bias" not in k}, shards=1))
    with pytest.raises(RuntimeError, match="match no policy tensor"):
        build(write_vlm(tmp_path / "extra", dict(weights, **{"lm_head.weight": torch.randn(5, 4)})))
    with pytest.raises(RuntimeError, match="another shape"):
        build(write_vlm(tmp_path / "shape", dict(weights, **{"model.visual.weight": torch.randn(4, 4)})))
    with pytest.raises(FileNotFoundError):
        build(tmp_path / "missing")
    with pytest.raises(ValueError, match="init_device"):
        lingbot_scratch_loader(module, str(vlm))
        module.CustomizedModelingLoader(Policy).load_model(
            dict(config=config, torch_dtype=torch.float32), weights_path=None, init_device="meta")


WALL_ADAPTER = '''
from pathlib import Path
from types import SimpleNamespace
from safetensors.torch import load_file


def load_qwen_pretrain_weight(model, pretrain_weight_path):
    """Upstream wall_x.trainer.trainer_utils.load_qwen_pretrain_weight without the embedding resize."""
    merged = {}
    for file in sorted(Path(pretrain_weight_path).glob("*.safetensors")):
        merged.update(load_file(str(file)))
    renamed = model.rename_vlm_weights_for_vla(merged)
    return model, model.load_state_dict(renamed, strict=False)


class VLAdapter:
    def __init__(self, pretrained_path):
        self.cfg = SimpleNamespace(model=SimpleNamespace(pretrained_path=pretrained_path))

    @property
    def default_action_lr_keywords(self):
        return ["action_preprocessor", "moe.experts.1", "model.norms.1"]

    def load_weights(self, model, normalizer_action, normalizer_propri, **kwargs):
        if self.cfg.model.pretrained_path:
            model, err = load_qwen_pretrain_weight(model, self.cfg.model.pretrained_path)
        return model
'''


def wall_policy(torch):
    """Return a tiny WALL policy: a two-expert MoE layer, a tied head and an action preprocessor."""
    nn = torch.nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.moe = nn.Module()
            self.moe.experts = nn.ModuleList([nn.Linear(4, 4), nn.Linear(2, 2)])

    class Wall(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = nn.Linear(3, 4)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(6, 4)
            self.model.layers = nn.ModuleList([Layer()])
            self.model.norms = nn.ModuleList([nn.LayerNorm(4), nn.LayerNorm(2)])
            self.lm_head = nn.Linear(4, 6, bias=False)
            self.lm_head.weight = self.model.embed_tokens.weight
            self.action_preprocessor = nn.Linear(3, 2)

        def rename_vlm_weights_for_vla(self, weights):
            # The expert-0 part of upstream's renaming.
            return {key.replace(".mlp.", ".moe.experts.0.").replace("model.norm.", "model.norms.0."): value
                    for key, value in weights.items()}
    return Wall()


def test_wall_vlm_loader_rejects_partial_or_foreign_loads(tmp_path, capsys):
    import pytest
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file
    from robot_policy_suite.methods._wall_lingbot.upstream_entry import wall_vlm_loader
    weights = {"visual.weight": torch.randn(4, 3), "visual.bias": torch.randn(4),
               "model.embed_tokens.weight": torch.randn(6, 4), "model.layers.0.mlp.weight": torch.randn(4, 4),
               "model.layers.0.mlp.bias": torch.randn(4), "model.norm.weight": torch.randn(4),
               "model.norm.bias": torch.randn(4)}

    def hooked(name, tensors):
        """Write `tensors` as a checkpoint and return an upstream-like adapter module hooked to load it."""
        (tmp_path / name).mkdir()
        save_file(tensors, str(tmp_path / name / "model.safetensors"))
        module = types.ModuleType("wall_adapter")
        exec(WALL_ADAPTER, module.__dict__)  # Module globals, as upstream's load_weights resolves its loader there.
        upstream = module.load_qwen_pretrain_weight
        wall_vlm_loader(module, str(tmp_path / name))
        wall_vlm_loader(module, str(tmp_path / name))  # Installing twice is harmless.
        return module, module.VLAdapter(str(tmp_path / name)), upstream
    module, adapter, upstream = hooked("vlm", weights)
    model = wall_policy(torch)
    action = {k: v.clone() for k, v in model.state_dict().items() if "experts.1" in k or "norms.1" in k
              or k.startswith("action_preprocessor")}
    assert adapter.load_weights(model, None, None) is model
    state = model.state_dict()
    for key, tensor in weights.items():
        assert torch.equal(state[key.replace(".mlp.", ".moe.experts.0.").replace("model.norm.", "model.norms.0.")],
                           tensor)
    assert torch.equal(state["lm_head.weight"], weights["model.embed_tokens.weight"])  # Tied, so loaded once.
    assert all(torch.equal(state[k], v) for k, v in action.items())
    assert "7 tensors (0.0M values) loaded from the VLM, 6 action tensors" in capsys.readouterr().out
    assert module.load_qwen_pretrain_weight is upstream

    with pytest.raises(ValueError, match="is not policy.vlm"):
        module.VLAdapter(None).load_weights(wall_policy(torch), None, None)
    module, adapter, upstream = hooked("partial", {k: v for k, v in weights.items() if k != "model.layers.0.mlp.bias"})
    with pytest.raises(RuntimeError, match=r"tensors are not in the checkpoint: \['model.layers.0.moe.experts.0.bias'\]"):
        adapter.load_weights(wall_policy(torch), None, None)
    assert module.load_qwen_pretrain_weight is upstream
    _, adapter, _ = hooked("extra", dict(weights, **{"model.extra.weight": torch.randn(2)}))
    with pytest.raises(RuntimeError, match="match no policy tensor"):
        adapter.load_weights(wall_policy(torch), None, None)
    _, adapter, _ = hooked("shape", dict(weights, **{"visual.weight": torch.randn(4, 4)}))
    with pytest.raises(RuntimeError, match="size mismatch"):  # Upstream's load_state_dict already refuses.
        adapter.load_weights(wall_policy(torch), None, None)


# ---------------------------------------------------------------- Real checkpoints (CPU, backend environments)

def _load_safetensors(directory):
    """Load every safetensors file in `directory` into one dict."""
    from safetensors.torch import load_file
    weights = {}
    for file in sorted(Path(directory).glob("*.safetensors")):
        weights.update(load_file(str(file)))
    return weights


def _unique(tensors):
    """Return `(name, tensor)` once per distinct tensor, keeping the first name of tied tensors."""
    return {id(tensor): (name, tensor) for name, tensor in reversed(list(tensors.items()))}.values()


def _wall_unpad(model, name, value):
    """WALL pads vision MLP widths to a GEMM multiple when loading (Qwen2_5_VLMLP._load_from_state_dict).

    Returns the checkpoint-shaped part of a padded tensor and its zero padding.
    """
    import torch
    path, layer, _ = name.rsplit(".", 2)
    module = model.get_submodule(path)
    orig, full = module.intermediate_size, module.padded_intermediate_size
    if layer == "down_proj":
        return value[:, :orig], value[:, orig:]
    assert layer == "gate_up_proj", name
    return torch.cat([value[:orig], value[full:full + orig]]), torch.cat([value[orig:full], value[full + orig:]])


def verify_wall(recipe, vlm):
    """Build the WALL policy from a vlm-mode recipe and load the base VLM through the RPS hook on CPU."""
    import logging
    import torch
    from wall_x.config.loader import load_config
    from wall_x.trainer.adapters import ADAPTER_REGISTRY, vla_model_adapter
    from robot_policy_suite.methods._wall_lingbot.upstream_entry import wall_vlm_loader
    cfg = load_config(recipe)
    assert cfg.model.pretrained_path == vlm and not cfg.checkpoint.resume_from, "not a policy.init vlm recipe"
    adapter = ADAPTER_REGISTRY[cfg.model_type](cfg=cfg, logger=logging.getLogger("wall"))
    model = adapter.create_model(None, None, adapter.build_model_config())
    keywords = tuple(adapter.default_action_lr_keywords)
    is_action = lambda name: any(word in name for word in keywords)  # noqa: E731
    before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items() if is_action(name)}
    wall_vlm_loader(vla_model_adapter, vlm)
    adapter.load_weights(model, None, None)
    renamed = model.rename_vlm_weights_for_vla(_load_safetensors(vlm))
    tensors = model.state_dict(keep_vars=True)
    vlm_names = {name for name in tensors if not is_action(name)}
    tied = {name for name in vlm_names - set(renamed)
            if any(other in renamed for other, t in tensors.items() if t is tensors[name])}
    assert set(renamed) | tied == vlm_names, (sorted(vlm_names - set(renamed) - tied)[:5], sorted(set(renamed) - vlm_names)[:5])
    padded = 0
    for name, tensor in renamed.items():
        value = tensors[name].detach()
        if value.shape != tensor.shape:
            value, padding = _wall_unpad(model, name, value)
            assert not padding.any(), f"{name} padding is not zero"
            padded += 1
        assert value.shape == tensor.shape and torch.equal(value, tensor.to(value.dtype)), name
    for name, tensor in before.items():
        assert torch.equal(tensors[name].detach(), tensor), f"{name} changed"
    unique = list(_unique(tensors))
    counts = dict(checkpoint_tensors=len(renamed), padded_on_load=padded, tied_to_loaded=len(tied), policy_tensors=len(unique),
                  vlm_tensors=sum(not is_action(n) for n, _ in unique), action_tensors=sum(is_action(n) for n, _ in unique),
                  vlm_values=sum(t.numel() for n, t in unique if not is_action(n)),
                  action_values=sum(t.numel() for n, t in unique if is_action(n)))
    print("[RPS] WALL vlm check", json.dumps(counts), flush=True)
    return counts


def verify_lingbot(recipe, vlm):
    """Build the LingBot policy from a vlm-mode recipe as the trainer does, on CPU, through the RPS hook."""
    import importlib
    import importlib.util
    import torch
    try:
        import lerobot.utils.constants  # noqa: F401
    except ModuleNotFoundError:  # LeRobot 0.3.3 keeps constants at the package root; see upstream_entry.
        sys.modules.setdefault("lerobot.utils.constants", importlib.import_module("lerobot.constants"))
    if not torch.cuda.is_available():
        # CPU check only: LingBot's fused-MoE kernels look up pre-tuned configs by GPU model at import time,
        # and the Qwen3-VL config asks for FlashAttention 2 (GPU only), which only changes the forward pass.
        from transformers.modeling_utils import PreTrainedModel
        torch.cuda.get_device_capability = lambda *args, **kwargs: (9, 0)
        torch.cuda.get_device_name = lambda *args, **kwargs: "H100"
        PreTrainedModel._check_and_adjust_attn_implementation = lambda self, *args, **kwargs: "sdpa"
    import lingbotvla
    from lingbotvla.models import build_foundation_model, loader
    from lingbotvla.models.config_registry import get_config_registry
    from robot_policy_suite.methods._wall_lingbot import upstream_entry as native_train_callbacks
    train_section = yaml.safe_load(Path(recipe).read_text())["train"]
    # Rank 0 of the recipe's data-parallel world, which LingBot's arguments check against the batch sizes.
    world = train_section["global_batch_size"] // (train_section["micro_batch_size"]
                                                   * train_section["gradient_accumulation_steps"])
    for key, value in dict(LOCAL_RANK="0", RANK="0", WORLD_SIZE=str(world)).items():
        os.environ.setdefault(key, value)
    script = Path(lingbotvla.__file__).resolve().parents[1] / "tasks/vla/train_lingbotvla.py"
    spec = importlib.util.spec_from_file_location("rps_lingbot_train", script)
    train = sys.modules[spec.name] = importlib.util.module_from_spec(spec)  # Its dataclasses look it up there.
    spec.loader.exec_module(train)
    argv, sys.argv = sys.argv, [str(script), str(recipe)]
    try:
        args = train.parse_args(train.Arguments)
    finally:
        sys.argv = argv
    assert args.model.model_path is None, "not a policy.init vlm recipe"
    config_kwargs = {**vars(args.model), **vars(args.train)}
    config = get_config_registry().get_config_cls_from_config_key(args.model.config_key)(**config_kwargs)
    snapshot = {}
    original = native_train_callbacks.load_lingbot_vlm

    def load(model, path):
        weight_loader = type(model).get_weight_loader()
        prefix = weight_loader.get_submodule_prefix(model, weight_loader.get_vlm_submodule(model)) + "."
        snapshot.update(prefix=prefix, action={n: t.detach().clone() for n, t in model.state_dict().items()
                                               if not n.startswith(prefix)})
        return original(model, path)
    native_train_callbacks.load_lingbot_vlm = load
    try:
        native_train_callbacks.lingbot_scratch_loader(loader, vlm)
        model = build_foundation_model(
            config_path=args.model.config_path, config_cls=config, weights_path=args.model.model_path,
            torch_dtype="float32" if args.train.enable_mixed_precision else "bfloat16", init_device="cpu",
            force_use_huggingface=args.model.force_use_huggingface, config_kwargs=config_kwargs,
            moe_implementation=getattr(args.model, "moe_implementation", None))
    finally:
        native_train_callbacks.load_lingbot_vlm = original
    prefix, tensors = snapshot["prefix"], model.state_dict(keep_vars=True)
    weight_loader = type(model).get_weight_loader()
    mapped = {weight_loader.map_ckpt_key(k, load_vlm_only=True, post_training=False): v
              for k, v in _load_safetensors(vlm).items()}
    vlm_names = {name for name in tensors if name.startswith(prefix)}
    assert set(mapped) == vlm_names, (sorted(vlm_names - set(mapped))[:5], sorted(set(mapped) - vlm_names)[:5])
    for name, tensor in mapped.items():
        assert tensors[name].shape == tensor.shape and torch.equal(tensors[name].detach(), tensor.to(tensors[name].dtype)), name
    for name, tensor in snapshot["action"].items():
        assert torch.equal(tensors[name].detach(), tensor), f"{name} changed"
    unique = list(_unique(tensors))
    counts = dict(checkpoint_tensors=len(mapped), vlm_prefix=prefix, policy_tensors=len(unique),
                  vlm_tensors=sum(n.startswith(prefix) for n, _ in unique),
                  action_tensors=sum(not n.startswith(prefix) for n, _ in unique),
                  vlm_values=sum(t.numel() for n, t in unique if n.startswith(prefix)),
                  action_values=sum(t.numel() for n, t in unique if not n.startswith(prefix)))
    print("[RPS] LingBot vlm check", json.dumps(counts), flush=True)
    return counts


def _real(family):
    """Return the recipe and VLM paths for a real check of `family`, or skip when they are not available."""
    import pytest
    recipe, vlm = os.environ.get(f"RPS_TEST_{family.upper()}_RECIPE"), os.environ.get(f"RPS_TEST_{family.upper()}_VLM")
    if not recipe or not vlm:
        pytest.skip(f"set RPS_TEST_{family.upper()}_RECIPE and RPS_TEST_{family.upper()}_VLM")
    pytest.importorskip("wall_x" if family == "wall" else "lingbotvla")
    return recipe, vlm


def test_wall_base_vlm_matches_the_policy_vlm():
    assert verify_wall(*_real("wall"))["checkpoint_tensors"] > 0


def test_lingbot_base_vlm_matches_the_policy_vlm():
    assert verify_lingbot(*_real("lingbot"))["checkpoint_tensors"] > 0


if __name__ == "__main__":
    family, recipe, vlm = sys.argv[1:4]
    (verify_wall if family == "wall" else verify_lingbot)(recipe, vlm)
