"""`policy.init: vlm` for XR1: Hydra overrides, the Qwen3-VL weight mapping, and coverage by the real checkpoint."""
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from robot_policy_suite.methods.xr1 import vlm_init as xr1_vlm_init
from robot_policy_suite.data import xr1
from robot_policy_suite.methods.xr1.vlm_init import RUNNER, config_mismatches, unclassified

VLM = "/models/qwen3-vl-4b"
NATIVE = dict(data=dict(params=dict()))
SPACE = dict(data=dict(params=dict(action_schema="ee_rel")))
VLM_OVERRIDES = [f"model.type={RUNNER}", "model.params.pretrained=null", f"++model.params.vlm='{VLM}'"]
SPACE_OVERRIDE = "model.params.model.freq_excluded_dims=[]"


def vlm_cfg(**policy):
    """Return an ee_rel config that initializes XR1 from the VLM, updated with `policy`."""
    return dict(policy=dict(init="vlm", pretrained=None, vlm=VLM) | policy, data=dict(action_schema="ee_rel"))


def committed_checkpoint(root, step=2000, world_size=8):
    """Create a DeepSpeed checkpoint with every optimizer shard and a COMPLETED.json marker."""
    checkpoint = root / f"epoch=0-step={step}.ckpt"
    (checkpoint / f"global_step{step}").mkdir(parents=True)
    (checkpoint / "latest").write_text(f"global_step{step}")
    (checkpoint / f"global_step{step}/mp_rank_00_model_states.pt").write_bytes(b"x")
    for rank in range(world_size):
        (checkpoint / f"global_step{step}/rank{rank}_optim_states.pt").write_bytes(b"x")
    (checkpoint / "COMPLETED.json").write_text(json.dumps(dict(step=step, world_size=world_size)))
    return checkpoint


def test_vlm_overrides_select_the_runner_and_no_xr1_weights(tmp_path):
    """VLM init selects the VLM-init runner without XR1 weights, and rejects robot-pretrained weights, a
    missing or unexpanded VLM path, and unknown init modes."""
    from robot_policy_suite.methods.xr1.launch import trainer_overrides as xr1_overrides
    assert xr1_overrides(vlm_cfg(), SPACE, tmp_path) == VLM_OVERRIDES + [SPACE_OVERRIDE]
    native = vlm_cfg()
    native["data"]["action_schema"] = xr1.SCHEMA
    assert xr1_overrides(native, NATIVE, tmp_path) == VLM_OVERRIDES
    with pytest.raises(ValueError, match="no robot-pretrained"):
        xr1_overrides(vlm_cfg(pretrained="/ckpt/model_states.pt"), SPACE, tmp_path)
    with pytest.raises(ValueError, match="policy.vlm"):
        xr1_overrides(vlm_cfg(vlm=None), SPACE, tmp_path)
    with pytest.raises(ValueError, match="policy.vlm"):
        xr1_overrides(vlm_cfg(vlm="${XR1_VLM}"), SPACE, tmp_path)
    with pytest.raises(ValueError, match="policy.init must be"):
        xr1_overrides(vlm_cfg(init="partial"), SPACE, tmp_path)


def test_pretrained_and_scratch_overrides_are_unchanged(tmp_path):
    from robot_policy_suite.methods.xr1.launch import trainer_overrides as xr1_overrides
    pretrained = dict(policy=dict(pretrained="/ckpt/model_states.pt"), data=dict(action_schema=xr1.SCHEMA))
    assert xr1_overrides(pretrained, NATIVE, tmp_path) == ["model.params.pretrained=/ckpt/model_states.pt"]
    pretrained["policy"]["init"] = "pretrained"
    assert xr1_overrides(pretrained, NATIVE, tmp_path) == ["model.params.pretrained=/ckpt/model_states.pt"]
    scratch = dict(policy=dict(init="scratch", pretrained=None), data=dict(action_schema="ee_rel"))
    assert xr1_overrides(scratch, SPACE, tmp_path) == ["model.params.pretrained=null", SPACE_OVERRIDE]


def test_resume_from_the_run_checkpoint_takes_precedence_over_vlm_init(tmp_path):
    from robot_policy_suite.methods.xr1.launch import trainer_overrides as xr1_overrides
    checkpoint = committed_checkpoint(tmp_path)
    assert xr1_overrides(vlm_cfg(), SPACE, tmp_path) == [
        "model.params.pretrained=null", SPACE_OVERRIDE, f"trainer.ckpt_path='{checkpoint}'"]


def test_vlm_experiment_renders_the_runner(tmp_path, monkeypatch):
    from robot_policy_suite.config import experiment
    from robot_policy_suite.methods.xr1.launch import render
    monkeypatch.setattr("robot_policy_suite.methods.xr1.launch.verify_checkout", lambda *a, **kw: None)
    # A git repository with one commit stands in for the XR1 checkout.
    repo = tmp_path / "backend"
    (repo / "tools").mkdir(parents=True)
    (repo / "tools/train.py").write_text("")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"], check=True)
    data = tmp_path / "ee_rel.yaml"
    data.write_text(yaml.safe_dump(dict(data=dict(type="robot_policy_suite.methods.xr1.datamodule.SpaceDataModule",
                                                  params=dict(action_schema="ee_rel")))))
    root = Path(__file__).resolve().parents[1]
    policy = yaml.safe_load((root / "configs/policies/xr1.yaml").read_text())
    policy["policy"].update(init="vlm", pretrained=None, vlm="${XR1_VLM}")
    policy["train"].update(batch_size=12, global_batch_size=96)
    policy["data"] = dict(action_schema="ee_rel")
    policy["upstream"] = dict(xr1=dict(data_config=str(data)))
    (tmp_path / "xr1__vlm__ee_rel.yaml").write_text(yaml.safe_dump(policy))
    monkeypatch.setenv("XR1_VLM", VLM)
    site = dict(backends=dict(xr1=dict(repo=str(repo), python="/env/bin/python")),
                training=dict(nodes=1, gpus_per_node=8))
    cfg = experiment(root / "tests/fixtures/task.yaml", tmp_path / "xr1__vlm__ee_rel.yaml")
    plan = render(cfg, site, "train", tmp_path / "run")
    assert plan["argv"][-4:] == VLM_OVERRIDES + [SPACE_OVERRIDE]
    assert "model=posttrain" in plan["argv"]


def test_vlm_parts_and_config_comparison():
    """Every VLM tensor name is classified and unknown names are listed; the config check ignores dtype
    and model name but reports differing values."""
    names = ["model.visual.blocks.0.attn.qkv.weight", "model.visual.deepstack_merger_list.0.norm.weight",
             "model.language_model.embed_tokens.weight", "lm_head.weight", "model.action_embed.weight",
             "model.score_embed.weight"]
    assert unclassified(names) == []
    assert unclassified(names + ["model.visualizer.weight", "model.state_embed.weight"]) == [
        "model.state_embed.weight", "model.visualizer.weight"]
    model = dict(dtype="bfloat16", _name_or_path="Qwen/Qwen3-VL-4B-Instruct",
                 text_config=dict(rope_theta=5e6, dtype="bfloat16"))
    checkpoint = dict(dtype=None, _name_or_path="/models/vlm", text_config=dict(rope_theta=5e6))
    assert config_mismatches(model, checkpoint) == []
    assert config_mismatches(model, dict(text_config=dict(rope_theta=1e6))) == [
        "text_config.rope_theta: XR1 5000000.0, checkpoint 1000000.0"]


def tiny_qwen3_vl_config():
    """Return a minimal Qwen3-VL config; skip when the installed transformers lacks Qwen3-VL."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3VLConfig"):
        pytest.skip("this transformers has no Qwen3-VL")
    from transformers import Qwen3VLConfig
    return Qwen3VLConfig(
        text_config=dict(hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=4, vocab_size=12, tie_word_embeddings=True),
        vision_config=dict(depth=1, hidden_size=8, intermediate_size=16, num_heads=2, out_hidden_size=8,
                           deepstack_visual_indexes=[0]),
        tie_word_embeddings=True)


def tiny_xr1(torch):
    """Build XR1's module tree in miniature: mibot's Qwen3VLForConditionalGeneration (with action and score
    embeddings) and the action modules outside it."""
    nn = torch.nn
    xr1_model = nn.Module()
    vlm = xr1_model.vlm = nn.Module()
    vlm.config = tiny_qwen3_vl_config()
    vlm.model = nn.Module()
    vlm.model.visual = nn.Module()
    vlm.model.visual.patch_embed = nn.Linear(6, 8)
    vlm.model.visual.merger = nn.Linear(8, 8)
    vlm.model.visual.deepstack_merger_list = nn.ModuleList([nn.Linear(8, 8)])
    vlm.model.language_model = nn.Module()
    vlm.model.language_model.embed_tokens = nn.Embedding(12, 8)
    vlm.model.language_model.layers = nn.ModuleList([nn.Linear(8, 8)])
    vlm.model.language_model.norm = nn.LayerNorm(8)
    vlm.model.language_model.register_buffer("inv_freq", torch.ones(2), persistent=False)
    vlm.model.action_embed = nn.Embedding(3, 8)
    vlm.model.score_embed = nn.Embedding(1, 8)
    vlm.lm_head = nn.Linear(8, 12, bias=False)
    vlm.lm_head.weight = vlm.model.language_model.embed_tokens.weight
    xr1_model.dit = nn.Linear(8, 8)
    xr1_model.state_projector = nn.Linear(4, 8, bias=False)
    return xr1_model.to(torch.bfloat16)


def qwen3_vl_checkpoint(torch, path, model):
    """Write an HF Qwen3-VL directory for `model`: its config plus every VLM tensor except the tied lm_head
    and XR1's action and score embeddings."""
    from safetensors.torch import save_file
    torch.manual_seed(1)
    skipped = ("lm_head.", "model.action_embed.", "model.score_embed.")
    tensors = {name: torch.randn(value.shape).to(torch.bfloat16)
               for name, value in model.vlm.state_dict().items() if not name.startswith(skipped)}
    path.mkdir(parents=True, exist_ok=True)
    model.vlm.config.save_pretrained(path)
    save_file(tensors, str(path / "model.safetensors"))
    return tensors


def test_load_fills_qwen3_vl_and_keeps_action_modules_random(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    model = tiny_xr1(torch)
    tensors = qwen3_vl_checkpoint(torch, tmp_path / "vlm", model)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    report = xr1_vlm_init.load(model, tmp_path / "vlm")
    state = model.state_dict()
    for name, value in tensors.items():
        assert torch.equal(state[f"vlm.{name}"], value), name
    embed = model.vlm.model.language_model.embed_tokens.weight
    assert model.vlm.lm_head.weight is embed
    assert torch.equal(embed, tensors["model.language_model.embed_tokens.weight"])
    loaded = ("vlm.model.visual.", "vlm.model.language_model.", "vlm.lm_head.")
    random = [k for k in state if not k.startswith(loaded)]
    assert sorted(random) == ["dit.bias", "dit.weight", "state_projector.weight",
                              "vlm.model.action_embed.weight", "vlm.model.score_embed.weight"]
    assert all(torch.equal(state[k], before[k]) for k in random)
    assert report["tensors"] == len(tensors) == 11
    assert report["loaded"] == sum(v.numel() for v in tensors.values())
    # 24 + 8 + 72 + 32 = 136 parameters keep their random initialization.
    assert report["random"] == {"vlm.model.action_embed": 24, "vlm.model.score_embed": 8, "dit": 72,
                                "state_projector": 32}
    text = xr1_vlm_init.summary(report)
    assert "11 Qwen3-VL tensors" in text and "random init (136 parameters)" in text


def test_load_fails_loudly(tmp_path):
    """Missing, unexpected, action-module and misshaped tensors, a differing config and an unmapped module
    each fail with a specific error."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from safetensors.torch import save_file
    tensors = qwen3_vl_checkpoint(torch, tmp_path / "vlm", tiny_xr1(torch))
    cases = dict(
        missing=(lambda t: t.pop("model.visual.merger.bias"), "not in the checkpoint"),
        unexpected=(lambda t: t.__setitem__("model.visual.extra.weight", torch.zeros(1)), "no place"),
        action=(lambda t: t.__setitem__("model.action_embed.weight", torch.zeros(3, 8)), "no place"),
        shape=(lambda t: t.__setitem__("model.visual.merger.bias", torch.zeros(9)), "shape"))
    for name, (change, message) in cases.items():
        broken = dict(tensors)
        change(broken)
        (tmp_path / name).mkdir()
        tiny_qwen3_vl_config().save_pretrained(tmp_path / name)
        save_file(broken, str(tmp_path / name / "model.safetensors"))
        with pytest.raises(ValueError, match=message):
            xr1_vlm_init.load(tiny_xr1(torch), tmp_path / name)
    other = tiny_qwen3_vl_config()
    other.text_config.rope_theta = 1.0
    other.save_pretrained(tmp_path / "vlm")
    with pytest.raises(ValueError, match="text_config.rope_theta"):
        xr1_vlm_init.load(tiny_xr1(torch), tmp_path / "vlm")
    tiny_qwen3_vl_config().save_pretrained(tmp_path / "vlm")
    model = tiny_xr1(torch)
    model.vlm.model.state_embed = torch.nn.Embedding(1, 8)
    with pytest.raises(ValueError, match="model.state_embed.weight"):
        xr1_vlm_init.load(model, tmp_path / "vlm")


@pytest.mark.skipif(not (importlib.util.find_spec("mibot") and os.environ.get("XR1_VLM")),
                    reason="needs XR1's code on PYTHONPATH, its Qwen3-VL config in HF_HOME and XR1_VLM")
def test_qwen3_vl_checkpoint_covers_xr1_vlm():
    """The real Qwen3-VL checkpoint covers every VLM tensor of XR1's real model.

    The model is built on the meta device by XR1's registry through VlmInitRunner.
    """
    import torch
    from mibot.models import MIMODEL
    from mibot.models.VLM import qwen3vl
    path = Path(os.environ["XR1_VLM"])
    generation = qwen3vl.Qwen3VLForConditionalGeneration
    own = generation.__dict__.get("_from_config")
    if not torch.cuda.is_available():  # Module names and shapes do not depend on the attention kernel.
        from_config = generation._from_config
        generation._from_config = classmethod(
            lambda cls, config, **kw: from_config(config, **(kw | dict(attn_implementation="sdpa"))))
    load, reports = xr1_vlm_init.load, []
    xr1_vlm_init.load = lambda model, vlm: reports.append(load(model, vlm)) or reports[-1]
    validate = torch.distributions.Distribution._validate_args
    torch.distributions.Distribution.set_default_validate_args(False)  # XR1's Beta validates values with .item().
    try:
        runner = MIMODEL.build(dict(type=RUNNER, params=dict(pretrained=None, vlm=str(path), model=dict(
            type="xr1", freq_coefficient=1.0, freq_excluded_dims=[], ffn_gradient_checkpointing=True,
            async_train=True))))
        with torch.device("meta"):
            runner.configure_model()
    finally:
        xr1_vlm_init.load = load
        torch.distributions.Distribution.set_default_validate_args(validate)
        if own is not None:
            generation._from_config = own
        elif "_from_config" in generation.__dict__:
            del generation._from_config
    assert type(runner).__name__ == "VlmInitRunner" and runner._pretrained is None
    report, = reports
    vlm = runner.model.vlm
    checkpoint = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    names = list(vlm.state_dict())
    parts = {p: [n for n in names if xr1_vlm_init.part(n, (p,))]
             for p in xr1_vlm_init.VLM_PARTS + xr1_vlm_init.ACTION_PARTS}
    action = {n for p in xr1_vlm_init.ACTION_PARTS for n in parts[p]}
    assert vlm.lm_head.weight is vlm.model.language_model.embed_tokens.weight
    assert set(checkpoint) == set(names) - {"lm_head.weight"} - action
    assert report["tensors"] == len(checkpoint)
    print(f"checkpoint tensors {len(checkpoint)}; xr1.vlm state tensors {len(names)}: "
          + ", ".join(f"{p} {len(v)}" for p, v in parts.items()) + "\n" + xr1_vlm_init.summary(report))
