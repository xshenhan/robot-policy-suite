"""Conversion of Prismatic VLM and timm ViT weights into the OpenVLA-OFT module layout."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")

from robot_policy_suite.methods.openvla import vlm_init as openvla_vlm
from robot_policy_suite.methods.vlm_init import load_vlm


def prismatic_model():
    """Prismatic's saved module state dicts: fused GELU MLP projector and the Llama wrapper under `llm.`."""
    torch.manual_seed(0)
    return {
        "projector": {"projector.0.weight": torch.randn(8, 6), "projector.0.bias": torch.randn(8),
                      "projector.2.weight": torch.randn(4, 8), "projector.2.bias": torch.randn(4),
                      "projector.4.weight": torch.randn(4, 4), "projector.4.bias": torch.randn(4)},
        "llm_backbone": {"llm.model.embed_tokens.weight": torch.randn(5, 4), "llm.lm_head.weight": torch.randn(5, 4)},
    }


def timm_vit():
    """A timm ViT state dict with a LayerScale `gamma`, a fused qkv projection and a position embedding."""
    return {"blocks.0.ls1.gamma": torch.randn(3), "blocks.0.attn.qkv.weight": torch.randn(9, 3), "pos_embed": torch.randn(1, 2, 3)}


class TinyOpenVLA(torch.nn.Module):
    """OpenVLAForActionPrediction's top-level layout: vision_backbone, projector, language_model."""

    def __init__(self):
        super().__init__()
        self.vision_backbone = torch.nn.Module()
        for name in ("featurizer", "fused_featurizer"):
            featurizer = torch.nn.Module()
            featurizer.pos_embed = torch.nn.Parameter(torch.zeros(1, 2, 3))
            featurizer.blocks = torch.nn.ModuleList([torch.nn.Module()])
            featurizer.blocks[0].ls1 = torch.nn.Module()
            featurizer.blocks[0].ls1.scale_factor = torch.nn.Parameter(torch.zeros(3))
            featurizer.blocks[0].attn = torch.nn.Module()
            featurizer.blocks[0].attn.qkv = torch.nn.Linear(3, 9, bias=False)
            setattr(self.vision_backbone, name, featurizer)
        self.projector = torch.nn.Module()
        self.projector.fc1, self.projector.fc2, self.projector.fc3 = (torch.nn.Linear(6, 8), torch.nn.Linear(8, 4),
                                                                      torch.nn.Linear(4, 4))
        self.language_model = torch.nn.Module()
        self.language_model.model = torch.nn.Module()
        self.language_model.model.embed_tokens = torch.nn.Embedding(5, 4)
        self.language_model.lm_head = torch.nn.Linear(4, 5, bias=False)
        self.to(torch.bfloat16)


def test_prismatic_names_map_onto_openvla_and_load_strictly(tmp_path):
    """Source tensors are renamed without copies, saved as several shards, and load into every module key."""
    model, dino, siglip = prismatic_model(), timm_vit(), timm_vit()
    converted = openvla_vlm.convert(model, dino, siglip)
    assert converted["projector.fc3.bias"] is model["projector"]["projector.4.bias"]
    assert converted["language_model.lm_head.weight"] is model["llm_backbone"]["llm.lm_head.weight"]
    assert converted["vision_backbone.featurizer.blocks.0.ls1.scale_factor"] is dino["blocks.0.ls1.gamma"]
    assert converted["vision_backbone.fused_featurizer.pos_embed"] is siglip["pos_embed"]
    module = TinyOpenVLA()
    expected = {k: tuple(v.shape) for k, v in module.state_dict().items()}
    openvla_vlm.check(converted, expected)
    # A 64-byte shard limit forces several shard files.
    openvla_vlm.save_sharded(converted, tmp_path, shard_bytes=64)
    assert len(list(tmp_path.glob("model-*.safetensors"))) > 1
    assert load_vlm(module, tmp_path, trim_rows=()) == len(expected)
    assert torch.equal(module.vision_backbone.featurizer.blocks[0].ls1.scale_factor,
                       dino["blocks.0.ls1.gamma"].to(torch.bfloat16))
    assert torch.equal(module.projector.fc1.weight, model["projector"]["projector.0.weight"].to(torch.bfloat16))


def test_layout_mismatches_fail():
    """A missing key, an unexpected key, a wrong shape or an unknown projector layout raises ValueError."""
    converted = openvla_vlm.convert(prismatic_model(), timm_vit(), timm_vit())
    expected = {k: tuple(v.shape) for k, v in TinyOpenVLA().state_dict().items()}
    for change in (lambda c: c.pop("projector.fc2.bias"),
                   lambda c: c.__setitem__("language_model.model.norm.weight", torch.zeros(4)),
                   lambda c: c.__setitem__("projector.fc1.bias", torch.zeros(7))):
        broken = dict(converted)
        change(broken)
        with pytest.raises(ValueError):
            openvla_vlm.check(broken, expected)
    with pytest.raises(ValueError):
        openvla_vlm.convert({**prismatic_model(), "projector": {"mlp.0.weight": torch.zeros(1)}}, {}, {})
