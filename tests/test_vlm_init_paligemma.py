"""`policy.init: vlm` for PaliGemma-based policies: strict weight loading, the openpi hook and image augmentation."""
import sys
import types

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from robot_policy_suite.methods.vlm_init import PALIGEMMA_RENAMES, load_paligemma, load_vlm


class TinyPaliGemma(torch.nn.Module):
    """A miniature of transformers' PaliGemmaForConditionalGeneration: backbone under `model.`, lm_head tied."""

    def __init__(self, vocab=6):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.vision_tower = torch.nn.Linear(3, 4)
        self.model.multi_modal_projector = torch.nn.Module()
        self.model.multi_modal_projector.linear = torch.nn.Linear(4, 4)
        self.model.language_model = torch.nn.Module()
        self.model.language_model.embed_tokens = torch.nn.Embedding(vocab, 4)
        self.model.language_model.norm = torch.nn.LayerNorm(4)
        self.lm_head = torch.nn.Linear(4, vocab, bias=False)
        self.tie_weights()
        self.to(torch.bfloat16)

    def tie_weights(self):
        self.lm_head.weight = self.model.language_model.embed_tokens.weight


def hf_checkpoint(path, vocab=6, padded=8):
    """Write a checkpoint in the HF key layout used before transformers 4.52.

    The embedding has `padded` rows, more than the `vocab` the model uses, as PaliGemma's does.
    """
    torch.manual_seed(1)
    tensors = {
        "vision_tower.weight": torch.randn(4, 3), "vision_tower.bias": torch.randn(4),
        "multi_modal_projector.linear.weight": torch.randn(4, 4), "multi_modal_projector.linear.bias": torch.randn(4),
        "language_model.model.embed_tokens.weight": torch.randn(padded, 4),
        "language_model.model.norm.weight": torch.randn(4), "language_model.model.norm.bias": torch.randn(4),
    }
    path.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file(tensors, str(path / "model.safetensors"))
    return tensors


def test_paligemma_weights_fill_every_tensor_and_drop_only_padding_rows(tmp_path):
    tensors = hf_checkpoint(tmp_path / "vlm")
    module = TinyPaliGemma()
    assert load_paligemma(module, tmp_path / "vlm") == len(tensors)
    embed = module.model.language_model.embed_tokens.weight
    assert embed.dtype == torch.bfloat16
    assert torch.equal(embed, tensors["language_model.model.embed_tokens.weight"][:6].to(torch.bfloat16))
    assert module.lm_head.weight is embed
    assert torch.equal(module.model.multi_modal_projector.linear.bias,
                       tensors["multi_modal_projector.linear.bias"].to(torch.bfloat16))


def test_loading_fails_on_missing_unexpected_or_misshaped_tensors(tmp_path):
    tensors = hf_checkpoint(tmp_path / "vlm")
    for name, change in (("missing", lambda t: t.pop("language_model.model.norm.bias")),
                         ("unexpected", lambda t: t.__setitem__("language_model.model.extra.weight", torch.zeros(1))),
                         ("shape", lambda t: t.__setitem__("vision_tower.bias", torch.zeros(5)))):
        broken = dict(tensors)
        change(broken)
        (tmp_path / name).mkdir()
        safetensors_torch.save_file(broken, str(tmp_path / name / "model.safetensors"))
        with pytest.raises(ValueError):
            load_vlm(TinyPaliGemma(), tmp_path / name, PALIGEMMA_RENAMES)


def test_sharded_checkpoints_are_read_through_their_index(tmp_path):
    import json
    tensors = hf_checkpoint(tmp_path / "single")
    shard = tmp_path / "sharded"
    shard.mkdir()
    names = sorted(tensors)
    split = {"model-00001-of-00002.safetensors": names[:3], "model-00002-of-00002.safetensors": names[3:]}
    for file, keys in split.items():
        safetensors_torch.save_file({k: tensors[k] for k in keys}, str(shard / file))
    (shard / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {k: f for f, keys in split.items() for k in keys}}))
    assert load_vlm(TinyPaliGemma(), shard, PALIGEMMA_RENAMES) == len(tensors)


def test_openpi_trainer_loads_the_vlm_into_every_model_it_builds(monkeypatch, tmp_path):
    hf_checkpoint(tmp_path / "vlm")

    # A stand-in for openpi's PI0Pytorch, installed under its real module path.

    class PI0Pytorch(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.paligemma_with_expert = torch.nn.Module()
            self.paligemma_with_expert.paligemma = TinyPaliGemma()
            self.action_out_proj = torch.nn.Linear(4, 2)

    pi0_pytorch = types.ModuleType("openpi.models_pytorch.pi0_pytorch")
    pi0_pytorch.PI0Pytorch = PI0Pytorch
    package = types.ModuleType("openpi.models_pytorch")
    package.pi0_pytorch = pi0_pytorch
    monkeypatch.setitem(sys.modules, "openpi", types.ModuleType("openpi"))
    monkeypatch.setitem(sys.modules, "openpi.models_pytorch", package)
    monkeypatch.setitem(sys.modules, "openpi.models_pytorch.pi0_pytorch", pi0_pytorch)
    from robot_policy_suite.methods.pi.openpi_pytorch.upstream_entry import install_vlm_init
    install_vlm_init(tmp_path / "vlm")
    torch.manual_seed(0)
    model = pi0_pytorch.PI0Pytorch(None)
    assert isinstance(model, PI0Pytorch)
    projector = model.paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight
    assert torch.equal(projector, safetensors_torch.load_file(str(tmp_path / "vlm/model.safetensors"))[
        "multi_modal_projector.linear.weight"].to(torch.bfloat16))


def test_make_augmentation_selects_the_recipe():
    """No augmentation by default or for `none`; openpi's recipe by name or the official flag; others fail."""
    from robot_policy_suite.training.augment import OpenPIAugmentation, make_augmentation
    assert make_augmentation({}, ["ego"]) is None
    assert make_augmentation({"augmentation": "none"}, ["ego"]) is None
    assert callable(make_augmentation({"official_augmentation": True}, ["ego"]))
    assert isinstance(make_augmentation({"augmentation": "openpi"}, ["ego"]), OpenPIAugmentation)
    with pytest.raises(ValueError):
        make_augmentation({"augmentation": "strong"}, ["ego"])


def test_openpi_augmentation_draws_per_image_and_keeps_wrist_geometry():
    """Each image draws its own augmentation, wrist views keep their geometry, and the camera count must
    match the batch."""
    pytest.importorskip("torchvision")
    from robot_policy_suite.training.augment import OpenPIAugmentation
    torch.manual_seed(0)
    gradient = torch.linspace(0, 1, 32).repeat(32, 1)  # A horizontal ramp, which geometric changes move.
    image = torch.stack([gradient, gradient.T, (gradient + gradient.T) / 2])
    batch = image.expand(2, 2, 3, 32, 32).clone()
    out = OpenPIAugmentation(["ego", "wrist_right"])(batch)
    assert out.shape == batch.shape and out.min() >= 0 and out.max() <= 1
    assert not torch.allclose(out[0, 0], out[1, 0])  # Each image draws independent parameters.
    # Wrist views only get color jitter, which keeps a monotonic ramp's columns in order in the red channel.
    red = out[0, 1, 0, 0]
    assert torch.all(red[1:] >= red[:-1] - 1e-6)
    with pytest.raises(ValueError):
        OpenPIAugmentation(["ego"])(batch)
