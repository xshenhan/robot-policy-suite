"""Model adapter for Re3Sim's language-conditioned DINOv2 ACT on the RPS training loop.

Provides `build_training` and `load_runtime`. The upstream model is vendored as `re3sim_act`
(third_party/re3sim_act). RPS fixes its patch-grid layout and singleton positional encoding, and passes
the language embedding by keyword in both training and inference.
"""
from __future__ import annotations

from argparse import Namespace
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from robot_policy_suite.config import require
from robot_policy_suite.data.actions import dimensions


def upstream_model(cfg):
    """Build Re3Sim's `DETRVAEDinoCondition` with RPS's patch grid and shared positional encoding.

    DINOv2 comes from `policy.backbone_repo` and `policy.backbone_weights` (defaulting to the Torch Hub
    cache) when both exist locally; otherwise Re3Sim's own builder locates it.

    Raises:
        FileNotFoundError: If an explicitly configured DINOv2 repository or weights file is missing.
    """
    p = cfg["policy"]
    action_dim, state_dim = dimensions(cfg["data"]["action_schema"])
    args = Namespace(state_dim=state_dim, action_dim=action_dim, num_queries=p["horizon"],
                     camera_names=cfg["data"]["cameras"], backbone=p["backbone"],
                     lr_backbone=0 if p["freeze_backbone"] else 1, freeze_backbone=p["freeze_backbone"],
                     masks=False, position_embedding="sine", hidden_dim=p["hidden_dim"],
                     dropout=p["dropout"], nheads=p["nheads"], dim_feedforward=p["dim_feedforward"],
                     enc_layers=p["enc_layers"], dec_layers=p["dec_layers"], pre_norm=False)
    # Prefer complete local assets so that Torch Hub does not query GitHub.
    hub = Path(torch.hub.get_dir())
    repo = p.get("backbone_repo", hub / "facebookresearch_dinov2_main")
    weights = p.get("backbone_weights", hub / "checkpoints" / f"{p['backbone']}_pretrain.pth")
    dino_repo = Path(require(repo, "policy.backbone_repo")).expanduser()
    dino_weights = Path(require(weights, "policy.backbone_weights")).expanduser()
    if "backbone_repo" in p or "backbone_weights" in p:
        if not dino_repo.is_dir():
            raise FileNotFoundError(f"DINOv2 repository missing at {dino_repo}; set policy.backbone_repo")
        if not dino_weights.is_file():
            raise FileNotFoundError(f"DINOv2 weights missing at {dino_weights}; set policy.backbone_weights")
    from re3sim_act.models import backbone as backbone_module
    from re3sim_act.models import detr_vae as module

    if dino_repo.is_dir() and dino_weights.is_file():
        body = torch.hub.load(str(dino_repo), p["backbone"], source="local", pretrained=False)
        body.load_state_dict(torch.load(dino_weights, map_location="cpu", weights_only=True))
        body.requires_grad_(not p["freeze_backbone"])
        # DINOv2's mask token is used only for masked-image pretraining and never receives a gradient here.
        if hasattr(body, "mask_token"):
            body.mask_token.requires_grad_(False)
        backbone = PatchGrid(body, body.embed_dim)
        joiner = backbone_module.Joiner(backbone, backbone_module.build_position_encoding(args))
        joiner.num_channels = backbone.num_channels
        model = module.DETRVAEDinoCondition(
            [joiner], module.build_transformer(args), module.build_encoder(args),
            state_dim=state_dim, action_dim=action_dim, num_queries=p["horizon"],
            camera_names=cfg["data"]["cameras"],
        )
        print(f"Re3Sim ACT: loaded DINOv2 from {dino_repo} with weights {dino_weights}", flush=True)
    else:
        print("Re3Sim ACT: discovering DINOv2 assets with the upstream builder", flush=True)
        model = module.dino_condition_build(args)
    # Both construction paths end with the same patch grid and a positional encoding shared by the batch.
    joiner = model.backbones[0]
    joiner[0] = PatchGrid(joiner[0].body, joiner[0].num_channels)
    model.backbones[0] = SharedPosition(joiner)
    return model


class PatchGrid(nn.Module):
    """DINOv2 backbone that returns its patch tokens as a 16x22 feature map.

    Args:
        body: A DINOv2 ViT with patch size 14.
        channels: The token width (`embed_dim`).
    """

    def __init__(self, body, channels):
        super().__init__()
        self.body, self.num_channels = body, channels

    def forward(self, image):
        """Map `(B, 3, 224, 308)` images to `{"0": (B, channels, 16, 22)}` features.

        Raises:
            ValueError: If the image does not yield 16x22 patches.
        """
        tokens = self.body.forward_features(image)["x_norm_patchtokens"]
        if tokens.shape[1] != 16 * 22:
            raise ValueError("Conditioned Re3Sim ACT requires 224x308 images")
        return OrderedDict({"0": tokens.reshape(len(tokens), 16, 22, -1).permute(0, 3, 1, 2)})


class SharedPosition(nn.Module):
    """Backbone joiner wrapper that returns one positional encoding for the whole batch."""

    def __init__(self, joiner):
        super().__init__()
        self.joiner = joiner

    def forward(self, image):
        features, positions = self.joiner(image)
        # Re3Sim's transformer expands this singleton over the batch.
        return features, [pos[:1] for pos in positions]


def masked_objective(prediction, target, mask, mu, logvar, kl_weight):
    """Return ACT's loss: masked L1 reconstruction plus `kl_weight` times the latent KL divergence.

    Args:
        prediction, target: `(B, T, D)` normalized action chunks.
        mask: `(B, T, D)` weights, 1 for supervised action slots and 0 elsewhere.
        mu, logvar: Mean and log-variance of the CVAE latent posterior.
        kl_weight: Weight of the KL term.

    Raises:
        ValueError: If the mask selects no target.
    """
    valid = mask.sum()
    if valid <= 0:
        raise ValueError("ACT batch contains no valid action targets")
    reconstruction = ((prediction - target).abs() * mask).sum() / valid
    kl = -.5 * (1 + logvar - mu.square() - logvar.exp()).sum(-1).mean()
    return reconstruction + kl_weight * kl


class ACT(nn.Module):
    """Re3Sim ACT with a frozen CLIP text encoder, image augmentation and a masked loss.

    Args:
        cfg: The merged experiment configuration.

    Raises:
        ValueError: If the CLIP text encoder does not project to 512 dimensions.
    """

    def __init__(self, cfg):
        super().__init__()
        from robot_policy_suite.training.augment import make_augmentation
        self.cfg = cfg
        self.model = upstream_model(cfg)
        self.augmentation = make_augmentation(cfg["policy"], cfg["data"]["cameras"]) or nn.Identity()
        # `policy.language: false` keeps the conditioned model but feeds a constant zero embedding, so
        # the instruction carries no information and CLIP is not loaded.
        self.text = None
        if cfg["policy"].get("language", True):
            from transformers import CLIPTextModelWithProjection
            text_encoder = require(cfg["policy"].get("text_encoder"), "policy.text_encoder")
            self.text = CLIPTextModelWithProjection.from_pretrained(text_encoder)
            self.text.requires_grad_(False).eval()
            if self.text.config.projection_dim != 512:
                raise ValueError("Re3Sim language projection expects a 512-dimensional CLIP embedding")

    def train(self, mode=True):
        """Set the training mode, keeping CLIP and a frozen backbone in eval mode."""
        super().train(mode)
        if self.text is not None:
            self.text.eval()
        if self.cfg["policy"]["freeze_backbone"]:
            self.model.backbones.eval()
        return self

    def inputs(self, batch):
        """Prepare ACT's inputs from a collated batch.

        Returns:
            tuple: The current state `(B, state_dim)`; images `(B, cameras, 3, 224, 308)`, resized and
            normalized with ImageNet statistics (augmented in training); and the language embedding
            `(B, 512)`.
        """
        if self.text is None:
            lang = batch["state"].new_zeros(len(batch["state"]), 512)
        else:
            with torch.no_grad():
                lang = self.text(**batch["tokens"]).text_embeds.float()
        image = torch.stack([batch["images"][c][:, 0] for c in self.cfg["data"]["cameras"]], 1)
        if self.training:
            image = self.augmentation(image)
        b, c, _, h, w = image.shape
        image = F.interpolate(image.flatten(0, 1), size=(224, 308), mode="bilinear", align_corners=False)
        mean = image.new_tensor([.485, .456, .406])[None, :, None, None]
        std = image.new_tensor([.229, .224, .225])[None, :, None, None]
        return batch["state"][:, 0], ((image - mean) / std).reshape(b, c, 3, 224, 308), lang

    def forward(self, batch):
        """Return the scalar training loss for a collated batch."""
        qpos, image, lang = self.inputs(batch)
        mask = batch["action_mask"]
        target = batch["action"].masked_fill(mask == 0, 0)
        # A step counts as padding for the CVAE encoder only when none of its slots is supervised.
        is_pad = ~mask.bool().any(-1)
        predicted, _, (mu, logvar), _, _ = self.model(
            qpos, image, None, actions=target, is_pad=is_pad, lang_emb=lang)
        return masked_objective(predicted, target, mask, mu, logvar, self.cfg["policy"]["kl_weight"])

    @torch.inference_mode()
    def predict(self, batch):
        """Return the first `policy.execution_horizon` normalized actions, `(B, T, D)`."""
        qpos, image, lang = self.inputs(batch)
        predicted, *_ = self.model(qpos, image, None, lang_emb=lang)
        return predicted[:, :self.cfg["policy"]["execution_horizon"]]

    def compile_for_serving(self, mode):
        """Compile the upstream model (camera backbones and transformer); CLIP stays eager."""
        from robot_policy_suite.serve.acceleration import compile_method
        compile_method(self.model, "forward", mode)

    def save_modules(self, directory):
        """Save the full state dict to `directory/model.pt`."""
        torch.save(self.state_dict(), directory / "model.pt")

    def load_modules(self, directory):
        """Load the state dict saved by `save_modules`, strictly."""
        self.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))


class Collator:
    """Collate raw samples into ACT batches: float images in [0, 1], normalized state and action, tokens.

    Args:
        cfg: The merged experiment configuration.
        normalizer: The run's normalization statistics, applied to state and action.
    """

    def __init__(self, cfg, normalizer):
        self.tokenizer = None
        if cfg["policy"].get("language", True):
            from transformers import AutoTokenizer
            text_encoder = require(cfg["policy"].get("text_encoder"), "policy.text_encoder")
            self.tokenizer = AutoTokenizer.from_pretrained(text_encoder)
        self.normalizer = normalizer

    def __call__(self, samples):
        batch = dict(images={c: torch.from_numpy(np.stack([s["images"][c] for s in samples])
                                                .transpose(0, 1, 4, 2, 3)).float() / 255
                             for c in samples[0]["images"]},
                     state=torch.from_numpy(self.normalizer.transform(np.stack([s["states"] for s in samples]), "state")),
                     action=torch.from_numpy(self.normalizer.transform(np.stack([s["action"] for s in samples]), "action")),
                     action_mask=torch.from_numpy(np.stack([s.get("action_mask", np.ones_like(s["action"])) for s in samples])))
        if self.tokenizer is not None:
            # Never truncate silently: truncation could drop object counts near the end of a prompt.
            tokens = self.tokenizer([s["prompt"] for s in samples], padding=True, truncation=False, return_tensors="pt")
            if tokens["input_ids"].shape[1] > self.tokenizer.model_max_length:
                raise ValueError("ACT instruction exceeds CLIP token limit; shorten it without dropping counts")
            batch["tokens"] = dict(tokens)
        return batch


def build_training(cfg, normalizer):
    """Return the ACT module and its collator for the RPS training loop."""
    return ACT(cfg), Collator(cfg, normalizer)


def load_runtime(cfg, normalizer, checkpoint):
    """Return the ACT module restored from an RPS training-loop checkpoint, and its collator."""
    model, collator = build_training(cfg, normalizer)
    model.load_modules(checkpoint)
    return model, collator
