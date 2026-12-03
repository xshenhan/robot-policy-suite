"""Model adapter for OpenVLA-OFT on the RPS training loop.

Provides `build_training` and `load_runtime`: the pinned Hugging Face model with OFT's parallel L1
regression action head and proprioception projector, sized by the action space. The backbone is
fine-tuned with LoRA from a pretrained OpenVLA, or trained in full for scratch and VLM initialization.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
from torch import nn

from robot_policy_suite.config import require
from robot_policy_suite.data.actions import SCHEMA, dimensions

# Token ids of OpenVLA's Llama 2 tokenizer (32000 entries; OFT's action tokens are its last 256).
EMPTY_TOKEN = 29871  # "▁", which OFT's predict_action appends after the prompt.
ACTION_TOKEN = 32000 - 128  # Any action token: OFT zeroes their embeddings, so which one does not matter.
STOP_TOKEN = 2  # </s>, prismatic.vla.constants.STOP_INDEX.


def configure(cfg):
    """Pass the action space's widths and the horizon to OFT through RPS_ACTION_DIM, RPS_STATE_DIM and
    RPS_ACTION_HORIZON.

    OFT reads ACTION_DIM, PROPRIO_DIM and NUM_ACTIONS_CHUNK as module constants of
    `prismatic.vla.constants` (third_party/openvla_oft), which upstream OFT hard-codes per robot; the
    vendored copy reads them from these variables when first imported. This must therefore run before
    any OFT import, and one process can hold only one set of widths.

    Raises:
        RuntimeError: If OFT was already imported with different widths or horizon.
    """
    action_dim, state_dim = dimensions(cfg["data"].get("action_schema", SCHEMA))
    values = dict(ACTION_DIM=action_dim, STATE_DIM=state_dim, ACTION_HORIZON=cfg["policy"]["horizon"])
    module = sys.modules.get("prismatic.vla.constants")
    if module and (module.NUM_ACTIONS_CHUNK, module.ACTION_DIM, module.PROPRIO_DIM) != (
            values["ACTION_HORIZON"], action_dim, state_dim):
        raise RuntimeError("Different OFT horizons or schemas require separate processes")
    for key, value in values.items():
        os.environ["RPS_" + key] = str(value)


def load_processor(pretrained):
    """Load the PrismaticProcessor of `pretrained` with the vendored (not remote) processor code."""
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
    from transformers import AutoConfig, AutoImageProcessor, AutoProcessor
    # ProcessorMixin resolves its image component through AutoImageProcessor.
    AutoConfig.register("openvla", OpenVLAConfig, exist_ok=True)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor, exist_ok=True)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor, exist_ok=True)
    return PrismaticProcessor.from_pretrained(pretrained, trust_remote_code=False)


def skip_padding_positions(_module, args, kwargs):
    """Forward pre-hook that derives position ids from the attention mask, so padding takes no position.

    The collator pads inside the prompt, and OFT inserts image and proprioception tokens before calling
    the language model, so positions must be computed from the final mask.
    """
    mask = kwargs.get("attention_mask")
    if mask is not None and kwargs.get("position_ids") is None:
        kwargs["position_ids"] = (mask.long().cumsum(dim=-1) - 1).masked_fill(mask == 0, 0)
    return args, kwargs


class OpenVLA(nn.Module):
    """OpenVLA-OFT: the Prismatic VLA backbone, an L1 regression action head and a proprioception projector.

    Args:
        cfg: The merged experiment configuration.
        adapter_dir: A checkpoint directory to restore (serving); None builds the model for training.

    Raises:
        RuntimeError: If the pinned transformers-openvla-oft fork is not installed.
    """

    def __init__(self, cfg, adapter_dir=None):
        super().__init__()
        p = cfg["policy"]
        pretrained = require(p.get("pretrained"), "policy.pretrained")
        # policy.init: scratch builds the same architecture with random weights; vlm then copies the base
        # VLM (Prismatic, converted by methods.openvla.vlm_init) into it. Both train every weight (LoRA on a
        # model without robot pretraining would leave most of it untouched); policy.pretrained then
        # supplies only the config and processor.
        init = p.get("init", "pretrained")
        self.full = init in ("scratch", "vlm")
        configure(cfg)
        from peft import LoraConfig, PeftModel, get_peft_model
        from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
        from prismatic.models.action_heads import L1RegressionActionHead
        from prismatic.models.projectors import ProprioProjector

        self.cfg = cfg
        self.action_dim, self.state_dim = dimensions(cfg["data"].get("action_schema", SCHEMA))
        # Require OFT's transformers fork, whose Llama attention is bidirectional over the action tokens;
        # standard causal Llama would silently change the method.
        import inspect

        import transformers.models.llama.modeling_llama as llama
        source = inspect.getsource(llama.LlamaSdpaAttention.forward)
        if "last_row = causal_mask[:, :, -1, :].clone()" not in source or "is_causal=False" not in source:
            raise RuntimeError("Install the pinned transformers-openvla-oft fork (bash envs/setup.sh openvla DIR)")
        if self.full:
            from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
            config = OpenVLAConfig.from_pretrained(pretrained)
            config._attn_implementation = "sdpa"
            # Allocate the 7B model directly in bfloat16.
            default = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                base = OpenVLAForActionPrediction(config)
            finally:
                torch.set_default_dtype(default)
            base.to(torch.bfloat16)
            if init == "vlm" and not adapter_dir:  # A restored checkpoint already holds every weight.
                from robot_policy_suite.methods.vlm_init import load_vlm
                count = load_vlm(base, p["vlm"], trim_rows=())
                print(f"RPS VLM init: {count} Prismatic tensors from {p['vlm']}; the action head and proprio "
                      "projector keep their random init", flush=True)
        else:
            base = OpenVLAForActionPrediction.from_pretrained(
                pretrained, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, attn_implementation="sdpa",
            )
        base.vision_backbone.set_num_images_in_input(len(cfg["data"]["cameras"]))
        base.language_model.config.use_cache = False
        base.language_model.register_forward_pre_hook(skip_padding_positions, with_kwargs=True)
        if p.get("gradient_checkpointing", True):
            base.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.language_model.enable_input_require_grads()
        self.processor = load_processor(pretrained)
        if self.full:
            self.backbone = base
            if adapter_dir:
                self.load_full(adapter_dir)
        elif adapter_dir:
            self.backbone = PeftModel.from_pretrained(base, str(adapter_dir / "adapter"), is_trainable=True)
        else:
            self.backbone = get_peft_model(base, LoraConfig(
                r=p["lora_rank"], lora_alpha=min(p["lora_rank"], 16), lora_dropout=p["lora_dropout"],
                target_modules="all-linear", init_lora_weights="gaussian"))
        self.head = L1RegressionActionHead(input_dim=base.llm_dim, hidden_dim=base.llm_dim, action_dim=self.action_dim)
        self.projector = ProprioProjector(llm_dim=base.llm_dim, proprio_dim=self.state_dim)
        self.head.to(torch.bfloat16)
        self.projector.to(torch.bfloat16)
        if adapter_dir:
            self.load_heads(adapter_dir)

    def predict_actions(self, batch):
        """Predict a normalized action chunk from the hidden states at the action-token positions.

        Returns:
            torch.Tensor: `(B, horizon, action_dim)` actions.

        Raises:
            ValueError: If a sample's action-token count differs from horizon x action_dim.
        """
        from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
        output = self.backbone(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            pixel_values=batch["pixel_values"], labels=batch["labels"], output_hidden_states=True,
            proprio=batch["state"], proprio_projector=self.projector, use_film=False,
        )
        # As in OFT's fine-tuning script: drop as many positions as OFT inserted (vision patches plus one
        # proprioception token) and the last one, so that hidden states align with the labels shifted by one.
        vision = self.base_model().vision_backbone
        patches = vision.get_num_patches() * vision.get_num_images_in_input() + 1
        hidden = output.hidden_states[-1][:, patches:-1]
        ids = batch["labels"][:, 1:]
        mask = get_current_action_mask(ids) | get_next_actions_mask(ids)
        b = ids.shape[0]
        expected = self.cfg["policy"]["horizon"] * self.action_dim
        if not torch.all(mask.sum(1) == expected):
            raise ValueError("OFT action-token mask does not match horizon x action_dim")
        features = hidden[mask].reshape(b, expected, -1).to(torch.bfloat16)
        return self.head.predict_action(features)

    def forward(self, batch):
        """Return the L1 loss, averaged over the supervised action slots when `action_mask` is present."""
        actions = self.predict_actions(batch)
        error = (actions.float() - batch["action"].float()).abs()
        if "action_mask" not in batch:
            return error.mean()
        return (error * batch["action_mask"]).sum() / batch["action_mask"].sum().clamp_min(1)

    @torch.inference_mode()
    def predict(self, batch):
        """Return the first `policy.execution_horizon` normalized actions, `(B, T, D)`."""
        return self.predict_actions(batch)[:, :self.cfg["policy"]["execution_horizon"]]

    def base_model(self):
        """Return the underlying OpenVLA model, without the LoRA wrapper."""
        return self.backbone if self.full else self.backbone.get_base_model()

    def load_full(self, directory):
        """Load all backbone weights from `directory/model.safetensors`, strictly.

        Raises:
            ValueError: If any tensor is missing or unexpected.
        """
        from safetensors.torch import load_file
        missing, unexpected = self.backbone.load_state_dict(load_file(str(directory / "model.safetensors")), strict=False)
        if missing or unexpected:
            raise ValueError(f"Full-model checkpoint mismatch: {missing[:4]} {unexpected[:4]}")

    def save_modules(self, directory):
        """Save the backbone (all weights or the LoRA adapter) and heads.pt (action head and projector)."""
        if self.full:
            from safetensors.torch import save_model
            save_model(self.backbone, str(directory / "model.safetensors"))
        else:
            self.backbone.save_pretrained(directory / "adapter")
        torch.save(dict(head=self.head.state_dict(), projector=self.projector.state_dict()), directory / "heads.pt")

    def load_heads(self, directory):
        """Load the action head and proprioception projector from heads.pt."""
        state = torch.load(directory / "heads.pt", map_location="cpu", weights_only=True)
        self.head.load_state_dict(state["head"])
        self.projector.load_state_dict(state["projector"])

    def load_modules(self, directory):
        """Load the modules saved by `save_modules`."""
        if self.full:
            self.load_full(directory)
            self.load_heads(directory)
            return
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        state = load_file(str(directory / "adapter/adapter_model.safetensors"))
        set_peft_model_state_dict(self.backbone, state)
        self.load_heads(directory)


def encode_prompt(tokenizer, prompt, horizon, action_dim=20):
    """Encode an OpenVLA-OFT prompt followed by `horizon * action_dim` action tokens and a stop token.

    Every action position uses the same placeholder id: OFT zeroes the embeddings of all action tokens
    before its bidirectional decoder, so their identity carries no information.

    Returns:
        tuple[list[int], list[int]]: Token ids, and labels with the prompt masked out (-100).
    """
    query = f"In: What action should the robot take to {prompt.lower()}?\nOut: "
    prefix = tokenizer(query, add_special_tokens=True).input_ids
    # Use the same empty-token boundary as OFT's own inference; explicit ids avoid retokenizing action text.
    if prefix[-1] != EMPTY_TOKEN:
        prefix.append(EMPTY_TOKEN)
    action_ids = [ACTION_TOKEN] * (horizon * action_dim)
    ids = prefix + action_ids + [STOP_TOKEN]
    labels = [-100] * len(prefix) + action_ids + [STOP_TOKEN]
    return ids, labels


class Collator:
    """Collate raw samples into OpenVLA-OFT batches: prompt tokens, pixel values, normalized state and action.

    Args:
        cfg: The merged experiment configuration.
        normalizer: The run's normalization statistics, applied to state and action.
        processor: OpenVLA's PrismaticProcessor (tokenizer and image processor).
        train: Apply the configured image augmentation.
    """

    def __init__(self, cfg, normalizer, processor, train=False):
        self.cfg, self.normalizer, self.processor = cfg, normalizer, processor
        self.augmentation = None
        if train:
            from robot_policy_suite.training.augment import make_augmentation
            self.augmentation = make_augmentation(cfg["policy"], cfg["data"]["cameras"])

    def augment(self, samples):
        """Augment the uint8 views before the pretrained processor, one parameter set per batch as for ACT."""
        cameras = self.cfg["data"]["cameras"]
        views = torch.from_numpy(np.stack([[s["images"][c][-1] for c in cameras] for s in samples]))
        views = self.augmentation(views.permute(0, 1, 4, 2, 3).float() / 255)
        views = (views * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 1, 3, 4, 2).numpy()
        return [{**s, "images": {c: views[i, j][None] for j, c in enumerate(cameras)}} for i, s in enumerate(samples)]

    def __call__(self, samples):
        from PIL import Image
        if self.augmentation is not None:
            samples = self.augment(samples)
        horizon = self.cfg["policy"]["horizon"]
        action_dim, _ = dimensions(self.cfg["data"].get("action_schema", SCHEMA))
        tokens = [encode_prompt(self.processor.tokenizer, s["prompt"], horizon, action_dim) for s in samples]
        # OFT's language-embedding reshape requires equal prompt-token counts within a batch, so prompts
        # are padded right after the first token (BOS), before the action suffix, instead of on the right.
        width = max(len(ids) for ids, _ in tokens)
        pad = self.processor.tokenizer.pad_token_id
        if pad is None:
            raise ValueError("OFT tokenizer needs a pad_token_id")
        all_ids, labels, attention = [], [], []
        for ids, lab in tokens:
            n = width - len(ids)
            all_ids.append([ids[0]] + [pad] * n + ids[1:])
            labels.append([-100] * (n + 1) + lab[1:])
            attention.append([1] + [0] * n + [1] * (len(ids) - 1))
        pixels = []
        for sample in samples:
            views = [Image.fromarray(sample["images"][c][-1]) for c in self.cfg["data"]["cameras"]]
            frames = [self.processor.image_processor(image, return_tensors="pt")["pixel_values"][0]
                      for image in views]
            pixels.append(torch.cat(frames, dim=0))
        return dict(input_ids=torch.tensor(all_ids), labels=torch.tensor(labels),
                    attention_mask=torch.tensor(attention), pixel_values=torch.stack(pixels).to(torch.bfloat16),
                    state=torch.from_numpy(self.normalizer.transform(np.stack([s["state"] for s in samples]), "state")).to(torch.bfloat16),
                    action=torch.from_numpy(self.normalizer.transform(np.stack([s["action"] for s in samples]), "action")),
                    action_mask=torch.from_numpy(np.stack([s.get("action_mask", np.ones_like(s["action"])) for s in samples])))


def build_training(cfg, normalizer):
    """Return the OpenVLA-OFT module and its augmenting collator for the RPS training loop."""
    model = OpenVLA(cfg)
    return model, Collator(cfg, normalizer, model.processor, train=True)


def load_runtime(cfg, normalizer, checkpoint):
    """Return the OpenVLA-OFT module restored from an RPS training-loop checkpoint, and its collator.

    Checkpoints hold the LoRA adapter (or, for policy.init: scratch or vlm, all backbone weights) plus the
    action head and proprioception projector.
    """
    model = OpenVLA(cfg, adapter_dir=checkpoint)
    return model, Collator(cfg, normalizer, model.processor)
