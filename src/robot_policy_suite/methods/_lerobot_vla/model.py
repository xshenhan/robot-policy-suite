"""Model adapter for LeRobot's π0, π0.5 and SmolVLA on the RPS training loop.

Provides `build_training` and `load_runtime`. LeRobot (the `lerobot` package, installed only in the
policy environment) owns each model and its flow-matching loss. RPS owns the rest, as for ACT and
OpenVLA-OFT: the dataset, normalization with `normalize.json`, DDP, the learning-rate schedule and
checkpoints. The base model's own processor (prompt newline, π0.5 state tokens, tokenizer) runs in the
collator without its normalizer, so training and serving build identical batches.

Samples whose action chunk runs past the episode end (see `action_mask`) are left out of the loss.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from robot_policy_suite.data import xr1
from robot_policy_suite.data.actions import SCHEMA
from robot_policy_suite.methods._lerobot_vla import validate_model_paths

# Policy family -> (LeRobot module, policy class).
POLICIES = {"pi0": ("lerobot.policies.pi0.modeling_pi0", "PI0Policy"),
            "pi05": ("lerobot.policies.pi05.modeling_pi05", "PI05Policy"),
            "smolvla": ("lerobot.policies.smolvla.modeling_smolvla", "SmolVLAPolicy")}
CAMERA_KEYS = "observation.images.{}"
# Language inputs a batch carries; the processor's bookkeeping (task text, info) stays out.
TOKENS, MASK = "observation.language.tokens", "observation.language.attention_mask"
# torch.compile dynamic dimensions of the sampler's arguments. π0 and π0.5 always pad prompts to a fixed
# length. SmolVLA's padding comes from its config (`pad_language_to`: LeRobot's default pads to the
# longest prompt, smolvla_base to a fixed length), so the sampler's language tokens and mask (arguments
# 2 and 3) are marked dynamic and a new prompt length does not trigger recompilation.
PROMPT_DIMS = {"pi0": None, "pi05": None, "smolvla": {2: 1, 3: 1}}


# XR1's 60D state reserves seven joint slots per arm (0-6 and 8-14), then that arm's gripper (7, 15) and the
# waist (16) (data.xr1.states). These models see six joints and the gripper of each arm: MiBot's arms have
# six joints, so slots 6 and 14 stay zero. The list is fixed because it sets the model's state width.
XR1_STATE_SLOTS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 15]


def features(cameras, state_dim, action_dim, image_size):
    """Return LeRobot's input and output features for the task's cameras and state/action widths.

    Args:
        cameras: Camera names.
        state_dim, action_dim: State and action widths the model sees.
        image_size: `(height, width)` of the camera images, in pixels.

    Returns:
        tuple[dict, dict]: Input features (images and state) and output features (action).
    """
    from lerobot.configs.types import FeatureType, PolicyFeature
    result = {CAMERA_KEYS.format(name): PolicyFeature(FeatureType.VISUAL, (3, *image_size)) for name in cameras}
    result["observation.state"] = PolicyFeature(FeatureType.STATE, (state_dim,))
    return result, {"action": PolicyFeature(FeatureType.ACTION, (action_dim,))}


def checkpoint_key(key, family):
    """Map a base-checkpoint key to LeRobot's module names.

    π0 base checkpoints on the Hub use older module names; the other families already match LeRobot.
    """
    if family != "pi0":
        return key
    key = key if key.startswith("model.") else "model." + key
    return key.replace("model.time_mlp_in.", "model.action_time_mlp_in.").replace(
        "model.time_mlp_out.", "model.action_time_mlp_out.")


def widths(schema):
    """Return the `(action, state)` widths the model sees, like `data.actions.dimensions`.

    XR1 states are reduced to `XR1_STATE_SLOTS`.

    Raises:
        ValueError: For an unsupported action schema.
    """
    if schema == SCHEMA:
        return 20, 20
    if schema == xr1.SCHEMA:
        return xr1.ACTION_DIM, len(XR1_STATE_SLOTS)
    from robot_policy_suite.data import spaces
    if spaces.is_space(schema):
        return spaces.dimensions(schema)
    raise ValueError(f"Unsupported action schema {schema}")


def policy_config(cfg, load_vlm=False):
    """Return the base model's LeRobot config with task features, chunk size and policy.config overrides.

    Args:
        cfg: The merged experiment configuration.
        load_vlm: Let SmolVLA load its VLM's original weights while it is built (VLM initialization,
            training only).

    Raises:
        ValueError: If the base model is of another family, or the task's state or action is wider than
            the model supports.
    """
    import importlib

    family, p, data = cfg["policy"]["name"], cfg["policy"], cfg["data"]
    validate_model_paths(p)
    from lerobot.configs.policies import PreTrainedConfig
    importlib.import_module(POLICIES[family][0])  # Registers the config type and its processor steps.
    config = PreTrainedConfig.from_pretrained(str(p["pretrained"]), local_files_only=True)
    if config.type != family:
        raise ValueError(f"{p['pretrained']} is a {config.type} model, not {family}")
    action_dim, state_dim = widths(data["action_schema"])
    inputs, outputs = features(data["cameras"], state_dim, action_dim, data["image_size"])
    updates = dict(input_features=inputs, output_features=outputs, chunk_size=p["horizon"],
                   n_action_steps=p["horizon"], device="cpu")
    updates.update(p.get("config", {}))
    init = p.get("init", "pretrained")
    if family == "smolvla" and init == "vlm":
        updates.update(vlm_model_name=str(p["vlm"]), load_vlm_weights=load_vlm)
    elif family == "smolvla" and p.get("tokenizer"):
        updates["vlm_model_name"] = str(p["tokenizer"])
    if family == "smolvla" and init == "scratch":
        # smolvla_base sets load_vlm_weights, which would start a scratch run from SmolVLM2's weights.
        updates["load_vlm_weights"] = False
    for key, value in updates.items():
        setattr(config, key, value)
    for field, width in (("max_state_dim", state_dim), ("max_action_dim", action_dim)):
        limit = getattr(config, field)
        if width > limit:
            if family == "pi05" and field == "max_state_dim":
                raise ValueError(f"Task width {width} exceeds the π0.5 base processor's {field} ({limit}); "
                                 "use a compatible action space or choose a base model that supports this width.")
            raise ValueError(f"Task width {width} exceeds {family}'s {field} ({limit}); use a compatible "
                             f"action space or set policy.config.{field} to a width the model supports.")
    return config


def load_base(policy, family, path):
    """Load base weights into `policy`, restoring tied tensors that the safetensors file stores once.

    Hub base checkpoints may omit the policy's `model.` prefix (π0.5), and π0 uses older module names.

    Returns:
        list[str]: Policy tensors the checkpoint does not contain.

    Raises:
        ValueError: If the checkpoint has tensors the model does not.
    """
    from safetensors.torch import load_file

    def key(name):
        return checkpoint_key(name if name.startswith("model.") else "model." + name, family)

    # The safetensors header (an 8-byte little-endian length, then JSON) records tied aliases in its
    # metadata as alias -> stored name.
    with Path(path).open("rb") as stream:
        header = json.loads(stream.read(int.from_bytes(stream.read(8), "little")))
    weights = {key(k): v for k, v in load_file(str(path), device="cpu").items()}
    for alias, original in header.get("__metadata__", {}).items():
        if key(original) in weights:
            weights[key(alias)] = weights[key(original)]
    missing, unexpected = policy.load_state_dict(weights, strict=False)
    if unexpected:
        raise ValueError(f"Base weights at {path} do not match the {family} model: {unexpected[:8]}. "
                         "Set policy.pretrained to a matching checkpoint")
    return missing


class LerobotVLA(nn.Module):
    """A LeRobot π0, π0.5 or SmolVLA policy with RPS's masked loss, augmentation and checkpoint format.

    Args:
        cfg: The merged experiment configuration; `policy.name` selects the family.
        pretrained: Initialize weights according to `policy.init`; False when a checkpoint is loaded
            afterwards (serving).
    """

    def __init__(self, cfg, pretrained=True):
        super().__init__()
        import importlib
        family = cfg["policy"]["name"]
        module, name = POLICIES[family]
        cls = getattr(importlib.import_module(module), name)
        init = cfg["policy"].get("init", "pretrained")
        # Build on a real device (not meta) so that non-persistent rotary buffers are initialized.
        self.policy = cls(policy_config(cfg, load_vlm=True) if pretrained and init == "vlm" else policy_config(cfg))
        # policy.init: pretrained loads the base policy; vlm loads only the base VLM's original weights
        # (policy.vlm) and leaves every action module randomly initialized; scratch keeps the config,
        # processor and tokenizer with random weights.
        if pretrained and init == "pretrained":
            path = Path(cfg["policy"]["pretrained"]) / "model.safetensors"
            missing = load_base(self.policy, family, path)
            if missing and int(os.getenv("RANK", 0)) == 0:
                print(f"Pretrained checkpoint has missing tensors: {path}: {sorted(missing)}", flush=True)
        if pretrained and init == "vlm" and family in ("pi0", "pi05"):
            from robot_policy_suite.methods.vlm_init import load_paligemma
            load_paligemma(self.policy.model.paligemma_with_expert.paligemma, cfg["policy"]["vlm"])
        if family in ("pi0", "pi05"):
            # PaliGemma's lm_head shares the token embedding in every initialization mode.
            self.policy.model.paligemma_with_expert.paligemma.tie_weights()
        self.cameras, self.execution_horizon = cfg["data"]["cameras"], cfg["policy"]["execution_horizon"]
        self.family = family
        from robot_policy_suite.training.augment import make_augmentation
        self.augmentation = make_augmentation(cfg["policy"], self.cameras)

    def inputs(self, batch):
        """Map a collated batch to LeRobot's observation keys."""
        result = {"observation.state": batch["state"], TOKENS: batch["tokens"], MASK: batch["mask"]}
        for name in self.cameras:
            result[CAMERA_KEYS.format(name)] = batch["images"][name]
        return result

    @staticmethod
    def loss_denominator(batch):
        """Return the number of samples whose action chunk is complete."""
        return batch["complete"].sum()

    def forward(self, batch):
        """Return the flow-matching loss averaged over samples with complete action chunks."""
        if self.training and getattr(self, "augmentation", None) is not None:
            views = self.augmentation(torch.stack([batch["images"][c] for c in self.cameras], 1))
            batch = {**batch, "images": {c: views[:, i] for i, c in enumerate(self.cameras)}}
        inputs = self.inputs(batch)
        inputs["action"] = batch["action"]
        losses, _ = self.policy.forward(inputs, reduction="none")
        weight = batch["complete"].to(losses.dtype)
        # Weighting instead of dropping samples keeps the graph (and DDP) intact when a micro-batch holds
        # only episode tails.
        return (losses * weight).sum() / self.loss_denominator(batch).clamp_min(1)

    @torch.inference_mode()
    def predict(self, batch):
        """Return the first `policy.execution_horizon` normalized actions, `(B, T, D)` float32."""
        self.policy.reset()  # Clear LeRobot's queued actions so that a fresh chunk is sampled.
        return self.policy.predict_action_chunk(self.inputs(batch))[:, :self.execution_horizon].float()

    def compile_for_serving(self, mode):
        """Compile the sampler (prefix pass and every denoising step) like LeRobot's `compile_model`,
        but without its switch to TF32 matmuls."""
        from robot_policy_suite.serve.acceleration import compile_method
        compile_method(self.policy.model, "sample_actions", mode, dynamic=PROMPT_DIMS[self.family])

    def save_modules(self, directory):
        """Save the LeRobot policy to `directory/model.safetensors`."""
        from safetensors.torch import save_model
        save_model(self.policy, str(Path(directory) / "model.safetensors"))

    def load_modules(self, directory):
        """Load the policy saved by `save_modules`."""
        from safetensors.torch import load_model
        load_model(self.policy, str(Path(directory) / "model.safetensors"), device="cpu")


class Collator:
    """Collate raw RPS samples into normalized tensors plus the base processor's language tokens.

    Args:
        cfg: The merged experiment configuration.
        normalizer: The run's normalization statistics, applied to state and action.
    """

    def __init__(self, cfg, normalizer):
        from lerobot.policies.factory import make_pre_post_processors
        self.normalizer, self.cameras = normalizer, cfg["data"]["cameras"]
        self.schema = cfg["data"]["action_schema"]
        overrides = {"device_processor": {"device": "cpu"}}
        if cfg["policy"].get("tokenizer"):
            overrides["tokenizer_processor"] = {"tokenizer_name": str(cfg["policy"]["tokenizer"])}
        preprocess, _ = make_pre_post_processors(policy_config(cfg), str(cfg["policy"]["pretrained"]),
                                                 preprocessor_overrides=overrides, local_file_only=True)
        # RPS normalizes, and the training loop moves batches to the device.
        preprocess.steps = [s for s in preprocess.steps
                            if type(s).__name__ not in ("NormalizerProcessorStep", "DeviceProcessorStep")]
        self.preprocess = preprocess

    def state(self, samples):
        """Return the normalized states, reduced to `XR1_STATE_SLOTS` for XR1 data."""
        state = self.normalizer.transform(np.stack([s["state"] for s in samples]), "state")
        return state[:, XR1_STATE_SLOTS] if self.schema == xr1.SCHEMA else state

    def __call__(self, samples):
        """Collate samples; images use each camera's latest frame as `(B, 3, H, W)` floats in [0, 1].

        `complete` is 1 for a sample whose whole action chunk lies within the episode, else 0.
        """
        state = torch.from_numpy(np.ascontiguousarray(self.state(samples), np.float32))
        images = {c: torch.from_numpy(np.stack([s["images"][c][-1] for s in samples])).permute(0, 3, 1, 2)
                  .contiguous().float().div(255.0) for c in self.cameras}
        processed = self.preprocess({"observation.state": state, "task": [str(s["prompt"]) for s in samples],
                                     **{CAMERA_KEYS.format(c): v for c, v in images.items()}})
        action = self.normalizer.transform(np.stack([s["action"] for s in samples]), "action")
        mask = np.stack([s.get("action_mask", np.ones_like(s["action"])) for s in samples]).astype(np.float32)
        return dict(state=processed["observation.state"], images=images, tokens=processed[TOKENS],
                    mask=processed[MASK], action=torch.from_numpy(np.ascontiguousarray(action, np.float32)),
                    action_mask=torch.from_numpy(mask), complete=torch.from_numpy(mask.reshape(len(samples), -1)
                                                                             .min(1).astype(np.float32)))


def build_training(cfg, normalizer):
    """Return the LeRobot policy module and its collator for the RPS training loop."""
    return LerobotVLA(cfg), Collator(cfg, normalizer)


def load_runtime(cfg, normalizer, checkpoint):
    """Return the policy restored from an RPS training-loop checkpoint, and its collator."""
    model = LerobotVLA(cfg, pretrained=False)
    model.load_modules(checkpoint)
    return model, Collator(cfg, normalizer)
