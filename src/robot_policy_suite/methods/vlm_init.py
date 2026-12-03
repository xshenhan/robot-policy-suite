"""VLM initialization: start a policy from its base VLM's original weights (`policy.init: vlm`).

The VLM submodule (vision encoder, projector and language model) is copied from the Hugging Face
checkpoint in `policy.vlm`; every action module keeps its fresh initialization, and no robot-pretrained
policy weights are read. Loading is strict: every tensor of the VLM submodule must come from the
checkpoint, every checkpoint tensor must land somewhere, and shapes must match, so a naming change fails
loudly instead of training a half-random model.
"""
from __future__ import annotations

import json
from pathlib import Path

# Hugging Face PaliGemma checkpoints use the layout of transformers < 4.52, whereas the
# PaliGemmaForConditionalGeneration used by OpenPI's and LeRobot's π0/π0.5 nests the backbone under
# `model.`. Each pair maps a checkpoint key prefix to a module key prefix.
PALIGEMMA_RENAMES = (("language_model.model.", "model.language_model."), ("language_model.lm_head.", "lm_head."),
                     ("vision_tower.", "model.vision_tower."), ("multi_modal_projector.", "model.multi_modal_projector."))


def checkpoint_files(path):
    """List the safetensors files of a Hugging Face weights directory, sharded or single-file.

    Raises:
        FileNotFoundError: If the directory holds neither an index nor `model.safetensors`.
    """
    path = Path(path)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        return sorted({path / name for name in json.loads(index.read_text())["weight_map"].values()})
    single = path / "model.safetensors"
    if single.is_file():
        return [single]
    raise FileNotFoundError(f"No safetensors weights in {path}")


def renamed(key, renames):
    """Apply the first matching `(old_prefix, new_prefix)` pair of `renames` to `key`."""
    for old, new in renames:
        if key.startswith(old):
            return new + key[len(old):]
    return key


def load_vlm(module, path, renames=(), trim_rows=("model.language_model.embed_tokens.weight",)):
    """Copy a Hugging Face checkpoint into `module` in place, strictly.

    Each tensor is cast to the device and dtype of the module tensor it replaces.

    Args:
        module: The VLM submodule to fill.
        path: A Hugging Face weights directory (see `checkpoint_files`).
        renames: `(old_prefix, new_prefix)` pairs mapping checkpoint keys to module keys.
        trim_rows: Embeddings whose checkpoint may carry extra padding rows beyond the module's
            vocabulary (Hugging Face PaliGemma pads 257152 tokens to 257216); only those trailing rows
            may be dropped.

    Returns:
        int: The number of tensors copied.

    Raises:
        ValueError: If a shape differs, a checkpoint tensor has no place in the module, or a module
            tensor is missing from the checkpoint.
    """
    import torch
    from safetensors import safe_open
    targets = dict(module.named_parameters(remove_duplicate=False))
    targets.update(dict(module.named_buffers(remove_duplicate=False)))
    # Non-persistent buffers are not part of a checkpoint.
    persistent = set(module.state_dict().keys())
    targets = {k: v for k, v in targets.items() if k in persistent}
    filled, copied, unexpected = set(), 0, []
    with torch.no_grad():
        for file in checkpoint_files(path):
            with safe_open(str(file), "pt") as handle:
                for key in handle.keys():
                    name = renamed(key, renames)
                    target = targets.get(name)
                    if target is None:
                        unexpected.append(key)
                        continue
                    value = handle.get_tensor(key)
                    if name in trim_rows and value.shape[1:] == target.shape[1:] and value.shape[0] > target.shape[0]:
                        value = value[:target.shape[0]]
                    if value.shape != target.shape:
                        raise ValueError(f"{key} -> {name}: checkpoint shape {tuple(value.shape)}, "
                                         f"module shape {tuple(target.shape)}")
                    target.copy_(value.to(device=target.device, dtype=target.dtype))
                    filled.add(id(target))
                    copied += 1
    if unexpected:
        raise ValueError(f"{len(unexpected)} checkpoint tensors have no place in the module, e.g. {unexpected[:5]}")
    # Tied tensors (PaliGemma's lm_head is its embedding) count as filled through any of their names.
    missing = sorted(name for name, tensor in targets.items() if id(tensor) not in filled)
    if missing:
        raise ValueError(f"{len(missing)} module tensors were not in the checkpoint, e.g. {missing[:5]}")
    return copied


def load_paligemma(module, path):
    """Load original PaliGemma weights into a transformers PaliGemmaForConditionalGeneration.

    Returns:
        int: The number of tensors copied.
    """
    # The checkpoint stores lm_head only through the tied embedding; re-tie in case construction
    # separated them.
    module.tie_weights()
    count = load_vlm(module, path, PALIGEMMA_RENAMES)
    print(f"RPS VLM init: {count} PaliGemma tensors from {path}; action modules keep their random init", flush=True)
    return count
