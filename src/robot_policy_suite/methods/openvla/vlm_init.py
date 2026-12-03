"""Convert OpenVLA's base VLM (a Prismatic checkpoint) to weights for VLM initialization (`policy.init: vlm`).

OpenVLA was trained from the Prismatic VLM `prism-dinosiglip-224px+7b`: DINOv2 ViT-L/14 (with registers)
and SigLIP SO400M/14 at 224 px, a fused GELU MLP projector and Llama-2-7B. This tool writes those weights
under the parameter names of the Hugging Face `OpenVLAForActionPrediction` built from the config of
`policy.pretrained`, so that `vlm_init.load_vlm` copies them strictly; no robot-pretrained OpenVLA weight
is read.

    python -m robot_policy_suite.methods.openvla.vlm_init --prismatic PRISM_DIR --openvla OPENVLA_7B_DIR \\
        --dinov2 DINOV2.safetensors --siglip SIGLIP.safetensors --output OUT_DIR

Prismatic checkpoints keep only the modules they trained (projector and LLM); the frozen vision encoders
then come from the same timm weights Prismatic loaded (`--dinov2`, `--siglip`; timm resamples the
position embeddings to 224 px exactly as Prismatic did). A checkpoint that does carry `vision_backbone`
is used as is.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

# Prismatic's projector Sequential (Linear, GELU, Linear, GELU, Linear) -> OpenVLA's named layers.
PROJECTOR = {"projector.0.": "fc1.", "projector.2.": "fc2.", "projector.4.": "fc3."}
# OpenVLA's prefixes for the DINOv2 and SigLIP featurizers.
DINO, SIGLIP = "vision_backbone.featurizer.", "vision_backbone.fused_featurizer."


def hf_vision_name(key):
    """Rename timm's LayerScale `gamma` to OpenVLA's patched `scale_factor`.

    Hugging Face transformers rewrites parameters named `gamma` when loading, so OpenVLA renames them.
    """
    return key[:-len(".gamma")] + ".scale_factor" if key.endswith(".gamma") else key


def convert(model, dino, siglip):
    """Rename Prismatic module state dicts to OpenVLA's Hugging Face parameter names.

    Args:
        model: Prismatic's per-module state dicts (`projector`, `llm_backbone`).
        dino, siglip: timm featurizer state dicts for DINOv2 and SigLIP.

    Returns:
        dict: Tensors keyed by OpenVLA parameter name.

    Raises:
        ValueError: On a projector or LLM tensor with an unexpected name.
    """
    out = {}
    for key, value in model["projector"].items():
        prefix = next((p for p in PROJECTOR if key.startswith(p)), None)
        if prefix is None:
            raise ValueError(f"Unexpected Prismatic projector tensor {key}")
        out["projector." + PROJECTOR[prefix] + key[len(prefix):]] = value
    for key, value in model["llm_backbone"].items():
        if not key.startswith("llm."):
            raise ValueError(f"Unexpected Prismatic LLM tensor {key}")
        out["language_model." + key[len("llm."):]] = value
    for prefix, state in ((DINO, dino), (SIGLIP, siglip)):
        for key, value in state.items():
            out[prefix + hf_vision_name(key)] = value
    return out


def vision_states(model, dinov2, siglip, timm_ids, image_size):
    """Return the DINOv2 and SigLIP state dicts and their source ("checkpoint" or "timm").

    The checkpoint's own vision encoders are used when present; otherwise timm's pretrained featurizers
    are built as Prismatic built them, from the given weight files.

    Raises:
        ValueError: If the checkpoint has no vision encoders and a weight file is missing.
    """
    if "vision_backbone" in model:
        vision = model["vision_backbone"]
        pick = lambda name: {k[len(name) + 1:]: v for k, v in vision.items() if k.startswith(name + ".")}  # noqa: E731
        return pick("dino_featurizer"), pick("siglip_featurizer"), "checkpoint"
    import timm
    states = []
    for model_id, path in zip(timm_ids, (dinov2, siglip)):
        if path is None:
            raise ValueError("The Prismatic checkpoint has no vision_backbone; pass --dinov2 and --siglip")
        featurizer = timm.create_model(model_id, pretrained=True, num_classes=0, img_size=image_size,
                                       pretrained_cfg_overlay=dict(file=str(path)))
        states.append(featurizer.state_dict())
    return states[0], states[1], "timm"


def expected_tensors(openvla_dir):
    """Return the OpenVLA config and `{name: shape}` layout of its state dict, without allocating weights."""
    import os
    # OFT reads its action constants at import time; they size no VLM tensor, so placeholder values
    # suffice here (for training, methods/openvla/model.configure sets them).
    for key, value in (("ACTION_DIM", 20), ("STATE_DIM", 20), ("ACTION_HORIZON", 30)):
        os.environ.setdefault(f"RPS_{key}", str(value))
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from accelerate import init_empty_weights
    config = OpenVLAConfig.from_pretrained(openvla_dir)
    # Put only parameters on the meta device: timm calls .item() on ordinary tensors while building its ViTs.
    with init_empty_weights():
        module = OpenVLAForActionPrediction(config)
    return config, {k: tuple(v.shape) for k, v in module.state_dict().items()}


def check(converted, expected):
    """Raise ValueError unless `converted` has exactly the names and shapes in `expected`."""
    missing = sorted(set(expected) - set(converted))
    unexpected = sorted(set(converted) - set(expected))
    wrong = [(k, tuple(converted[k].shape), expected[k]) for k in sorted(set(converted) & set(expected))
             if tuple(converted[k].shape) != expected[k]]
    if missing or unexpected or wrong:
        raise ValueError(f"OpenVLA layout mismatch: {len(missing)} missing {missing[:4]}, {len(unexpected)} "
                         f"unexpected {unexpected[:4]}, {len(wrong)} mis-shaped {wrong[:4]}")


def save_sharded(tensors, output, shard_bytes=5 << 30):
    """Save `tensors` to `output` as Hugging Face sharded safetensors with an index.

    Shards are named model-0000x-of-0000n.safetensors and hold at most `shard_bytes` each (5 GiB by
    default) unless a single tensor is larger.
    """
    from safetensors.torch import save_file
    shards, current, size = [], {}, 0
    for key in sorted(tensors):
        tensor = tensors[key].contiguous()
        nbytes = tensor.numel() * tensor.element_size()
        if current and size + nbytes > shard_bytes:
            shards.append(current)
            current, size = {}, 0
        current[key], size = tensor, size + nbytes
    shards.append(current)
    weight_map, total = {}, 0
    for i, shard in enumerate(shards, 1):
        name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, str(output / name), metadata={"format": "pt"})
        for key, tensor in shard.items():
            weight_map[key] = name
            total += tensor.numel() * tensor.element_size()
    (output / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))


def sha256(path, chunk=1 << 24):
    """Return the hex SHA-256 of a file, read in 16 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    """Command-line entry point; writes bfloat16 weights and RPS_OPENVLA_VLM.json (provenance) to --output."""
    import torch
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prismatic", required=True, help="Prismatic run directory (config.json, checkpoints/)")
    parser.add_argument("--openvla", required=True, help="An OpenVLA HF directory supplying config and layout")
    parser.add_argument("--dinov2", help="timm vit_large_patch14_reg4_dinov2.lvd142m weights file")
    parser.add_argument("--siglip", help="timm vit_so400m_patch14_siglip_224 weights file")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    prismatic, output = Path(args.prismatic), Path(args.output)
    checkpoint = prismatic / "checkpoints/latest-checkpoint.pt"
    config, expected = expected_tensors(args.openvla)
    run = json.loads((prismatic / "config.json").read_text())
    if run["model"]["vision_backbone_id"] != "dinosiglip-vit-so-224px" or run["model"]["llm_backbone_id"] != "llama2-7b-pure":
        raise ValueError(f"Expected prism-dinosiglip-224px+7b, got {run['model']['model_id']}")
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    dino, siglip, source = vision_states(model, args.dinov2, args.siglip, config.timm_model_ids, config.image_sizes[0])
    converted = {k: v.to(torch.bfloat16) for k, v in convert(model, dino, siglip).items()}
    check(converted, expected)
    output.mkdir(parents=True, exist_ok=True)
    save_sharded(converted, output)
    provenance = dict(prismatic=str(checkpoint), prismatic_sha256=sha256(checkpoint), vision_source=source,
                      dinov2=args.dinov2, siglip=args.siglip, openvla_layout=str(args.openvla),
                      tensors=len(converted), dtype="bfloat16")
    (output / "RPS_OPENVLA_VLM.json").write_text(json.dumps(provenance, indent=1))
    print(f"Wrote {len(converted)} tensors ({source} vision encoders) to {output}")


if __name__ == "__main__":
    main()
