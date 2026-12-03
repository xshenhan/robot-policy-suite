"""PaliGemma weights for VLM initialization (`policy.init: vlm`) with the official OpenPI JAX trainer.

OpenPI trains π0/π0.5 "from the VLM" with `weight_loaders.PaliGemmaWeightLoader`: the SigLIP encoder,
its projector and the Gemma-2B language model take big_vision's `pt_224.npz`, while the action expert,
the action/state projections and the time MLPs keep their fresh initialization. OpenPI downloads that
file from a cloud storage bucket, which training machines without internet access cannot reach, so this
module rebuilds it from the Hugging Face PyTorch release (google/paligemma-3b-pt-224) by inverting
OpenPI's JAX -> PyTorch mapping (`examples/convert_jax_model_to_pytorch.py`, `slice_paligemma_state_dict`)
and loads it the same way.

    python -m robot_policy_suite.methods.pi.openpi_jax.paligemma HF_SNAPSHOT_DIR OUTPUT_DIR

The mapping needs only NumPy; the loader imports OpenPI and Flax when it runs.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np

NPZ_NAME = "pt_224.npz"
# OpenPI's embedder size (gemma.PALIGEMMA_VOCAB_SIZE). The Hugging Face release pads the table to 257216
# rows with randomly sampled embeddings for its extra tokens, which big_vision and OpenPI do not have.
VOCAB_SIZE = 257_152
# PaliGemma-3B head counts, used when the snapshot's config.json omits them.
VISION_HEADS, TEXT_HEADS, TEXT_KV_HEADS = 16, 8, 1
# Action-expert leaves (`attn_1`, `mlp_1`, `final_norm_1`, ...) and LoRA adapters are not part of the VLM
# and keep their fresh initialization.
FRESH = re.compile(r"PaliGemma/llm/(?:[^/]+/)*[A-Za-z]\w*?_[1-9][0-9]*(?:/.*)?|.*lora.*")


def canonical_key(key):
    """Normalize both transformers key layouts, `language_model.model.*` (<= 4.51) and
    `model.language_model.*`, to `language_model.*`."""
    key = key.removeprefix("model.")
    if key.startswith("language_model."):
        key = "language_model." + key.removeprefix("language_model.").removeprefix("model.")
    return key


def _layers(keys, prefix):
    """Count the layers `<prefix><i>.*` in `keys`, which must be numbered 0..n-1."""
    found = {int(m.group(1)) for k in keys if (m := re.fullmatch(re.escape(prefix) + r"(\d+)\..+", k))}
    if not found or found != set(range(len(found))):
        raise ValueError(f"Expected contiguous layers under {prefix}: {sorted(found)}")
    return len(found)


def hf_to_big_vision(tensors, vision_heads=VISION_HEADS, text_heads=TEXT_HEADS, text_kv_heads=TEXT_KV_HEADS,
                     vocab_size=None):
    """Map a Hugging Face PaliGemma state dict (name -> array) to big_vision's flat `params/...` tree.

    The result has exactly the keys and layouts of `pt_224.npz`: per-layer weights are stacked on a leading
    axis (OpenPI scans both towers), Flax kernels are [in, out] and Gemma attention is stored as einsum
    kernels. Every input tensor must be used; only the tied `lm_head` is skipped.

    Args:
        tensors: Mapping from Hugging Face tensor names to arrays.
        vision_heads, text_heads, text_kv_heads: Attention head counts of SigLIP and Gemma.
        vocab_size: Embedding rows to keep; defaults to `VOCAB_SIZE`.

    Returns:
        dict[str, np.ndarray]: Contiguous arrays keyed `params/...`.

    Raises:
        ValueError: On inconsistent shapes, non-contiguous layers or unmapped tensors.
    """
    raw = {canonical_key(k): k for k in tensors}
    if len(raw) != len(tensors):
        raise ValueError("Duplicate PaliGemma tensors after normalizing key layouts")
    used = set()

    def get(key):
        used.add(key)
        return np.asarray(tensors[raw[key]])

    vis, txt = "vision_tower.vision_model.", "language_model."
    out = {}

    def stack(name, prefix, count, suffix, fn=lambda a: a):
        out[name] = np.stack([fn(get(f"{prefix}{i}.{suffix}")) for i in range(count)])

    # SigLIP So400m/14 (OpenPI `siglip.Module`, scan=True: blocks live under Transformer/encoderblock).
    patch = get(vis + "embeddings.patch_embedding.weight")  # [out, in, kh, kw] -> Flax Conv [kh, kw, in, out]
    width = patch.shape[0]
    if width % vision_heads:
        raise ValueError(f"Vision width {width} is not divisible by {vision_heads} heads")
    head_dim = width // vision_heads
    out["img/embedding/kernel"] = patch.transpose(2, 3, 1, 0)
    out["img/embedding/bias"] = get(vis + "embeddings.patch_embedding.bias")
    out["img/pos_embedding"] = get(vis + "embeddings.position_embedding.weight")[None]
    blocks, block = vis + "encoder.layers.", "img/Transformer/encoderblock/"
    depth = _layers(raw, blocks)
    for flax_name, hf_name in (("LayerNorm_0", "layer_norm1"), ("LayerNorm_1", "layer_norm2")):
        stack(f"{block}{flax_name}/scale", blocks, depth, f"{hf_name}.weight")
        stack(f"{block}{flax_name}/bias", blocks, depth, f"{hf_name}.bias")
    for flax_name, hf_name in (("Dense_0", "fc1"), ("Dense_1", "fc2")):
        stack(f"{block}MlpBlock_0/{flax_name}/kernel", blocks, depth, f"mlp.{hf_name}.weight", np.transpose)
        stack(f"{block}MlpBlock_0/{flax_name}/bias", blocks, depth, f"mlp.{hf_name}.bias")
    attention = block + "MultiHeadDotProductAttention_0/"
    for flax_name, hf_name in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
        # Flax DenseGeneral: kernel [width, heads, head_dim], bias [heads, head_dim].
        stack(f"{attention}{flax_name}/kernel", blocks, depth, f"self_attn.{hf_name}.weight",
              lambda w: w.T.reshape(width, vision_heads, head_dim))
        stack(f"{attention}{flax_name}/bias", blocks, depth, f"self_attn.{hf_name}.bias",
              lambda b: b.reshape(vision_heads, head_dim))
    stack(f"{attention}out/kernel", blocks, depth, "self_attn.out_proj.weight",
          lambda w: w.T.reshape(vision_heads, head_dim, width))
    stack(f"{attention}out/bias", blocks, depth, "self_attn.out_proj.bias")
    out["img/Transformer/encoder_norm/scale"] = get(vis + "post_layernorm.weight")
    out["img/Transformer/encoder_norm/bias"] = get(vis + "post_layernorm.bias")
    out["img/head/kernel"] = get("multi_modal_projector.linear.weight").T
    out["img/head/bias"] = get("multi_modal_projector.linear.bias")

    # Gemma-2B (OpenPI `gemma.Module`, expert 0: names without the `_1` suffix, layers scanned).
    embedding = get(txt + "embed_tokens.weight")
    vocab_size = VOCAB_SIZE if vocab_size is None else vocab_size
    if embedding.shape[0] < vocab_size:
        raise ValueError(f"Embedding has {embedding.shape[0]} rows, expected at least {vocab_size}")
    out["llm/embedder/input_embedding"] = embedding[:vocab_size]
    model = embedding.shape[1]
    layers = txt + "layers."
    depth = _layers(raw, layers)
    kv_dim = get(f"{layers}0.self_attn.k_proj.weight").shape[0]
    if kv_dim % text_kv_heads:
        raise ValueError(f"k_proj rows {kv_dim} are not divisible by {text_kv_heads} kv heads")
    dim = kv_dim // text_kv_heads
    # einsum kernels: q [N, D, H], kv [2, K, D, H], attn_vec [N, H, D]; torch Linear weights are [out, in].
    stack("llm/layers/attn/q_einsum/w", layers, depth, "self_attn.q_proj.weight",
          lambda w: w.reshape(text_heads, dim, model).transpose(0, 2, 1))
    out["llm/layers/attn/kv_einsum/w"] = np.stack([np.stack([
        get(f"{layers}{i}.self_attn.{name}.weight").reshape(text_kv_heads, dim, model).transpose(0, 2, 1)
        for name in ("k_proj", "v_proj")]) for i in range(depth)])
    stack("llm/layers/attn/attn_vec_einsum/w", layers, depth, "self_attn.o_proj.weight",
          lambda w: w.T.reshape(text_heads, dim, model))
    out["llm/layers/mlp/gating_einsum"] = np.stack([np.stack([
        get(f"{layers}{i}.mlp.{name}.weight").T for name in ("gate_proj", "up_proj")]) for i in range(depth)])
    stack("llm/layers/mlp/linear", layers, depth, "mlp.down_proj.weight", np.transpose)
    stack("llm/layers/pre_attention_norm/scale", layers, depth, "input_layernorm.weight")
    stack("llm/layers/pre_ffw_norm/scale", layers, depth, "post_attention_layernorm.weight")
    out["llm/final_norm/scale"] = get(txt + "norm.weight")

    unused = set(raw) - used - {"lm_head.weight", "language_model.lm_head.weight"}
    if unused:
        raise ValueError(f"Unmapped PaliGemma tensors: {sorted(unused)[:8]} ({len(unused)} total)")
    return {f"params/{k}": np.ascontiguousarray(v) for k, v in out.items()}


def hf_heads(snapshot):
    """Read the head counts from a Hugging Face PaliGemma config.json, defaulting to PaliGemma-3B's.

    Raises:
        ValueError: If the snapshot is not a PaliGemma model.
    """
    config = json.loads((Path(snapshot) / "config.json").read_text())
    if config.get("model_type") != "paligemma":
        raise ValueError(f"{snapshot} is not a Hugging Face PaliGemma snapshot")
    vision, text = config.get("vision_config", {}), config.get("text_config", {})
    return dict(vision_heads=vision.get("num_attention_heads", VISION_HEADS),
                text_heads=text.get("num_attention_heads", TEXT_HEADS),
                text_kv_heads=text.get("num_key_value_heads", TEXT_KV_HEADS))


class _Safetensors(Mapping):
    """Lazy name -> array view over safetensors shards; a tensor is read when the mapping asks for it."""

    def __init__(self, snapshot):
        from safetensors import safe_open
        files = sorted(Path(snapshot).glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No safetensors shards in {snapshot}")
        self.shards = {k: h for h in (safe_open(str(f), framework="np") for f in files) for k in h.keys()}

    def __getitem__(self, key):
        return self.shards[key].get_tensor(key)

    def __iter__(self):
        return iter(self.shards)

    def __len__(self):
        return len(self.shards)


def convert_hf(snapshot):
    """Convert a Hugging Face PaliGemma snapshot directory to the flat `params/...` tree of `pt_224.npz`."""
    return hf_to_big_vision(_Safetensors(snapshot), **hf_heads(snapshot))


def save(flat, output):
    """Write a flat `params/...` tree as an uncompressed npz, published atomically."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    with open(partial, "wb") as f:  # A file object keeps np.savez from appending another ".npz".
        np.savez(f, **flat)
    os.replace(partial, output)
    return output


def resolve(path):
    """Resolve policy.vlm: a converted npz, a directory with pt_224.npz, or a Hugging Face PaliGemma snapshot.

    Raises:
        FileNotFoundError: If the path is none of these.
    """
    path = Path(path).expanduser()
    if path.is_file() and path.suffix == ".npz":
        return path
    if (path / NPZ_NAME).is_file():
        return path / NPZ_NAME
    if (path / "config.json").is_file() and any(path.glob("*.safetensors")):
        return path
    raise FileNotFoundError(f"policy.vlm needs {NPZ_NAME} or a Hugging Face PaliGemma snapshot: {path}")


def read(path):
    """Return the flat `params/...` tree of `policy.vlm`, as PaliGemmaWeightLoader reads `pt_224.npz`."""
    path = resolve(path)
    if path.is_dir():
        return convert_hf(path)
    with path.open("rb") as f:
        return dict(np.load(f, allow_pickle=False))


def check_coverage(loaded, reference):
    """Fail on any VLM leaf that would silently stay random or be dropped.

    OpenPI's `_merge_params` ignores loaded keys missing from the model and keeps the reference value for
    every model key the file lacks, so a name error would quietly train from random weights. Both trees are
    flat `PaliGemma/...` dicts whose leaves have `.shape`.

    Returns:
        dict: Counts of loaded leaves, freshly initialized PaliGemma leaves, and other fresh leaves.

    Raises:
        ValueError: On extra, misshaped or missing VLM leaves.
    """
    extra = sorted(set(loaded) - set(reference))
    if extra:
        raise ValueError(f"VLM weights not in the model: {extra[:8]} ({len(extra)} total)")
    wrong = [(k, tuple(v.shape), tuple(reference[k].shape)) for k, v in loaded.items()
             if tuple(v.shape) != tuple(reference[k].shape)]
    if wrong:
        raise ValueError(f"VLM weight shapes differ from the model (name, file, model): {wrong[:8]}")
    vlm = {k for k in reference if k.startswith("PaliGemma/")}
    missing = sorted(k for k in vlm - set(loaded) if not FRESH.fullmatch(k))
    if missing:
        raise ValueError(f"VLM leaves the file does not provide: {missing[:8]} ({len(missing)} total)")
    return dict(loaded=len(loaded), fresh_paligemma=len(vlm - set(loaded)), fresh_other=len(set(reference) - vlm))


@dataclasses.dataclass(frozen=True)
class PaliGemmaWeightLoader:
    """OpenPI's PaliGemmaWeightLoader, reading a local file (or Hugging Face snapshot) instead of the bucket.

    PaliGemma (SigLIP, projector, Gemma-2B) takes the VLM weights; every other parameter (action expert,
    action/state projections, time MLPs) keeps OpenPI's fresh initialization.
    """

    path: str

    def load(self, params):
        """Merge the VLM weights into OpenPI's freshly initialized `params` after checking coverage."""
        import flax.traverse_util
        from openpi.training import weight_loaders

        flat = read(self.path)
        loaded = {"PaliGemma": flax.traverse_util.unflatten_dict(flat, sep="/")["params"]}
        flat_loaded = flax.traverse_util.flatten_dict(loaded, sep="/")
        counts = check_coverage(flat_loaded, flax.traverse_util.flatten_dict(params, sep="/"))
        del flat_loaded
        print(f"VLM init from {self.path}: {counts['loaded']} PaliGemma leaves loaded; "
              f"{counts['fresh_paligemma']} action-expert and {counts['fresh_other']} other leaves keep "
              "their fresh initialization", flush=True)
        return weight_loaders._merge_params(loaded, params, missing_regex=".*")


def main():
    """Command-line entry point: write pt_224.npz and SOURCE.json (provenance) to the output directory."""
    parser = argparse.ArgumentParser(description="Convert Hugging Face PaliGemma weights to OpenPI's pt_224.npz")
    parser.add_argument("snapshot", help="Hugging Face google/paligemma-3b-pt-224 snapshot directory")
    parser.add_argument("output", help=f"Directory that receives {NPZ_NAME}")
    args = parser.parse_args()
    output = Path(args.output) / NPZ_NAME
    if output.exists():
        raise FileExistsError(output)
    flat = convert_hf(args.snapshot)
    save(flat, output)
    total = sum(v.size for v in flat.values())
    (output.parent / "SOURCE.json").write_text(json.dumps(dict(
        source=str(Path(args.snapshot).resolve()), converter="robot_policy_suite.methods.pi.openpi_jax.paligemma",
        leaves=len(flat), parameters=int(total)), indent=2) + "\n")
    print(f"Wrote {output}: {len(flat)} leaves, {total:,} parameters", flush=True)


if __name__ == "__main__":
    main()
