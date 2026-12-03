"""Convert a LingBot training checkpoint (torch.distributed.checkpoint, DCP) to FP32 Hugging Face
safetensors on the CPU, without a process group, for `rps serve` (methods/lingbot/runtime.py).

    python -m robot_policy_suite.methods.lingbot.export --checkpoint CHECKPOINT --assets MODEL_ASSETS --output HF_DIR

Private upstream APIs used (torch as pinned in envs/lingbot.txt; the DCP is written by LingBot at the
commit pinned in third_party/sources.json):
  - `torch.distributed.checkpoint.state_dict_loader._load_state_dict(..., no_dist=True)` and
    `default_planner._EmptyStateDictLoadPlanner`. The public loaders need either a process group or a
    state dict of the right shapes to load into; this reads every tensor the DCP holds into an empty
    state dict in a single CPU process.
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

# Written last into the export directory; its presence means the export is complete.
EXPORT_MARKER = "EXPORT_COMPLETE.json"
SHARD_SIZE = 5_000_000_000  # Maximum bytes per safetensors shard.
# model_assets holds configs and tokenizers; any weight files in it are skipped so that the export holds
# exactly one copy of the weights.
_WEIGHT_FILES = (
    "*.safetensors", "*.safetensors.index.json",
    "pytorch_model*.bin", "pytorch_model*.bin.index.json", EXPORT_MARKER,
)


def export(checkpoint, assets, output):
    """Export a LingBot DCP checkpoint as a Hugging Face model directory.

    The export is assembled in a temporary sibling directory and renamed into place, so an interrupted
    export never leaves a partial `output`. An existing complete export is left untouched.

    Args:
        checkpoint: The checkpoint root, or its `model/` DCP directory.
        assets: The saved `model_assets` directory (configs and tokenizers), copied into the export.
        output: The Hugging Face directory to create.

    Raises:
        NotADirectoryError: If `assets` is not a directory.
        ValueError: If the DCP holds no model tensors.
        TypeError: If a tensor is not dense and real.
    """
    checkpoint, assets, output = map(Path, (checkpoint, assets, output))
    model_dir = checkpoint / "model" if (checkpoint / "model").is_dir() else checkpoint
    model_dir = model_dir.resolve()
    assets = assets.resolve()
    if not assets.is_dir():
        raise NotADirectoryError(f"Set --assets to a saved model_assets directory; got {assets}")
    if (output / EXPORT_MARKER).is_file():
        return

    import torch
    from safetensors.torch import save_file
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.default_planner import _EmptyStateDictLoadPlanner
    from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

    print(f"Loading DCP model from {model_dir}", flush=True)
    state = {}
    with torch.device("cpu"):
        _load_state_dict(state, storage_reader=FileSystemReader(str(model_dir)),
                         planner=_EmptyStateDictLoadPlanner(), no_dist=True)
    weights = state.get("state", state)["model"]
    if not weights:
        raise ValueError("DCP contains no model tensors")
    shards, shard, size = [], [], 0
    total = 0
    for name, tensor in weights.items():
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.is_quantized or tensor.is_complex()):
            raise TypeError(f"Unsupported model tensor: {name}; expected a dense real tensor")
        # Every tensor, integer buffers included, is saved as FP32 (4 bytes per element), matching
        # LingBot's save_model_weights(save_dtype=torch.float32).
        nbytes = tensor.numel() * 4
        if shard and size + nbytes > SHARD_SIZE:
            shards.append(shard)
            shard, size = [], 0
        shard.append(name)
        size += nbytes
        total += nbytes
    if shard:
        shards.append(shard)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp.", dir=output.parent))
    try:
        shutil.copytree(assets, temporary, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*_WEIGHT_FILES))
        weight_map = {}
        for index, names in enumerate(shards, 1):
            filename = ("model.safetensors" if len(shards) == 1 else
                        f"model-{index:05d}-of-{len(shards):05d}.safetensors")
            # Convert one shard at a time and release the source tensors as they are copied. Separate
            # storage also lets safetensors save tied weights and views.
            tensors = {name: weights.pop(name).detach().to(device="cpu", dtype=torch.float32, copy=True)
                       .contiguous() for name in names}
            save_file(tensors, str(temporary / filename), metadata={"format": "pt"})
            del tensors
            weight_map.update({name: filename for name in names})
            print(f"Saved shard {index}/{len(shards)}", flush=True)
        if len(shards) > 1:
            (temporary / "model.safetensors.index.json").write_text(json.dumps(
                {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
        (temporary / EXPORT_MARKER).write_text("{}")
        temporary.rename(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    print(f"HF export complete: {output}", flush=True)


def main():
    """Command-line entry point; see the module docstring for usage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint root or its model DCP directory")
    parser.add_argument("--assets", required=True, help="Saved model_assets directory")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.assets, args.output)


if __name__ == "__main__":
    main()
