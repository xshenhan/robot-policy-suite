"""Training entry point inside GR00T's processes: GR00T's own launcher with progress reporting,
checkpoint completion markers, and scratch or VLM initialization.

    torchrun ... --module robot_policy_suite.methods.groot.upstream_entry [--scratch | --vlm-init DIR] \\
        gr00t/experiment/launch_finetune.py <launcher arguments>

`methods/groot/launch.py` builds this command. The launcher then runs unchanged as `__main__`, apart from
these patches.

Patches to GR00T at the commit pinned in third_party/sources.json:
  - `gr00t.experiment.experiment.Gr00tTrainer` becomes a subclass that adds Hugging Face
    TrainerCallbacks: one writes rank zero's loss to metrics.jsonl and progress.json
    (training/progress.py); another marks each saved checkpoint complete (COMPLETED.json) once every rank
    has saved. With `resume_from_checkpoint=True`, training resumes from the newest complete checkpoint.
  - With `--scratch` (policy.init: scratch), `Gr00tN1d7Pipeline._create_model` re-initializes every
    parameter after the launcher's `AutoModel.from_pretrained(base_model_path)`, so the architecture,
    config overrides, dtypes, trainable flags and processor are exactly the base checkpoint's. While it
    builds the fresh model, `gr00t.model.modules.qwen3_backbone.Qwen3VLForConditionalGeneration` is a
    stand-in whose from_pretrained reads only the config, so no VLM weights load. GR00T's own
    `--skip-weight-loading` is not used: it builds the model from the launcher's default config
    (select_layer=12, 16 DiT layers), not the base checkpoint's (select_layer=16, 32 DiT layers).
  - With `--vlm-init DIR` (policy.init: vlm), the model is re-initialized as for `--scratch`, and the
    original Qwen3-VL weights in DIR are then loaded strictly into the backbone (`load_vlm`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import re
import json
import runpy
import sys
from pathlib import Path

from robot_policy_suite.training.checkpoints import COMPLETED, completed, mark_completed
from robot_policy_suite.training.progress import ProgressWriter

SCRATCH_SEED = 42  # Seed of the re-initialization, identical on every rank.


def checkpoint_path(output, step):
    """Return the directory of the Hugging Face Trainer checkpoint saved at `step`."""
    return Path(output) / f"checkpoint-{step}"


def checkpoint_files_exist(path, step, world_size, deepspeed):
    """Check that an unmarked checkpoint has every file a resume needs, all non-empty.

    Args:
        path: The `checkpoint-<step>` directory.
        step: The step in the directory name, which trainer_state.json must match.
        world_size: Number of ranks, which sets the RNG-state and DeepSpeed optimizer shard counts.
        deepspeed: Whether the run used DeepSpeed (sharded optimizer states) or plain weights.
    """
    def nonempty(file):
        return file.is_file() and file.stat().st_size > 0

    if json.loads((path / "trainer_state.json").read_text()).get("global_step") != step:
        return False
    rng_files = ["rng_state.pth"] if world_size == 1 else [f"rng_state_{rank}.pth" for rank in range(world_size)]
    if not all(nonempty(path / name) for name in (*rng_files, "scheduler.pt")):
        return False
    if deepspeed:
        tag = (path / "latest").read_text().strip()
        if tag != f"global_step{step}":
            return False
        shards = path / tag
        optimizers = list(shards.glob("*_optim_states.pt"))
        return (len(optimizers) == world_size and all(map(nonempty, optimizers))
                and nonempty(shards / "mp_rank_00_model_states.pt"))
    for weight, shard_index in (("model.safetensors", "model.safetensors.index.json"),
                                ("pytorch_model.bin", "pytorch_model.bin.index.json")):
        if nonempty(path / weight):
            return nonempty(path / "optimizer.pt")
        if nonempty(path / shard_index):
            shards = set(json.loads((path / shard_index).read_text())["weight_map"].values())
            return bool(shards) and all(nonempty(path / name) for name in shards) and nonempty(path / "optimizer.pt")
    return False


def resume_checkpoint(output, world_size, deepspeed, *, warn=True):
    """Return the newest checkpoint to resume from.

    A checkpoint qualifies if it has a completion marker or, failing that, every file a resume needs (with
    a warning when `warn` is set); unreadable checkpoints are skipped.

    Raises:
        ValueError: If no checkpoint qualifies.
    """
    paths = [(int(path.name.removeprefix("checkpoint-")), path)
             for path in Path(output).glob("checkpoint-*")
             if path.is_dir() and path.name.removeprefix("checkpoint-").isdigit()]
    for step, path in sorted(paths, reverse=True):
        try:
            marker = completed(path)
            if marker is None and not checkpoint_files_exist(path, step, world_size, deepspeed):
                continue
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        if marker is None and warn:
            print(f"Warning: Resuming GR00T from {path} without {COMPLETED}. "
                  "The required files exist, but the save was not marked complete.", flush=True)
        return str(path)
    raise ValueError(f"No resumable GR00T checkpoint in {output}. Restore a complete checkpoint or use a new output directory.")


def random_backbone_class(original):
    """Return a stand-in for `original` (Qwen3VLForConditionalGeneration) whose from_pretrained reads only
    the config and builds randomly initialized weights."""

    class RandomInitialization:
        @staticmethod
        def from_pretrained(name, *args, **kwargs):
            from transformers import AutoConfig
            model_kwargs = {key: kwargs.pop(key) for key in ("attn_implementation", "torch_dtype", "dtype")
                            if key in kwargs}
            config = AutoConfig.from_pretrained(name, *args, **kwargs)
            return original._from_config(config, **model_kwargs)

    return RandomInitialization


def copy_parameters(target, source):
    """Copy every parameter of `source` into the identically named parameter of `target`.

    Returns:
        int: The number of parameters copied.

    Raises:
        RuntimeError: If the parameter names or shapes differ.
    """
    import torch
    destination, fresh = dict(target.named_parameters()), dict(source.named_parameters())
    if destination.keys() != fresh.keys():
        raise RuntimeError("Scratch model parameters differ from the base architecture: "
                           f"{sorted(destination.keys() ^ fresh.keys())[:10]}")
    with torch.no_grad():
        for name, parameter in destination.items():
            if parameter.shape != fresh[name].shape:
                raise RuntimeError(f"Scratch parameter shape differs: {name}")
            parameter.copy_(fresh[name].to(device=parameter.device, dtype=parameter.dtype))
    return len(destination)


def randomize(model, transformers_loading_kwargs, seed=SCRATCH_SEED):
    """Re-initialize `model` in place from a freshly constructed model with the same config.

    Returns:
        int: The number of parameter tensors re-initialized.
    """
    import torch
    from gr00t.model.modules import qwen3_backbone
    original = qwen3_backbone.Qwen3VLForConditionalGeneration
    qwen3_backbone.Qwen3VLForConditionalGeneration = random_backbone_class(original)
    try:
        torch.manual_seed(seed)  # Identical initialization on every rank.
        fresh = type(model)(model.config, transformers_loading_kwargs=transformers_loading_kwargs)
    finally:
        qwen3_backbone.Qwen3VLForConditionalGeneration = original
    count = copy_parameters(model, fresh)
    del fresh
    return count


def safetensors_files(path):
    """Map every tensor name of a Hugging Face weights directory (sharded or single-file) to its file.

    Raises:
        FileNotFoundError: If the directory holds no safetensors weights.
    """
    path = Path(path)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        return {key: path / name for key, name in json.loads(index.read_text())["weight_map"].items()}
    single = path / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"VLM directory {path} has no model.safetensors or model.safetensors.index.json")
    from safetensors import safe_open
    with safe_open(str(single), "pt") as handle:
        return dict.fromkeys(handle.keys(), single)


def load_weights(module, files, dropped=lambda key: False):
    """Strictly copy checkpoint tensors into `module`, matching state-dict names.

    Tied tensors are copied once, from the first of their names present in the checkpoint.

    Args:
        module: The module to fill in place.
        files: Mapping from checkpoint tensor name to its safetensors file (see `safetensors_files`).
        dropped: Predicate for checkpoint tensors that are expected to have no place in `module`.

    Returns:
        tuple[list, list, list]: Names loaded, tied aliases filled through them, and checkpoint names
        skipped because they have no place in `module`.

    Raises:
        RuntimeError: On unexpected checkpoint tensors, missing module tensors or shape mismatches.
    """
    import torch
    from safetensors import safe_open
    state = module.state_dict(keep_vars=True)
    unexpected = sorted(key for key in files if key not in state and not dropped(key))
    if unexpected:
        raise RuntimeError(f"{len(unexpected)} VLM checkpoint tensors have no place in the backbone: {unexpected[:10]}")
    # Group tied tensors by identity.
    aliases = defaultdict(list)
    for name, tensor in state.items():
        aliases[id(tensor)].append(name)
    sources = {names[0]: [name for name in names if name in files] for names in aliases.values()}
    missing = sorted(name for name, present in sources.items() if not present)
    if missing:
        raise RuntimeError(f"{len(missing)} backbone tensors are not in the VLM checkpoint: {missing[:10]}")
    loaded, handles = [], {}
    with torch.no_grad():
        for present in sources.values():
            name = present[0]
            file = str(files[name])
            if file not in handles:
                handles[file] = safe_open(file, "pt")
            value, target = handles[file].get_tensor(name), state[name]
            if value.shape != target.shape:
                raise RuntimeError(f"VLM tensor {name} has shape {tuple(value.shape)}, "
                                   f"backbone expects {tuple(target.shape)}")
            target.copy_(value.to(device=target.device, dtype=target.dtype))
            loaded.append(name)
    tied = sorted(name for present in sources.values() for name in present[1:])
    return loaded, tied, sorted(key for key in files if key not in state)


def load_vlm(model, path):
    """Load the original VLM weights from `path` into GR00T's backbone (`policy.init: vlm`).

    Checkpoint tensors of LLM layers beyond `select_layer`, which GR00T drops, are skipped.

    Returns:
        tuple: As `load_weights`.

    Raises:
        RuntimeError: If the backbone's layer count differs from `config.select_layer`, or the load is
            not exact.
    """
    vlm = model.backbone.model  # Qwen3VLForConditionalGeneration, truncated to select_layer LLM layers.
    kept = len(vlm.model.language_model.layers)
    if kept != model.config.select_layer:
        raise RuntimeError(f"GR00T backbone keeps {kept} LLM layers, config.select_layer is {model.config.select_layer}")
    layer = re.compile(r"model\.language_model\.layers\.(\d+)\.")

    def truncated(key):
        match = layer.match(key)
        return match is not None and int(match.group(1)) >= kept

    return load_weights(vlm, safetensors_files(path), truncated)


def install_initialization(vlm=None):
    """Patch the pinned launcher's model creation: re-initialize every weight, then optionally load `vlm`.

    Args:
        vlm: The VLM weights directory for `policy.init: vlm`, or None for scratch.
    """
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline
    create = Gr00tN1d7Pipeline._create_model

    def create_initialized(self):
        model = create(self)
        count = randomize(model, self.transformers_loading_kwargs)
        if vlm is None:
            print(f"[RPS] scratch initialization: re-initialized {count} parameter tensors", flush=True)
            return model
        loaded, tied, dropped = load_vlm(model, vlm)
        from_vlm = {id(tensor) for name, tensor in model.backbone.model.state_dict(keep_vars=True).items()
                    if name in loaded}
        fresh = sum(id(parameter) not in from_vlm for parameter in model.parameters())
        print(f"[RPS] VLM initialization: loaded {len(loaded)} backbone tensors from {vlm} "
              f"(tied aliases {tied}, {len(dropped)} tensors of dropped LLM layers skipped); "
              f"{fresh} other parameter tensors keep the random initialization", flush=True)
        return model

    Gr00tN1d7Pipeline._create_model = create_initialized


def parse(argv=None):
    """Parse the entry point's options; GR00T's launcher and its own arguments follow them."""
    parser = argparse.ArgumentParser(description="GR00T's launcher with RPS progress reporting")
    parser.add_argument("--scratch", action="store_true", help="re-initialize every weight (policy.init: scratch)")
    parser.add_argument("--vlm-init", help="VLM weights directory for policy.init: vlm")
    parser.add_argument("launcher", help="gr00t/experiment/launch_finetune.py")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="the launcher's own arguments")
    return parser.parse_args(argv)


def main():
    """Install the patches described in the module docstring, then run GR00T's launcher as `__main__`."""
    args = parse()
    import gr00t.experiment.experiment as experiment
    from gr00t.utils.dist_utils import run_on_rank0
    from transformers import TrainerCallback

    class ProgressCallback(TrainerCallback):
        """Record rank zero's logged metrics with RPS's ProgressWriter."""

        def on_train_begin(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                self.writer = ProgressWriter(args.output_dir, args.per_device_train_batch_size
                                             * args.gradient_accumulation_steps * args.world_size)
                self.writer.begin(state.global_step, resume=state.global_step > 0)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if state.is_world_process_zero:
                self.writer.log(state.global_step, logs or {})

    class CompletionCallback(TrainerCallback):
        """Mark each saved checkpoint complete once every rank has finished saving it."""

        def __init__(self, accelerator):
            self.accelerator = accelerator

        def on_save(self, args, state, control, **kwargs):
            path = checkpoint_path(args.output_dir, state.global_step)
            # Every rank must have returned from GR00T's save before rank zero writes the marker.
            self.accelerator.wait_for_everyone()
            run_on_rank0(mark_completed, path, state.global_step, label="mark GR00T checkpoint complete")

    class ReportingTrainer(experiment.Gr00tTrainer):
        """GR00T's trainer with progress reporting, completion markers and checkpoint selection on resume."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.add_callback(ProgressCallback())

        def train(self, resume_from_checkpoint=None, **kwargs):
            if resume_from_checkpoint is True:
                # Choose the checkpoint here rather than letting the Trainer take the newest directory.
                resume_from_checkpoint = resume_checkpoint(self.args.output_dir, self.args.world_size,
                                                           self.is_deepspeed_enabled,
                                                           warn=self.is_world_process_zero())
            self.add_callback(CompletionCallback(self.accelerator))
            return super().train(resume_from_checkpoint=resume_from_checkpoint, **kwargs)

    experiment.Gr00tTrainer = ReportingTrainer
    if args.scratch or args.vlm_init:
        install_initialization(args.vlm_init)
    sys.argv = [args.launcher, *args.arguments]
    runpy.run_path(args.launcher, run_name="__main__")


if __name__ == "__main__":
    main()
