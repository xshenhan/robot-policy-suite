"""Training entry point inside WALL's or LingBot's processes: runs their own script with the patches below.

    torchrun ... -m robot_policy_suite.methods._wall_lingbot.upstream_entry --trainer wall|lingbot \\
        [--output RUN --global-batch-size N --log-interval K] [trainer options] SCRIPT [script arguments]

`methods/_wall_lingbot/launch.py` builds this command; SCRIPT then runs as `__main__`. With --output,
rank zero writes progress to metrics.jsonl and progress.json (training/progress.py); LingBot's statistics
pass omits it.

Patches to WALL (wall-x) at the commit pinned in third_party/sources.json:
  - `torchvision.io.VideoReader.__init__`: sets each PyAV video decoder to --video-decode-threads threads
    (default 1). WALL's loader opens a reader per sample in every worker of every rank, and PyAV's default
    thread count per decoder oversubscribes the CPUs.
  - With --vlm-init (policy.init: vlm): `VLAdapter.load_weights` checks that the base-VLM load filled
    exactly the policy's VLM tensors (`wall_vlm_loader`).
  - `FSDPTrainer.load_dataset`: when resuming, rank zero sets the progress timing baseline.
  - `FSDPTrainer.training_log`: rank zero also records the loss every --log-interval completed steps.
  - `FSDPTrainer.save_checkpoint`: after WALL's own save, rank zero writes COMPLETED.json into the
    checkpoint (training/checkpoints.py), which `rps train` requires before resuming from it, and then
    deletes older checkpoints: of those not at a multiple of --keep-checkpoint-every steps, only the
    --keep-last-checkpoints newest stay (train.keep_checkpoint_every / train.keep_last_checkpoints).
  - `FSDPTrainer._wrap_model`: when resuming a training checkpoint, first resizes the token embeddings to
    the checkpoint's rows with wall-x's private `checkpoint_io._EMBED_WEIGHT_KEYS` and
    `checkpoint_io._maybe_resize_token_embeddings_for_load`, as wall-x's own single-file load does.
    WALL checkpoints carry an embedding resized for WALL's added tokens, a freshly built model has the
    tokenizer's size, and FSDP2's full-state resume runs after wrapping, when it can no longer resize.

Patches to LingBot at the commit pinned in third_party/sources.json (the checkout also carries
patches/lingbot-full-state-resume.patch, applied by envs/checkout.py):
  - With --lerobot-version v2.1 (exports in LeRobot's v2.1 format, read by LeRobot 0.3.3 in the lingbot
    environment): `sys.modules["lerobot.utils.constants"]` is `lerobot.constants`, and
    `lingbotvla.data.vla_data.base_dataset.LEROBOT_DATASET_API` is "v2". LingBot imports the newer module
    path, which LeRobot 0.3.3 lacks, and must read v2.1 videos.
  - With --scratch (policy.init: scratch) or --vlm-init (policy.init: vlm):
    `lingbotvla.models.loader.CustomizedModelingLoader.load_model` builds VLA policies with
    `model_cls(config=...)` and random weights, as its pretrained path builds them; with --vlm-init it
    then loads the base VLM strictly. Without weights, LingBot calls
    `_from_config(attn_implementation="flash_attention_2")`, which transformers rejects for
    LingbotVlaV2Policy.
  - `lingbotvla.checkpoint.build_checkpointer`: loading a checkpoint sets the progress timing baseline.
  - `logging.Logger.info_rank0` (installed by `lingbotvla.utils.logging`): rank zero also records the loss
    of LingBot's "Step N/M, Epoch E, Loss L, ..." lines every --log-interval steps.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import re
import runpy
import shutil
import sys
from pathlib import Path

from robot_policy_suite.methods._wall_lingbot.launch import wall_checkpoints
from robot_policy_suite.training.checkpoints import mark_completed
from robot_policy_suite.training.progress import ProgressWriter


def limit_video_decoder_threads(threads):
    """Limit each PyAV video reader to `threads` decoder threads; idempotent.

    Many GPU ranks, each with several loader workers, decode videos at once.

    Raises:
        ValueError: If `threads` is not positive.
    """
    import functools

    from torchvision.io import VideoReader

    if getattr(VideoReader.__init__, "_rps_thread_limit", False):
        return
    if threads < 1:
        raise ValueError("--video-decode-threads must be positive")
    original = VideoReader.__init__

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if self.backend == "pyav":
            for stream in self.container.streams.video:
                stream.codec_context.thread_count = threads

    initialize._rps_thread_limit = True
    VideoReader.__init__ = initialize


def prune_checkpoints(save_path, every, keep_last):
    """Delete completed checkpoints except those at multiples of `every` steps and the `keep_last` newest others.

    None turns a rule off: with `every` None no step is protected; with `keep_last` None every checkpoint
    is kept.
    """
    if keep_last is None:
        return
    others = [(step, directory) for step, directory in wall_checkpoints(save_path) if every is None or step % every]
    for _, checkpoint in sorted(others)[:-keep_last]:
        print(f"[RPS] Remove checkpoint {checkpoint} (train.keep_last_checkpoints: {keep_last})", flush=True)
        shutil.rmtree(checkpoint)


def resize_embeddings_for_resume(model, checkpoint):
    """Resize the token embeddings to the checkpoint's rows before FSDP wraps the model.

    Mirrors wall-x's single-file load path; only the checkpoint's shapes are read.
    """
    import torch
    from safetensors import safe_open
    from wall_x.trainer.fsdp_trainer import checkpoint_io

    with safe_open(str(checkpoint / "model.safetensors"), "pt") as f:
        shapes = {
            key: f.get_slice(key).get_shape()
            for key in checkpoint_io._EMBED_WEIGHT_KEYS
            if key in f.keys()
        }
    checkpoint_io._maybe_resize_token_embeddings_for_load(
        model,
        {key: torch.empty(shape, device="meta") for key, shape in shapes.items()},
        log_fn=lambda message: print(f"[RPS] {message}", flush=True),
    )



def report_vlm_init(tensors, loaded, is_action, source, unexpected=(), misshaped=()):
    """Check that a base-VLM checkpoint filled exactly the policy's VLM tensors, and print a summary.

    Args:
        tensors: The policy's state dict (`keep_vars=True`); tied tensors appear under several names.
        loaded: Names of the tensors filled from the checkpoint.
        is_action: Predicate that is true for tensor names of action modules.
        source: The checkpoint path, for messages.
        unexpected: Checkpoint tensors with no matching policy tensor.
        misshaped: Checkpoint tensors whose shape differs from the policy's.

    Returns:
        tuple[int, int]: Numbers of distinct tensors loaded from the VLM and left at random initialization.

    Raises:
        RuntimeError: If any checkpoint tensor is unexpected, misshaped or lands in an action module, or
            any VLM tensor is missing from the checkpoint.
    """
    # Group tied tensors so that loading any one of their names covers all of them.
    groups = {}
    for name, tensor in tensors.items():
        groups.setdefault(id(tensor), []).append(name)
    covered = {name for names in groups.values() if loaded.intersection(names) for name in names}
    problems = []
    if unexpected:
        problems.append(f"{len(unexpected)} checkpoint tensors match no policy tensor: {sorted(unexpected)[:5]}")
    if misshaped:
        problems.append(f"{len(misshaped)} checkpoint tensors have another shape: {sorted(misshaped)[:5]}")
    overwritten = sorted(name for name in loaded if is_action(name))
    if overwritten:
        problems.append(f"{len(overwritten)} checkpoint tensors land in action modules: {overwritten[:5]}")
    missing = sorted(name for name in tensors if name not in covered and not is_action(name))
    if missing:
        problems.append(f"{len(missing)} VLM tensors are not in the checkpoint: {missing[:5]}")
    if problems:
        raise RuntimeError(f"policy.init vlm from {source}: " + "; ".join(problems))
    from_vlm, random = [], []
    for names in groups.values():
        (from_vlm if names[0] in covered else random).append(tensors[names[0]].numel())
    if os.environ.get("RANK", "0") == "0":
        print(f"[RPS] VLM init from {source}: {len(from_vlm)} tensors ({sum(from_vlm) / 1e6:.1f}M values) loaded "
              f"from the VLM, {len(random)} action tensors ({sum(random) / 1e6:.1f}M values) left at random init",
              flush=True)
    return len(from_vlm), len(random)


def vlm_checkpoint(path):
    """Yield `(name, tensor)` pairs of a Hugging Face safetensors weights directory, on the CPU.

    Raises:
        FileNotFoundError: If the directory holds no safetensors file.
    """
    from safetensors import safe_open
    root = Path(path)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        files = sorted(entry.name for entry in root.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No safetensors weights in {root}")
    for file in files:
        with safe_open(str(root / file), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                yield key, handle.get_tensor(key)


def load_lingbot_vlm(model, path):
    """Copy base-VLM weights into a LingBot policy's VLM; every other module keeps its random initialization.

    Checkpoint keys are mapped with LingBot's own weight loader; tensors outside the VLM submodule count
    as action modules.

    Raises:
        ValueError: If the policy was built on the meta device.
        RuntimeError: From `report_vlm_init` if the load is not exact.
    """
    import torch
    weight_loader = type(model).get_weight_loader()
    prefix = weight_loader.get_submodule_prefix(model, weight_loader.get_vlm_submodule(model)) + "."
    tensors = model.state_dict(keep_vars=True)
    if any(tensor.is_meta for tensor in tensors.values()):
        raise ValueError("policy.init vlm loads the VLM while building the policy; use train.init_device cuda or cpu")
    loaded, unexpected, misshaped = set(), [], []
    with torch.no_grad():
        for key, tensor in vlm_checkpoint(path):
            name = weight_loader.map_ckpt_key(key, load_vlm_only=True, post_training=False)
            if name is None:
                continue
            if name not in tensors:
                unexpected.append(name)
            elif tensors[name].shape != tensor.shape:
                misshaped.append(f"{name} {tuple(tensor.shape)} != {tuple(tensors[name].shape)}")
            else:
                tensors[name].copy_(tensor)
                loaded.add(name)
    return report_vlm_init(tensors, loaded, lambda name: not name.startswith(prefix), path, unexpected, misshaped)


def wall_vlm_loader(adapter_module, vlm):
    """Make WALL's base-VLM load strict for `policy.init: vlm`; idempotent.

    Wraps `VLAdapter.load_weights` so that `model.pretrained_path` must be `vlm` and the Qwen load inside
    it is checked by `report_vlm_init`; tensors whose names contain one of WALL's action learning-rate
    keywords count as action modules.

    Args:
        adapter_module: wall-x's `vla_model_adapter` module.
        vlm: The base VLM weights directory (`policy.vlm`).
    """
    cls = adapter_module.VLAdapter
    if getattr(cls.load_weights, "_rps_vlm", False):
        return
    original = cls.load_weights

    def load_weights(self, model, *args, **kwargs):
        if os.path.realpath(self.cfg.model.pretrained_path or "") != os.path.realpath(vlm):
            raise ValueError(f"model.pretrained_path {self.cfg.model.pretrained_path} is not policy.vlm {vlm}")
        keywords = tuple(self.default_action_lr_keywords)
        upstream = adapter_module.load_qwen_pretrain_weight
        loads = []

        def strict(model, path):
            model, result = upstream(model, path)
            tensors = model.state_dict(keep_vars=True)
            loads.append(report_vlm_init(tensors, set(tensors) - set(result.missing_keys),
                                         lambda name: any(word in name for word in keywords), path,
                                         result.unexpected_keys))
            return model, result

        # Swap the module-level loader only for the duration of this call.
        adapter_module.load_qwen_pretrain_weight = strict
        try:
            result = original(self, model, *args, **kwargs)
        finally:
            adapter_module.load_qwen_pretrain_weight = upstream
        if not loads:
            raise RuntimeError("WALL did not load model.pretrained_path for policy.init vlm")
        return result

    load_weights._rps_vlm = True
    cls.load_weights = load_weights


def lingbot_scratch_loader(loader_module, vlm=None):
    """Build LingBot VLA policies from config with random weights, as the pretrained path builds them.

    LingBot builds a VLA policy with `model_cls(config=...)` when it loads weights, but without weights it
    calls `model_cls._from_config(attn_implementation="flash_attention_2")`, which transformers rejects
    for LingbotVlaV2Policy. Scratch runs therefore take the pretrained path's constructor, keep the
    default weight initialization and tie embeddings the same way.

    Args:
        loader_module: LingBot's `lingbotvla.models.loader` module.
        vlm: For `policy.init: vlm`, the base VLM weights directory loaded into the new policy.
    """
    import torch
    cls = loader_module.CustomizedModelingLoader
    original = cls.load_model
    def load_model(self, init_kwargs, **kwargs):
        # Loads with weights, and models outside LingBot's VLA modules, keep LingBot's own path.
        if kwargs.get("weights_path") is not None or "vla" not in self.model_cls.__module__:
            return original(self, init_kwargs, **kwargs)
        with torch.device(kwargs.get("init_device", "cuda")):
            model = self.model_cls(config=init_kwargs["config"]).to(init_kwargs["torch_dtype"])
        if getattr(model.config, "tie_word_embeddings", True):
            try:
                model.get_output_embeddings()._parameters["weight"] = model.get_input_embeddings()._parameters["weight"]
            except Exception as error:  # noqa: BLE001 - LingBot also logs and continues here.
                print(f"[RPS] embeddings not tied: {error}", flush=True)
        if vlm:
            load_lingbot_vlm(model, vlm)
        else:
            print("[RPS] LingBot scratch: built the policy from config with random weights", flush=True)
        return model
    cls.load_model = load_model


def patch_lingbot(args, writer):
    """Apply the LingBot patches described in the module docstring.

    Args:
        args: Parsed command-line arguments (see `parse`).
        writer: Rank zero's ProgressWriter, or None.
    """
    if args.lerobot_version == "v2.1":
        # LeRobot 0.3.3 keeps `constants` at the package root.
        sys.modules.setdefault("lerobot.utils.constants", importlib.import_module("lerobot.constants"))
    from lingbotvla.data.vla_data import base_dataset
    if args.lerobot_version == "v2.1":
        # LingBot must read v2.1 exports through its LeRobot "v2" dataset API.
        base_dataset.LEROBOT_DATASET_API = "v2"
    if args.scratch or getattr(args, "vlm_init", None):
        from lingbotvla.models import loader as lingbot_loader
        lingbot_scratch_loader(lingbot_loader, getattr(args, "vlm_init", None))
    if writer:
        # Set the progress timing baseline whenever LingBot restores a checkpoint.
        from lingbotvla import checkpoint
        build = checkpoint.build_checkpointer
        def build_checkpointer(*args, **kwargs):
            base = build(*args, **kwargs)

            class ReportingCheckpointer(base):
                @classmethod
                def load(cls, path, state, *args, **kwargs):
                    result = super().load(path, state, *args, **kwargs)
                    writer.begin(int(state["extra_state"]["global_step"]))
                    return result

            return ReportingCheckpointer
        checkpoint.build_checkpointer = build_checkpointer

        from lingbotvla.utils import logging as lingbot_logging  # noqa: F401 - installs Logger.info_rank0
        # Parse the loss from LingBot's step log lines.
        original = logging.Logger.info_rank0
        def info(self, message, *a, **kwargs):
            result = original(self, message, *a, **kwargs)
            if isinstance(message, str):
                match = re.match(r"Step (\d+)/(\d+), Epoch \d+, Loss ([\d.eE+-]+),", message)
                if match and int(match[1]) % args.log_interval == 0:
                    writer.log(int(match[1]), {"loss": float(match[3])})
            return result
        logging.Logger.info_rank0 = info


def patch_wall(args, writer, rank):
    """Apply the WALL patches described in the module docstring.

    Args:
        args: Parsed command-line arguments (see `parse`).
        writer: Rank zero's ProgressWriter, or None.
        rank: Global rank of this process.
    """
    limit_video_decoder_threads(args.video_decode_threads)
    if getattr(args, "vlm_init", None):
        from wall_x.trainer.adapters import vla_model_adapter
        wall_vlm_loader(vla_model_adapter, args.vlm_init)
    from wall_x.trainer.fsdp_trainer.fsdp_trainer import FSDPTrainer
    if writer:
        load_dataset = FSDPTrainer.load_dataset
        def load_and_time(self):
            result = load_dataset(self)
            if self._resume_from_training_checkpoint():
                # load_dataset advances the saved zero-based step to the next update.
                writer.begin(self.global_step)
            return result
        FSDPTrainer.load_dataset = load_and_time
    original_log = FSDPTrainer.training_log
    def training_log(self, *a, **kwargs):
        result = original_log(self, *a, **kwargs)
        completed_steps = self.global_step + 1  # global_step is zero-based during the update.
        if writer and completed_steps % args.log_interval == 0:
            loss = a[4] if len(a) > 4 else kwargs["loss"]  # The fifth argument of training_log.
            writer.log(completed_steps, {"loss": float(loss.detach().item() if hasattr(loss, "detach") else loss)})
        return result
    FSDPTrainer.training_log = training_log
    original_save = FSDPTrainer.save_checkpoint
    def save_checkpoint(self, epoch, step=0):
        result = original_save(self, epoch, step)
        if rank == 0:
            # The directory wall-x just saved: <epoch>_<step>, or <epoch> when no step is given.
            checkpoint = Path(self.cfg.checkpoint.save_path) / (f"{epoch}_{step}" if step else str(epoch))
            # Use the saved trainer step, which also drives WALL's save and retention intervals.
            mark_completed(checkpoint, self.global_step)
            prune_checkpoints(checkpoint.parent, args.keep_checkpoint_every, args.keep_last_checkpoints)
        return result
    FSDPTrainer.save_checkpoint = save_checkpoint
    original_wrap = FSDPTrainer._wrap_model
    def wrap_model(self, model):
        if self._resume_from_training_checkpoint():
            resize_embeddings_for_resume(model, Path(self.cfg.checkpoint.resume_from))
        return original_wrap(self, model)
    FSDPTrainer._wrap_model = wrap_model


def parse(argv=None):
    """Parse the entry point's options; the trainer script and its own arguments follow them."""
    parser = argparse.ArgumentParser(description="WALL's or LingBot's training script with RPS's patches")
    parser.add_argument("--trainer", choices=("wall", "lingbot"), required=True)
    parser.add_argument("--output", type=Path, help="run directory for progress; omit to record none")
    parser.add_argument("--global-batch-size", type=int)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--video-decode-threads", type=int, default=1, help="WALL")
    parser.add_argument("--keep-checkpoint-every", type=int, help="WALL")
    parser.add_argument("--keep-last-checkpoints", type=int, help="WALL; without it every checkpoint stays")
    parser.add_argument("--lerobot-version", help="LingBot: the export's LeRobot codebase_version")
    parser.add_argument("--scratch", action="store_true", help="LingBot: random initial weights")
    parser.add_argument("--vlm-init", help="WALL/LingBot: base VLM weights directory (policy.init: vlm)")
    parser.add_argument("script", help="the trainer's script, relative to the working directory")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="the script's own arguments")
    args = parser.parse_args(argv)
    if args.keep_last_checkpoints is not None and args.keep_last_checkpoints < 1:
        parser.error("--keep-last-checkpoints must be positive")
    return args


def main():
    """Patch the selected trainer, then run its script as `__main__` with the remaining arguments."""
    args = parse()
    rank = int(os.environ.get("RANK", "0"))
    writer = ProgressWriter(args.output, args.global_batch_size) if args.output and rank == 0 else None
    if args.trainer == "lingbot":
        patch_lingbot(args, writer)
    else:
        patch_wall(args, writer, rank)
    sys.argv = [args.script, *args.arguments]
    runpy.run_path(args.script, run_name="__main__")


if __name__ == "__main__":
    main()
