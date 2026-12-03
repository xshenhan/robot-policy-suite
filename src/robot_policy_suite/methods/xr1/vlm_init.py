"""VLM initialization for XR1 (`policy.init: vlm`): its Qwen3-VL starts from the original Qwen3-VL weights.

XR1 builds its whole model from configuration, and its runner loads `model.params.pretrained` strictly
in XR1's own `model_states.pt` layout (every tensor), so it cannot start from VLM-only weights.
`VlmInitRunner` is XR1's `BaseRunner` with one more step: after XR1 builds and randomly initializes the
model, it copies the Hugging Face checkpoint in `model.params.vlm` into the Qwen3-VL vision encoder
(with its merger and DeepStack mergers) and language model of `xr1.vlm`
(`robot_policy_suite.methods.vlm_init.load_vlm`, strict). XR1's action modules keep their fresh
initialization: the action and score token embeddings XR1 adds inside Qwen3-VL and every module
outside it (DiT, projectors, timestep embedder, sink). No XR1 checkpoint is read.

`native.xr1_overrides` selects the runner through XR1's registry, which builds dotted class paths:

    model.type=robot_policy_suite.methods.xr1.vlm_init.VlmInitRunner model.params.pretrained=null
    ++model.params.vlm='<Hugging Face Qwen3-VL weights directory>'

The runner runs inside XR1's environment with RPS's `src` on PYTHONPATH; the helpers below do not
import XR1.
"""
from __future__ import annotations

from pathlib import Path

# Dotted path of the runner class for XR1's `model.type` override.
RUNNER = f"{__name__}.VlmInitRunner"
# Submodules of XR1's `xr1.vlm` (mibot's Qwen3VLForConditionalGeneration) that the Hugging Face
# checkpoint fills, under the checkpoint's own names. Qwen3-VL-4B ties lm_head to the token embedding.
VLM_PARTS = ("model.visual", "model.language_model", "lm_head")
# XR1's additions inside `xr1.vlm`: embeddings of its action and score tokens (randomly initialized).
ACTION_PARTS = ("model.action_embed", "model.score_embed")
# Config fields that record where and how a model was loaded, not its architecture.
CONFIG_IGNORED = {"_name_or_path", "_commit_hash", "transformers_version", "dtype", "torch_dtype",
                  "_attn_implementation_autoset"}


def part(name, parts):
    """Return the entry of `parts` that owns the dotted tensor name, or None."""
    return next((p for p in parts if name == p or name.startswith(p + ".")), None)


def unclassified(names):
    """Return the sorted tensor names of `xr1.vlm` that are neither Qwen3-VL nor a known XR1 action module."""
    return sorted(n for n in names if part(n, VLM_PARTS) is None and part(n, ACTION_PARTS) is None)


def config_mismatches(model, checkpoint, prefix=""):
    """List the architecture fields where XR1's Qwen3-VL config differs from the checkpoint's.

    Args:
        model: XR1's Qwen3-VL config as a dict.
        checkpoint: The checkpoint's config as a dict.
        prefix: Dotted prefix for nested fields.

    Returns:
        list[str]: One readable line per differing field; loading metadata (`CONFIG_IGNORED`) is skipped.
    """
    differences = []
    for key in sorted(set(model) | set(checkpoint)):
        if key in CONFIG_IGNORED:
            continue
        mine, theirs = model.get(key), checkpoint.get(key)
        if isinstance(mine, dict) and isinstance(theirs, dict):
            differences += config_mismatches(mine, theirs, f"{prefix}{key}.")
        elif mine != theirs:
            differences.append(f"{prefix}{key}: XR1 {mine!r}, checkpoint {theirs!r}")
    return differences


def vlm_view(vlm):
    """Build a module that holds only the Qwen3-VL parts of `xr1.vlm`, under the checkpoint's names.

    The parts are shared, not copied, so loading into the view fills `xr1.vlm`.
    """
    from torch import nn
    view = nn.Module()
    for name in VLM_PARTS:
        parent = view
        *path, leaf = name.split(".")
        for step in path:
            if not hasattr(parent, step):
                parent.add_module(step, nn.Module())
            parent = getattr(parent, step)
        parent.add_module(leaf, vlm.get_submodule(name))
    return view


def numel(module):
    """Count the parameters of `module`, each tied parameter once."""
    return sum(p.numel() for p in module.parameters())  # parameters() skips tied duplicates.


def load(model, path):
    """Copy the Hugging Face Qwen3-VL checkpoint at `path` into XR1's `model.vlm`.

    Args:
        model: XR1's `xr1` module.
        path: A Hugging Face Qwen3-VL weights directory.

    Returns:
        dict: A report for `summary`: `path`, `tensors` copied, `loaded` parameters, and the parameter
        counts of the randomly initialized modules (`random`).

    Raises:
        ValueError: If the checkpoint's config differs from XR1's, if `model.vlm` has tensors that are
            neither Qwen3-VL nor known action modules, or (via `load_vlm`) on unloaded Qwen3-VL
            tensors, unexpected checkpoint tensors and shape mismatches.
    """
    from robot_policy_suite.methods.vlm_init import load_vlm
    path = Path(path)
    vlm = model.vlm
    checkpoint = type(vlm.config).from_pretrained(str(path))
    differences = config_mismatches(vlm.config.to_dict(), checkpoint.to_dict())
    if differences:
        raise ValueError(f"{path} is not the Qwen3-VL XR1 builds: " + "; ".join(differences))
    unknown = unclassified(vlm.state_dict().keys())
    if unknown:
        raise ValueError(f"XR1's Qwen3-VL has {len(unknown)} tensors outside {VLM_PARTS + ACTION_PARTS}, "
                         f"e.g. {unknown[:5]}; classify them before VLM initialization")
    view = vlm_view(vlm)
    tensors = load_vlm(view, path, trim_rows=())
    random = {f"vlm.{name}": numel(vlm.get_submodule(name)) for name in ACTION_PARTS}
    random.update((name, numel(child)) for name, child in model.named_children()
                  if name != "vlm" and numel(child))
    return dict(path=str(path), tensors=tensors, loaded=numel(view), random=random)


def summary(report):
    """Format a `load` report as a one-line log message."""
    random = ", ".join(f"{name} {count:,}" for name, count in report["random"].items())
    return (f"RPS XR1 VLM init: {report['tensors']} Qwen3-VL tensors ({report['loaded']:,} parameters) from "
            f"{report['path']}; random init ({sum(report['random'].values()):,} parameters): {random}")


def _runner():
    """Define `VlmInitRunner` on top of XR1's `BaseRunner`, which is importable only in XR1's environment."""
    from mibot.models.runner.base_runner import BaseRunner

    class VlmInitRunner(BaseRunner):
        """XR1's runner whose Qwen3-VL starts from `params.vlm`; no XR1 checkpoint is loaded."""

        def __init__(self, params):
            super().__init__(params)
            self._vlm = params.get("vlm")
            if self._pretrained:
                raise ValueError("VLM initialization loads no XR1 checkpoint; "
                                 "set model.params.pretrained=null")
            if not self._vlm:
                raise ValueError("VlmInitRunner needs model.params.vlm, an HF Qwen3-VL weights directory")

        def configure_model(self):
            super().configure_model()  # XR1 builds and randomly initializes every module.
            report = load(self.model, self._vlm)
            if self.global_rank == 0:
                print(summary(report), flush=True)

    # Report the class under its module-level name so that it matches RUNNER.
    VlmInitRunner.__module__, VlmInitRunner.__qualname__ = __name__, "VlmInitRunner"
    return VlmInitRunner


def __getattr__(name):
    # XR1's registry imports RUNNER by its dotted path, and mibot exists only in XR1's environment, so
    # the class is defined lazily on first access.
    if name == "VlmInitRunner":
        globals()[name] = runner = _runner()
        return runner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
