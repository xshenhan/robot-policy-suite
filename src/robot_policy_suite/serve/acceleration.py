"""torch.compile helpers for serving PyTorch policy runtimes.

The `RPS_COMPILE` environment variable selects the mode: `reduce-overhead` (default; CUDA graphs
replay the compiled kernels), `default`, `max-autotune` or `max-autotune-no-cudagraphs`; `off`
runs eagerly. Models on non-CUDA devices always run eagerly.

Prompts may change while serving. A model either pads them to a fixed length, as in training, or
marks the prompt's dimension dynamic, so a new prompt does not trigger another compilation.
Compilation happens on a runtime's first calls, which `Runtime.warm_up` makes before the server
opens its port. If those calls fail, `Runtime.warm_up` restores the methods that `compile_method`
wrapped during that runtime's setup and retries eagerly. OpenPI PyTorch and XR1 compile their own
methods, and errors in their warm-up abort startup. CUDA graphs belong to the thread that captured
them, so `Runtime` runs every prediction on its model thread.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar

MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")
VARIABLE = "RPS_COMPILE"
_compiled_methods: ContextVar[list[tuple[object, str]] | None] = ContextVar("compiled_methods", default=None)


@contextmanager
def track_compiled_methods(methods):
    """Within this context, append (owner, name) to `methods` for every `compile_method` call."""
    token = _compiled_methods.set(methods)
    try:
        yield
    finally:
        _compiled_methods.reset(token)


def compile_mode(device, default="reduce-overhead"):
    """Return the torch.compile mode for a model on `device`, or None to run it eagerly.

    `default` applies when `RPS_COMPILE` is unset.

    Raises:
        ValueError: If `RPS_COMPILE` names an unknown mode.
    """
    value = os.environ.get(VARIABLE, default).strip().lower()
    if value in ("", "0", "off", "false", "none", "eager"):
        return None
    if value not in MODES:
        raise ValueError(f"{VARIABLE} must be off or one of {', '.join(MODES)}, got {value!r}")
    return value if str(device).startswith("cuda") else None


def compile_method(owner, name, mode, dynamic=None, **options):
    """Replace `owner.<name>` with its compiled version, set as an instance attribute.

    The class keeps the original method, so `restore` can return to eager execution.

    Args:
        owner: Object whose method is compiled.
        name: Name of the method.
        mode: torch.compile mode (see `compile_mode`).
        dynamic: Maps arguments (keyword names or positional indices) to the dimension that
            follows the prompt's length (the language tokens the model attends to). Marked
            dynamic, a new prompt reuses the compiled code and only records another CUDA graph
            instead of compiling again.
        **options: Further keyword arguments of torch.compile.
    """
    import torch
    compiled = torch.compile(getattr(owner, name), mode=mode, **options)
    if dynamic:
        def method(*args, **kwargs):
            for key, dim in dynamic.items():
                value = args[key] if isinstance(key, int) and key < len(args) else kwargs.get(key)
                if isinstance(value, torch.Tensor):
                    torch._dynamo.mark_dynamic(value, dim)
            return compiled(*args, **kwargs)
        setattr(owner, name, method)
    else:
        setattr(owner, name, compiled)
    methods = _compiled_methods.get()
    if methods is not None:
        methods.append((owner, name))


def restore(methods):
    """Remove the compiled instance attributes listed in `methods` and return how many there were.

    The eager class methods apply again, and `methods` is emptied.
    """
    count = len(methods)
    while methods:
        owner, name = methods.pop()
        delattr(owner, name)
    return count
