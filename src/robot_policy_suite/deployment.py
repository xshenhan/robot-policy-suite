"""Resolve `rps serve` settings from a deployment YAML (`--config`) and command-line flags.

A deployment YAML may hold (flags win; relative paths resolve against the YAML's directory):

    server:  host, port, device, transport (zmq | openpi), record_dir,
             client_tool_rotation (3x3 matrix), max_joint_step (rad)
    models:  <name>: checkpoint, experiment_dir, pretrained, relocate
"""
import json
from pathlib import Path

from robot_policy_suite.config import load, require

DEFAULT_HOST = "0.0.0.0"  # Servers and robot scripts' operator pages listen on every interface.
DEFAULT_PORT = 7009  # Port of `rps serve`.
DEFAULT_DEVICE = "cuda:0"
DEFAULT_MAX_JOINT_STEP = 0.5  # rad; joint-space plans moving an arm joint further per step are rejected.

TRANSPORTS = ("zmq", "openpi")


def _path(value, root, *, resolve=True):
    """Absolute path of `value`, relative to `root` unless already absolute; symlinks resolved."""
    path = Path(value).expanduser()
    path = root / path if not path.is_absolute() else path
    return str(path.resolve() if resolve else path.absolute())


def _profile(args):
    """Return (base directory for relative paths, deployment YAML).

    Without `--config` this is the working directory and an empty configuration.
    """
    if not args.config:
        return Path.cwd(), {}
    path = Path(args.config).expanduser().resolve()
    return path.parent, load(path)


def _given(value, default):
    return default if value is None else value


def serve_settings(args):
    """Resolve `rps serve` settings from the parsed flags and the deployment YAML.

    Flags win over the YAML. Paths given as flags resolve against the working directory, paths
    from the YAML against the YAML's directory.

    Returns:
        ("rps", kwargs), where kwargs are the keyword arguments of `serve.server.serve`.

    Raises:
        ValueError: If no checkpoint is given, `--model` is not in the YAML, or a YAML value names an
            unset environment variable.
    """
    root, cfg = _profile(args)
    models = cfg.get("models", {})
    selected = models.get(args.model, {}) if args.model else {}
    if args.model and not selected:
        raise ValueError(f"Unknown model {args.model!r}; choices: {', '.join(models)}")
    checkpoint = args.checkpoint or selected.get("checkpoint")
    if not checkpoint:
        raise ValueError("Provide --checkpoint, or --config and --model")
    server = cfg.get("server", {})
    model_key = f"models.{args.model}"
    if not args.checkpoint:
        checkpoint = require(checkpoint, f"{model_key}.checkpoint")
    checkpoint = _path(checkpoint, Path.cwd() if args.checkpoint else root)
    address = dict(host=args.host or server.get("host", DEFAULT_HOST),
                   port=int(_given(args.port, server.get("port", DEFAULT_PORT))),
                   device=args.device or server.get("device", DEFAULT_DEVICE))
    transport = args.transport or server.get("transport", "zmq")
    paths = {}
    for name, section in (("experiment_dir", selected), ("pretrained", selected), ("record_dir", server)):
        flag = getattr(args, name)
        value = flag or section.get(name)
        if value and not flag and name in {"experiment_dir", "pretrained"}:
            value = require(value, f"{model_key}.{name}")
        paths[name] = _path(value, Path.cwd() if flag else root) if value else None
    rotation = args.client_tool_rotation
    rotation = json.loads(rotation) if rotation is not None else server.get("client_tool_rotation")
    return "rps", dict(
        transport=transport, checkpoint=checkpoint,
        relocate={k: _path(v, root) for k, v in selected.get("relocate", {}).items()},
        **address, **paths,
        client_tool_rotation=rotation,
        max_joint_step=float(_given(args.max_joint_step, server.get("max_joint_step", DEFAULT_MAX_JOINT_STEP))))
