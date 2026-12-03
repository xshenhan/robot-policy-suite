"""Launch helpers shared by the OpenPI JAX and PyTorch launchers."""

import copy
import os
from pathlib import Path

# Root of the RPS source tree (the directory that contains the `robot_policy_suite` package).
SOURCE = Path(__file__).resolve().parents[3]


def pythonpath(backend, repo):
    """Build the PYTHONPATH for an OpenPI trainer process.

    Args:
        backend: The site's backend settings (`pythonpath`, `env`).
        repo: Path of the upstream OpenPI checkout.

    Returns:
        str: The site overlays, then RPS, then the upstream checkout, then any PYTHONPATH from the
        backend's `env`, joined with `os.pathsep`.
    """
    # Site overlays take precedence over RPS and the upstream checkout.
    paths = [Path(path).expanduser() for path in backend.get("pythonpath", [])]
    paths = [*map(str, paths), str(SOURCE), str(repo / "src"), str(repo)]
    if configured := backend.get("env", {}).get("PYTHONPATH"):
        paths.append(str(configured))
    return os.pathsep.join(paths)


def resolve_data_path(cfg, key):
    """Return a copy of `cfg` with `upstream.<policy>.<key>` resolved to an absolute path.

    The path is resolved against the caller's working directory before workers launch elsewhere.

    Raises:
        ValueError: If the setting is missing.
    """
    cfg = copy.deepcopy(cfg)
    settings = cfg.get("upstream", {}).get(cfg["policy"]["name"], {})
    if not settings.get(key):
        raise ValueError(f"Set upstream.{cfg['policy']['name']}.{key} to the output from rps prepare")
    settings[key] = str(Path(settings[key]).expanduser().resolve())
    return cfg
