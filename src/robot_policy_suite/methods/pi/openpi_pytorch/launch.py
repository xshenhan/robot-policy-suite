"""Launcher for OpenPI's PyTorch π0.5 trainer (`rps train --site` with `policy.engine: openpi_pytorch`).

torchrun runs OpenPI's scripts/train_pytorch.py through `openpi_pytorch/upstream_entry.py` on every node.
The trainer reads `rps prepare` output (see `ENGINES` in `methods/pi`): `upstream.pi05.manifest` for a
joint/end-effector space, or the LeRobot export `upstream.pi05.dataset` (`lerobot/`) for ee6d20_anchor.
A normalization-statistics pass runs first; experiment.json is written only when the plan runs.
"""
from __future__ import annotations

from pathlib import Path

from robot_policy_suite.config import cache_env, write_json
from robot_policy_suite.methods.pi.launch import pythonpath, resolve_data_path
from robot_policy_suite.upstream.distributed import launcher
from robot_policy_suite.upstream.launch import site_backend


def render(cfg, site, mode, output, checkpoint=None, host="0.0.0.0", port=7009, *, runtime_args=()):
    """Build the torchrun launch plan for OpenPI's PyTorch trainer.

    Args:
        cfg: The merged experiment configuration.
        site: The site configuration; its `pi05` backend names the OpenPI checkout and Python.
        mode: Must be "train"; OpenPI PyTorch checkpoints are served by `rps serve --checkpoint`.
        output: Run directory for checkpoints, caches and experiment.json.
        checkpoint, host, port, runtime_args: Unused; part of the common launcher signature.

    Returns:
        dict: The launch plan (`argv`, `cwd`, `env`, `prepare`, and the statistics pass in `before`).

    Raises:
        ValueError: For serve mode or gradient accumulation other than 1.
        FileNotFoundError: If the checkout has no scripts/train_pytorch.py.
    """
    if mode == "serve":
        raise ValueError("Serve OpenPI PyTorch checkpoints with `rps serve --checkpoint` (without --site)")
    if cfg["train"]["gradient_accumulation"] != 1:
        raise ValueError("Official OpenPI PyTorch uses one optimizer update per distributed batch; accumulation must be 1")
    backend = site_backend(site, "pi05")
    repo = Path(backend["repo"]).expanduser().resolve()
    if not (repo / "scripts/train_pytorch.py").is_file():
        raise FileNotFoundError(repo / "scripts/train_pytorch.py")
    from robot_policy_suite.upstream.provenance import verify_checkout
    verify_checkout(repo, "openpi")
    from robot_policy_suite.data import spaces
    uses_manifest = spaces.is_space(cfg["data"]["action_schema"])
    cfg = resolve_data_path(cfg, "manifest" if uses_manifest else "dataset")
    output = Path(output).resolve()
    contract = output / "experiment.json"

    def prepare():
        write_json(contract, cfg)

    env = cache_env(output)
    env.update({str(k): str(v) for k, v in backend.get("env", {}).items()})
    # Keep any JAX that OpenPI's modules import on the CPU, without preallocating memory, so that the
    # GPUs belong to PyTorch.
    env.update(PYTHONPATH=pythonpath(backend, repo),
               JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false", TOKENIZERS_PARALLELISM="false")
    args = ["-m", "robot_policy_suite.methods.pi.openpi_pytorch.upstream_entry", "--experiment", str(contract),
            "--repo", str(repo), "--output", str(output)]
    python = backend["python"]
    return dict(argv=launcher(python, site["training"], cfg["train"]) + args,
                cwd=str(repo), env=env, prepare=prepare, before=[[python, "-B", *args, "--stats-only"]],
                before_lock=str(output / ".stats.lock"))
