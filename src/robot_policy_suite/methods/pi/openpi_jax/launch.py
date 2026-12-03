"""Launcher for OpenPI's JAX π0/π0.5 trainer (`rps train --site` with `policy.engine: openpi_jax`).

A single process drives every device of one node; in it, `openpi_jax/upstream_entry.py` runs OpenPI's
scripts/train.py. The trainer reads `upstream.<model>.manifest` from `rps prepare` (see `ENGINES` in
`methods/pi`). A normalization-statistics pass runs first on the CPU; experiment.json is written only
when the plan runs.
"""
from __future__ import annotations

from pathlib import Path

from robot_policy_suite.config import cache_env, require, write_json
from robot_policy_suite.methods.pi.launch import pythonpath, resolve_data_path
from robot_policy_suite.upstream.distributed import allocation_counts
from robot_policy_suite.upstream.launch import site_backend


def render(cfg, site, mode, output, checkpoint=None, host="0.0.0.0", port=7009, *, runtime_args=()):
    """Build the single-process launch plan for OpenPI's JAX trainer.

    Args:
        cfg: The merged experiment configuration.
        site: The site configuration; its backend for `policy.name` names the OpenPI checkout and Python.
        mode: Must be "train"; OpenPI JAX checkpoints are served by `rps serve --checkpoint`.
        output: Run directory for checkpoints, caches and experiment.json.
        checkpoint, host, port, runtime_args: Unused; part of the common launcher signature.

    Returns:
        dict: The launch plan (`argv`, `cwd`, `env`, `prepare`, and the statistics pass in `before`).

    Raises:
        ValueError: For serve mode, more than one node, or a batch layout OpenPI cannot shard.
        FileNotFoundError: If the checkout or the pretrained OpenPI checkpoint is missing.
    """
    if mode == "serve":
        raise ValueError("Serve OpenPI JAX checkpoints with `rps serve --checkpoint` (without --site)")
    name = cfg["policy"]["name"]
    nodes, devices = allocation_counts(site["training"])
    t = cfg["train"]
    if nodes != 1:
        raise ValueError("The official OpenPI JAX trainer loads data in one process; use one node")
    if devices * t["batch_size"] != t["global_batch_size"] or t["gradient_accumulation"] != 1:
        raise ValueError(f"OpenPI JAX shards one global batch: {devices} x {t['batch_size']} must equal "
                         f"{t['global_batch_size']} with accumulation 1")
    if devices % t.get("fsdp_devices", 1):
        raise ValueError("fsdp_devices must divide the device count")
    backend = site_backend(site, name)
    repo = Path(backend["repo"]).expanduser().resolve()
    if not (repo / "scripts/train.py").is_file():
        raise FileNotFoundError(repo / "scripts/train.py")
    from robot_policy_suite.upstream.provenance import verify_checkout
    verify_checkout(repo, "openpi")
    policy = cfg["policy"]
    if policy.get("init", "pretrained") == "pretrained":
        params = Path(require(policy.get("pretrained"), "policy.pretrained")).expanduser() / "params"
        if not (params / "_METADATA").is_file():
            raise FileNotFoundError(f"Expected an OpenPI JAX checkpoint at {params}; set policy.pretrained "
                                    "to a checkpoint containing params/_METADATA")
    cfg = resolve_data_path(cfg, "manifest")
    output = Path(output).resolve()
    contract = output / "experiment.json"

    def prepare():
        write_json(contract, cfg)

    env = cache_env(output)
    env.update({str(k): str(v) for k, v in backend.get("env", {}).items()})
    # The trainer itself must see the accelerators, whatever the site environment sets; only the
    # statistics pass below is pinned to the CPU. XLA_PYTHON_CLIENT_MEM_FRACTION raises JAX's share of
    # GPU memory from its default of 0.75 to 0.9.
    env.pop("JAX_PLATFORMS", None)
    env.update(PYTHONPATH=pythonpath(backend, repo),
               XLA_PYTHON_CLIENT_MEM_FRACTION="0.9", TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled")
    args = ["-m", "robot_policy_suite.methods.pi.openpi_jax.upstream_entry", "--experiment", str(contract),
            "--repo", str(repo), "--output", str(output)]
    python = backend["python"]
    # The statistics pass needs no accelerator; keep JAX off the GPUs until the trainer owns them.
    return dict(argv=[python, "-B", "-u", *args], cwd=str(repo), env=env, prepare=prepare,
                before=[["env", "JAX_PLATFORMS=cpu", python, "-B", *args, "--stats-only"]],
                before_lock=str(output / ".stats.lock"))
