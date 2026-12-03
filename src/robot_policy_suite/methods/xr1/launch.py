"""Launcher for XR1: launch plans for `rps train --site`.

`rps train` runs XR1's tools/train.py under torchrun through `methods.xr1.upstream_entry` (checkpoint
commit markers), on the data config that `rps prepare` wrote (`upstream.xr1.data_config`). Training
runs from a snapshot of the checkout's tracked files under `<output>/code`, because XR1's Hydra trainer
writes relative to its working directory; input paths in the data config still resolve against the
original checkout. Checkpoints go to `<output>/outputs/project_rps/<output name>/` and caches to
`<output>/cache/`. The snapshot, experiment.json and the data config are written only when the plan
runs (`upstream.launch.launch`), never for --dry-run.

XR1 has no site server; `rps serve --checkpoint` serves XR1 checkpoints (`methods.xr1.runtime`).
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

from robot_policy_suite.config import cache_env, load, require, write_json
from robot_policy_suite.deployment import DEFAULT_HOST, DEFAULT_PORT
from robot_policy_suite.methods.xr1 import validate_action_schema
from robot_policy_suite.training.checkpoints import COMPLETED
from robot_policy_suite.upstream.distributed import allocation_counts, launcher
from robot_policy_suite.upstream.launch import site_backend
from robot_policy_suite.upstream.provenance import verify_checkout

# Directories left out of the code snapshot when the checkout is not a Git repository.
SKIPPED_SOURCE_DIRS = {".git", "__pycache__", "outputs", "wandb", "cache", ".pytest_cache"}
# The data config RPS writes into the snapshot (selected by the `data=rps_task` override).
GENERATED_CONFIG = "configs/data/rps_task.yaml"
GENERATED_CONFIG_PARTIAL = GENERATED_CONFIG + ".partial"


def resolve_inputs(value, repo, key=""):
    """Resolve relative paths in a data config against the original checkout, never the snapshot.

    Values under keys that name paths (`paths`, `dataset_root`, `*_path`, `*_dir`, `*_root`, `*_file`,
    `*_glob`, and `model_id`/`pretrained` when that path exists in the checkout) are resolved, at any
    depth; absolute paths, `${...}` interpolations and URLs are kept.
    """
    if isinstance(value, dict):
        return {k: resolve_inputs(v, repo, k) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_inputs(v, repo, key) for v in value]
    is_path = key in {"paths", "dataset_root", "model_id", "pretrained"} or key.endswith(
        ("_path", "_dir", "_root", "_file", "_glob"))
    if isinstance(value, str) and is_path and value and not value.startswith(("/", "${", "http")):
        # A Hugging Face model id stays an id unless a local file of that name exists.
        if key in {"model_id", "pretrained"} and not (repo / value).exists():
            return value
        return str(repo / value)
    return value


def source_files(repo):
    """List the tracked files of a Git checkout; otherwise every file outside output and cache directories."""
    if ((repo / ".git").exists() or (repo.parent / ".git").exists()) and shutil.which("git"):
        names = subprocess.check_output(["git", "-C", str(repo), "ls-files", "-z"], text=True).split("\0")
        return [name for name in names if name]
    return snapshot_files(repo)


def snapshot_files(repo):
    """List every file under `repo` outside `SKIPPED_SOURCE_DIRS`, excluding compiled `.pyc` files."""
    return sorted(str(path.relative_to(repo)) for path in repo.rglob("*")
                  if path.is_file() and not SKIPPED_SOURCE_DIRS.intersection(path.relative_to(repo).parts[:-1])
                  and path.suffix != ".pyc")


def snapshot(repo, work):
    """Copy the checkout's source files to `work`, atomically; an existing snapshot is kept.

    Generated data configs are left out, and so is the output directory when it lies inside the checkout.
    """
    if work.exists():
        return
    files = source_files(repo)
    if work.parent != repo and work.parent.is_relative_to(repo):
        files = [name for name in files if not (repo / name).is_relative_to(work.parent)]
    generated = (GENERATED_CONFIG, GENERATED_CONFIG_PARTIAL)
    sources = []
    for name in sorted(set(files)):
        source = repo / name
        if name not in generated and source.is_file():
            sources.append(name)
    work.parent.mkdir(parents=True, exist_ok=True)
    # Copy into a temporary sibling and rename it into place, so `work` is never partial.
    with tempfile.TemporaryDirectory(dir=work.parent, prefix=".code-") as directory:
        partial = Path(directory)
        for name in sources:
            target = partial / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / name, target)
        partial.rename(work)


def render(cfg, site, mode, output, checkpoint=None, host=DEFAULT_HOST, port=DEFAULT_PORT, *, runtime_args=()):
    """Build the torchrun launch plan for XR1's trainer.

    Args:
        cfg: The merged experiment configuration.
        site: The site configuration; its `xr1` backend names XR1's `xr1/` directory and Python.
        mode: Must be "train"; XR1 checkpoints are served by `rps serve --checkpoint`.
        output: Run directory for the code snapshot, checkpoints, caches and experiment.json.
        checkpoint, host, port, runtime_args: Unused; part of the common launcher signature.

    Returns:
        dict: The launch plan (`argv`, `cwd`, `env`, `prepare`).

    Raises:
        ValueError: For serve mode, an unsupported action schema or a missing data config.
        FileNotFoundError: If the XR1 checkout does not exist.
    """
    if mode == "serve":
        raise ValueError("Serve XR1 checkpoints with `rps serve --checkpoint` (without --site)")
    backend = site_backend(site, "xr1")
    repo = Path(backend["repo"]).expanduser().resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f"backends.xr1.repo {repo} does not exist; point it at XR1's xr1/ directory")
    python = backend["python"]
    verify_checkout(repo, "xr1")
    validate_action_schema(cfg.get("data", {}).get("action_schema"))
    data_config_path = cfg.get("upstream", {}).get("xr1", {}).get("data_config")
    if not data_config_path:
        raise ValueError("Set upstream.xr1.data_config, or pass --data with the `rps prepare` output")
    allocation = site["training"]
    torchrun = launcher(python, allocation, cfg["train"])
    nodes, _ = allocation_counts(allocation)
    output = Path(output).resolve()
    work = output / "code"
    data_config_path = Path(data_config_path).expanduser().resolve()
    data_config = resolve_inputs(load(data_config_path), repo)
    # XR1 saves under <default_root_dir>/project_<project>/<exp_name> (mibot.utils.cfg_utils).
    checkpoints = output / "outputs/project_rps" / output.name
    target = work / GENERATED_CONFIG
    experiment = output / "experiment.json"

    overrides = trainer_overrides(cfg, data_config, checkpoints)
    env = cache_env(output)
    env.update({str(k): str(v) for k, v in backend.get("env", {}).items()})
    # The snapshot shadows the checkout, and the backend interpreter's directory comes first on PATH.
    env["PYTHONPATH"] = os.pathsep.join([str(work), str(repo), env.get("PYTHONPATH", "")])
    env["PATH"] = str(Path(python).parent) + os.pathsep + env["PATH"]
    # XR1 checks trainer.num_nodes against its cluster's worker count (mibot.utils.cfg_utils).
    env.setdefault("MLP_WORKER_NUM", str(nodes))
    t = cfg["train"]
    # XR1's tools/train.py, run through the entry point that writes checkpoint commit markers
    # (methods.xr1.upstream_entry). The cosine schedule's minimum defaults to half the peak learning rate.
    argv = torchrun + ["-m", "robot_policy_suite.methods.xr1.upstream_entry", "trainer.project=rps",
                       f"trainer.num_nodes={nodes}", f"trainer.exp_name={output.name}",
                       f"trainer.default_root_dir={output / 'outputs'}", f"trainer.max_steps={t['max_steps']}",
                       f"trainer.scheduler.params.num_training_steps={t['max_steps']}",
                       f"trainer.scheduler.params.max_lr={t['learning_rate']}",
                       f"trainer.scheduler.params.min_lr={t.get('min_learning_rate', t['learning_rate'] / 2)}",
                       f"trainer.save_interval={t['save_interval']}",
                       f"trainer.accumulate_grad_batches={t['gradient_accumulation']}",
                       f"data.params.train_datasets.batch_size={t['batch_size']}",
                       "data=rps_task", f"data.params.max_steps={t['max_steps']}", "model=posttrain"]
    argv.extend(overrides)

    def prepare():
        output.mkdir(parents=True, exist_ok=True)
        # Nodes sharing the output take turns; the data config is written under a temporary name and
        # moved into place.
        with (output / ".snapshot.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            snapshot(repo, work)
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = work / GENERATED_CONFIG_PARTIAL
            temporary.write_text("# @package _global_\n" + yaml.safe_dump(data_config, sort_keys=False))
            temporary.replace(target)
            write_json(experiment, cfg)

    return dict(argv=argv, cwd=str(work), env=env, prepare=prepare)


def resume_checkpoint(root):
    """Return the newest DeepSpeed checkpoint under `root` that has a completion marker.

    Checkpoints are ordered by their recorded step; at equal steps a named checkpoint is preferred over
    last.ckpt.

    Returns:
        str | None: The checkpoint path, or None when `root` holds no checkpoint.

    Raises:
        ValueError: If checkpoints exist but none has a completion marker.
    """
    checkpoints = list(Path(root).glob("*.ckpt"))
    valid = [(json.loads((path / COMPLETED).read_text())["step"], path.name != "last.ckpt", path)
             for path in checkpoints if (path / COMPLETED).is_file()]
    if valid:
        return str(max(valid)[2])
    if checkpoints:
        raise ValueError(f"No resumable XR1 checkpoint in {root}")
    return None


def trainer_overrides(cfg, data_config, outputs):
    """Return the initialization, action-space and resume overrides for XR1's Hydra trainer.

    Args:
        cfg: The merged experiment configuration.
        data_config: The resolved XR1 data config.
        outputs: XR1's checkpoint directory for this run.
    """
    from robot_policy_suite.data import spaces, xr1
    schema = data_config.get("data", {}).get("params", {}).get("action_schema", xr1.SCHEMA)
    policy = cfg["policy"]
    from robot_policy_suite.methods.validation import init_mode
    init = init_mode(cfg)
    pretrained = policy.get("pretrained")
    resume = resume_checkpoint(outputs)
    if init == "vlm":
        overrides = xr1_vlm_overrides(policy, resume)
    else:
        if init == "pretrained":
            require(pretrained, "policy.pretrained")
        overrides = [f"model.params.pretrained={pretrained}" if init == "pretrained" else "model.params.pretrained=null"]
    if spaces.is_space(schema):
        # XR1 drops base-velocity slots 17-19 from its frequency loss; RPS spaces have no base.
        overrides.append("model.params.model.freq_excluded_dims=[]")
    if resume:
        overrides.append(f"trainer.ckpt_path='{resume}'")  # Quoted for Hydra: Lightning names contain '='.
    return overrides


def xr1_vlm_overrides(policy, resume):
    """Return the overrides for VLM initialization (`policy.init: vlm`, see `methods.xr1.vlm_init`).

    XR1's Qwen3-VL starts from `policy.vlm` and its action modules are randomly initialized. A resumed
    run restores everything from its checkpoint, so only the pretrained weights are cleared.

    Raises:
        ValueError: If `policy.pretrained` is set, `policy.vlm` is missing, or its path contains a quote.
    """
    from robot_policy_suite.methods.xr1.vlm_init import RUNNER
    if policy.get("pretrained"):
        raise ValueError("policy.init vlm uses no robot-pretrained XR1 weights; set policy.pretrained: null")
    vlm = require(policy.get("vlm"), "policy.vlm")
    if resume:
        return ["model.params.pretrained=null"]
    vlm = Path(vlm).expanduser().absolute()
    if "'" in str(vlm):
        raise ValueError(f"XR1 VLM path cannot contain a quote: {vlm}")
    return [f"model.type={RUNNER}", "model.params.pretrained=null", f"++model.params.vlm='{vlm}'"]
