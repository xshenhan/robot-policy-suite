"""Launcher for GR00T N1.7: launch plans for `rps train --site` and `rps serve --site`.

Serving runs RPS's own server (`rps serve`) with GR00T's interpreter and checkout.

Training runs GR00T's `gr00t/experiment/launch_finetune.py` under torchrun through
`methods.groot.upstream_entry` (progress reporting, scratch and VLM initialization). It reads the GR00T
LeRobot export that `rps prepare` writes (`groot/`, `upstream.groot.dataset`). RPS translates the
training budget into launcher arguments; GR00T's normalization statistics (`gr00t.data.stats`) are
computed once per dataset before training.

The training plan writes experiment.json.
"""
from __future__ import annotations

import copy
import fcntl
import json
import os
from pathlib import Path

from robot_policy_suite.config import cache_env, write_json
from robot_policy_suite.methods.validation import init_mode
from robot_policy_suite.upstream.distributed import launcher
from robot_policy_suite.upstream.launch import site_backend

# GR00T's pinned launcher hard-codes these training settings; RPS rejects other values instead of
# silently ignoring them.
FIXED_TRAIN = (("seed", 42), ("log_interval", 10), ("max_grad_norm", 1.0))


def render(cfg, site, mode, output, checkpoint=None, host="0.0.0.0", port=7009, *, runtime_args=()):
    """Build the launch plan for GR00T training or serving.

    Args:
        cfg: The merged experiment configuration.
        site: The site configuration; its `groot` backend names GR00T's checkout and Python.
        mode: "train" or "serve".
        output: Run directory (training) or cache directory (serving).
        checkpoint: The fine-tuned GR00T checkpoint to serve.
        host, port: Address of the served policy.
        runtime_args: Extra `rps serve` arguments, as flag/value pairs.

    Returns:
        dict: The launch plan (`argv`, `cwd`, `env`, `prepare`; for training also the statistics pass
        in `before`).

    Raises:
        ValueError: For unsupported serve arguments, a missing checkpoint or output, a dataset that is
            not a GR00T export, or a training setting the pinned launcher does not accept.
        FileExistsError: If the output already holds checkpoints and resuming is not enabled.
    """
    if mode == "serve":
        if not output:
            raise ValueError("GR00T site serving needs --output for its download and compiler caches")
        unsupported = sorted(set(runtime_args[::2]) - {
            "--experiment-dir", "--device", "--transport", "--record-dir", "--client-tool-rotation", "--max-joint-step",
        })
        if unsupported:
            raise ValueError(f"Remove {', '.join(unsupported)} when serving GR00T with --site")
    backend = site_backend(site, "groot")
    repo = Path(backend["repo"]).expanduser().resolve()
    from robot_policy_suite.upstream.provenance import verify_checkout
    verify_checkout(repo, "groot")
    python = backend["python"]
    output = Path(output).resolve()
    env = cache_env(output)
    temporary = Path(backend["tmp_dir"]).expanduser().resolve() if backend.get("tmp_dir") else None
    if temporary:
        env["TMPDIR"] = str(temporary)
    library_paths = backend.get("library_paths", [])
    if library_paths:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [str(Path(path).expanduser().resolve()) for path in library_paths]
            + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else [])
        )
    # GR00T's checkout first, then the RPS source tree.
    env["PYTHONPATH"] = os.pathsep.join([str(repo), str(Path(__file__).resolve().parents[3]), env.get("PYTHONPATH", "")])

    def make_tmp_dir():
        """Create GR00T's temporary directory."""
        if temporary:
            temporary.mkdir(parents=True, exist_ok=True)

    if mode == "serve":
        if not checkpoint:
            raise ValueError("A fine-tuned GR00T checkpoint is required")
        return dict(argv=[python, "-B", "-m", "robot_policy_suite.cli", "serve", "--checkpoint",
                          str(Path(checkpoint).expanduser().resolve()), "--host", host, "--port", str(port),
                          *runtime_args], cwd=str(repo), env=env, prepare=make_tmp_dir if temporary else None)
    settings = cfg.get("upstream", {}).get("groot", {})
    dataset = Path(settings["dataset"]).expanduser().resolve()
    export_marker = dataset / "RPS_EXPORT.json"
    marker = json.loads(export_marker.read_text())
    contract = marker["contract"]
    # GR00T exports carry no "format"; the generic LeRobot export (format "lerobot") lacks GR00T's
    # modality config and statistics layout.
    if contract.get("format", "groot") != "groot" or "horizon" not in contract:
        raise ValueError(f"{dataset} is not a GR00T export ({contract.get('format', 'unknown')} format); run "
                         "`rps prepare` with configs/policies/groot.yaml and pass --data with its output")
    t, allocation = cfg["train"], site["training"]
    torchrun = launcher(python, allocation, t)  # Checks the global batch against the allocation.
    world = int(allocation["nodes"]) * int(allocation["gpus_per_node"])
    init = init_mode(cfg)
    resume = settings.get("resume_from_checkpoint", False)
    for key, value in FIXED_TRAIN:
        if t.get(key, value) != value:
            raise ValueError(f"GR00T's pinned launcher fixes train.{key}={value}")
    checkpoints = [p for p in output.glob("checkpoint-*") if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()]
    if checkpoints and not resume:
        raise FileExistsError("GR00T output has checkpoints; set upstream.groot.resume_from_checkpoint: true")
    # experiment.json describes the run, not this launch, so the resume flag is left out.
    run_cfg = copy.deepcopy(cfg)
    run_cfg.get("upstream", {}).get("groot", {}).pop("resume_from_checkpoint", None)
    experiment = output / "experiment.json"

    def prepare():
        """Create run directories and write the experiment."""
        make_tmp_dir()
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".rps-contract.lock").open("a") as lock:  # Nodes sharing the output take turns.
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not experiment.exists():
                write_json(experiment, run_cfg)

    # With policy.init: scratch or vlm, policy.pretrained supplies only the architecture and processor;
    # upstream_entry re-initializes every weight (vlm then loads the backbone from policy.vlm), and the
    # whole model, VLM included, is trained, as in GR00T pretraining.
    init_args = ["--scratch"] if init == "scratch" else []
    if init == "vlm":
        vlm = Path(cfg["policy"]["vlm"]).expanduser().resolve()
        if not vlm.is_dir():
            raise ValueError(f"policy.vlm is not a directory: {vlm}")
        init_args = ["--vlm-init", str(vlm)]
    argv = torchrun + ["--module", "robot_policy_suite.methods.groot.upstream_entry", *init_args,
            str(repo / "gr00t/experiment/launch_finetune.py"),
            "--base-model-path", cfg["policy"]["pretrained"], "--dataset-path", str(dataset),
            "--embodiment-tag", "NEW_EMBODIMENT", "--modality-config-path", str(dataset / "rps_modality.py"),
            "--num-gpus", str(world), "--output-dir", str(output),
            "--max-steps", str(t["max_steps"]), "--save-steps", str(t["save_interval"]),
            "--save-total-limit", str(settings.get("save_total_limit", 5)),
            # GR00T's global batch excludes gradient accumulation; RPS's train.global_batch_size
            # includes it.
            "--global-batch-size", str(world * t["batch_size"]),
            "--gradient-accumulation-steps", str(t["gradient_accumulation"]),
            "--dataloader-num-workers", str(t["workers"]), "--learning-rate", str(t["learning_rate"]),
            "--weight-decay", str(t["weight_decay"]), "--warmup-ratio", str(t["warmup_steps"] / t["max_steps"]),
            "--episode-sampling-rate", "1.0", "--no-use-wandb", "--no-save-only-model"]
    if init in ("scratch", "vlm"):
        argv += ["--tune-llm", "--tune-visual"]
    jitter = settings.get("color_jitter_params")
    if jitter is not None:
        if set(jitter) != {"brightness", "contrast", "saturation", "hue"}:
            raise ValueError("color_jitter_params requires brightness, contrast, saturation and hue")
        argv += ["--color-jitter-params"]
        for key, value in jitter.items():
            argv += [key, str(value)]
    # GR00T's trainer rejects resume=True before the first checkpoint exists.
    if resume and checkpoints:
        argv += ["--resume-from-checkpoint"]
    stats = [python, "-B", "-m", "gr00t.data.stats", "--dataset-path", str(dataset),
             "--embodiment-tag", "NEW_EMBODIMENT", "--modality-config-path", str(dataset / "rps_modality.py")]
    return dict(argv=argv, before=[stats], before_lock=str(dataset / ".rps-stats.lock"), cwd=str(repo), env=env,
                prepare=prepare)
