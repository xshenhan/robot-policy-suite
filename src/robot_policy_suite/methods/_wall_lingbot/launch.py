"""Launcher for WALL and LingBot: launch plans for their own FSDP trainers (`rps train --site`).

Both read a WALL or LingBot dataset that `rps prepare` exports (`wall/` or `lingbot/`, the
`upstream.<method>.dataset` setting) and a training recipe in the trainer's own YAML format
(`upstream.<method>.config`, e.g. configs/upstream/wall.yaml). The recipe keeps the architecture and
optimizer; RPS writes the allocation, training budget, data and output paths into a per-node copy of it
(recipe-node<rank>.yaml) and runs the trainer through `methods._wall_lingbot.upstream_entry`.

Resuming (docs/training.md): WALL resumes from the newest checkpoint in the output that has a
completion marker, which `upstream_entry` writes; LingBot resumes by itself (`train.enable_resume` in
its recipe). Nothing is written until the plan runs (`prepare`), and never for --dry-run.
"""
from __future__ import annotations

import copy
import fcntl
import json
from pathlib import Path

import yaml

from robot_policy_suite.config import cache_env, load, require, write_json
from robot_policy_suite.methods.validation import init_mode
from robot_policy_suite.data.export.wall_lingbot import MARKER as EXPORT_MARKER
from robot_policy_suite.training.checkpoints import completed
from robot_policy_suite.upstream.distributed import launcher
from robot_policy_suite.upstream.launch import site_backend

RECIPE = "recipe-node{rank}.yaml"  # The recipe this node's trainer reads; `rps serve` of WALL reads node 0's.
STATS_RECIPE = "stats-recipe-node{rank}.yaml"  # LingBot's statistics script reads only `data` and `train`.
# WALL checkpoint retention (train.keep_checkpoint_every, train.keep_last_checkpoints) when the train block does not
# set it: checkpoints at multiples of 10000 steps, plus the 3 newest others; null turns either rule off.
KEEP_DEFAULTS = {"keep_checkpoint_every": 10000, "keep_last_checkpoints": 3}
# Files a WALL checkpoint directory must hold to count as complete.
WALL_CHECKPOINT_FILES = ("model.safetensors", "optimizer.pt", "scheduler.pt", "global_step.pth")
WALL_WEIGHT_FILES = (".safetensors", ".pth")  # Weight files wall-x loads from checkpoint.resume_from.


def export_marker(dataset):
    """Return the marker that `rps prepare` (data.export.wall_lingbot) writes into a WALL, LingBot or OpenPI
    export.

    Raises:
        FileNotFoundError: If `dataset` has no export marker.
    """
    # RPS_NATIVE_EXPORT.json is the earlier marker name, still accepted for older exports.
    for name in dict.fromkeys((EXPORT_MARKER, "RPS_NATIVE_EXPORT.json")):
        if (Path(dataset) / name).is_file():
            return Path(dataset) / name
    raise FileNotFoundError(f"{dataset} is not a WALL/LingBot export of `rps prepare` (no {EXPORT_MARKER})")


def private_workdir(repo, output):
    """Create a per-run view of a shared backend checkout: entries link to the checkout; `tmp/` is private.

    LingBot's scripts write fixed relative paths such as tmp/tmp_rps_rank<N>.txt, so runs that shared one
    checkout as their working directory would delete each other's files.

    Returns:
        Path: `<output>/workdir`.
    """
    work = Path(output) / "workdir"
    work.mkdir(parents=True, exist_ok=True)
    for entry in Path(repo).iterdir():
        link = work / entry.name
        if entry.name != "tmp" and not link.is_symlink() and not link.exists():
            link.symlink_to(entry)
    (work / "tmp").mkdir(exist_ok=True)
    return work


def lingbot_model(model, scratch, pretrained):
    """Return the LingBot recipe's `model` section for pretrained or random (`scratch`) initialization.

    Args:
        model: The recipe's `model` section (not modified).
        scratch: Build the model with random weights instead of loading `pretrained`.
        pretrained: The pretrained weights; with `scratch`, only the config label.
    """
    model = dict(model)
    if not scratch:
        model["model_path"] = pretrained
        return model
    # LingBot's argument parser turns a YAML null into the string "null" (json.dumps) and then looks for
    # weights there, so model_path is left out: its default None builds the model from config_kwargs and
    # the Qwen3-VL config at tokenizer_path with random weights. config_path is only a required label.
    model.pop("model_path", None)
    model["config_path"] = pretrained
    return model


def lingbot_norm_type(norm_type, mode):
    """Map the task's `data.normalization` to LingBot's `data.norm_type` entries.

    LingBot's meanstd divides by std + 1e-6, so a near-constant dimension (an arm that never moves) blows up
    to thousands of standard deviations; q01_q99 maps to LingBot's bounds_99 (q01/q99 to [-1, 1], clipped).

    Raises:
        ValueError: If the mode is neither q01_q99 nor mean_std.
    """
    modes = {"q01_q99": "bounds_99", "mean_std": "meanstd"}
    if not isinstance(mode, str) or mode not in modes:
        raise ValueError("Set LingBot data.normalization to q01_q99 or mean_std")
    return [{key: modes[mode] for key in entry} for entry in norm_type]


def wall_checkpoints(output):
    """Yield `(step, directory)` for each WALL checkpoint with a completion marker and all its files."""
    output = Path(output)
    for directory in output.iterdir() if output.is_dir() else ():
        info = completed(directory)
        if info is not None and all((directory / name).is_file() for name in WALL_CHECKPOINT_FILES):
            yield info["step"], directory


def latest_wall_checkpoint(output):
    """Return the complete WALL checkpoint with the highest step, or None."""
    ready = max(wall_checkpoints(output), default=None)
    return ready[1] if ready else None


def wall_recipe(recipe, cfg, marker, dataset, output, resume):
    """Fill WALL's recipe in place with RPS's training budget, data and output paths.

    Args:
        recipe: WALL's YAML recipe as a dict.
        cfg: The merged experiment configuration.
        marker: The dataset's export marker (its `layout` may override the DoF configuration).
        dataset: The WALL export directory.
        output: The run directory.
        resume: A checkpoint directory to resume, or None.

    Returns:
        dict: `recipe`.

    Raises:
        ValueError: If `policy.pretrained` is not a WALL weights file.
    """
    t, p = cfg["train"], cfg["policy"]
    init_kind = init_mode(cfg)
    scratch = init_kind == "scratch"
    hyperparams = recipe["hyperparams"]
    hyperparams.update(batch_size_per_gpu=t["batch_size"], gradient_accumulation_steps=t["gradient_accumulation"],
                       seed=t["seed"])
    hyperparams["optimizer"]["learning_rate"] = t["learning_rate"]
    for key in ("weight_decay", "max_grad_norm"):
        if key in t:
            hyperparams["optimizer"][key] = t[key]
    hyperparams["scheduler"].update(num_training_steps=t["max_steps"], num_warmup_steps=t["warmup_steps"])
    recipe["task"].update(action_horizon=p["horizon"], action_horizon_flow=p["horizon"])
    if "dof_config" in marker.get("layout", {}):
        layout = marker["layout"]
        recipe["task"].update(dof_config=dict(layout["dof_config"]), ar_dof_config=dict(layout["dof_config"]),
                              agent_pos_config=dict(layout["agent_pos_config"]))
    recipe["data"]["lerobot_config"].update(repo_id=str(dataset), root=str(dataset))
    recipe["data"]["norm_stats_path"] = str(output / "normalize.json")
    if "workers" in t:
        recipe["data"]["num_workers"] = t["workers"]
    recipe["logging"].update(save_interval=t["save_interval"], log_interval=t["log_interval"])
    recipe["checkpoint"]["save_path"] = str(output)
    # The pretrained policy and a checkpoint to resume are different inputs, but wall-x reads both from
    # checkpoint.resume_from: a weights file (.safetensors/.pth) initializes the model, while a directory
    # resumes a training checkpoint with its optimizer, scheduler and step
    # (FSDPTrainer._resume_from_single_file).
    init = require(p.get("pretrained"), "policy.pretrained") if init_kind == "pretrained" else None
    if init is not None and not str(init).endswith(WALL_WEIGHT_FILES):
        raise ValueError(f"policy.pretrained must be a WALL weights file (.safetensors or .pth), not {init}: wall-x "
                         "would resume a directory as a training checkpoint")
    recipe["checkpoint"]["resume_from"] = str(resume) if resume else init
    if scratch:
        recipe["model"]["pretrained_path"] = None  # No Qwen2.5-VL weights; processor and config stay.
    elif init_kind == "vlm":
        recipe["model"]["pretrained_path"] = str(Path(p["vlm"]).expanduser())
    return recipe


def lingbot_recipe(recipe, cfg, dataset, output):
    """Fill LingBot's recipe in place with RPS's initialization, normalization, budget, data and output.

    Returns:
        dict: `recipe`.
    """
    t, p = cfg["train"], cfg["policy"]
    init = init_mode(cfg)
    pretrained = str(Path(p["vlm"]).expanduser()) if init == "vlm" else require(p.get("pretrained"), "policy.pretrained")
    recipe["model"] = lingbot_model(recipe["model"], init != "pretrained", pretrained)
    recipe["data"]["norm_type"] = lingbot_norm_type(recipe["data"]["norm_type"], cfg["data"].get("normalization", "q01_q99"))
    recipe["train"]["chunk_size"] = p["horizon"]
    recipe["data"].update(train_path=str(dataset), data_name="rps", robot_config_root=str(output / "robot_configs"))
    if "workers" in t:
        recipe["data"]["num_workers"] = t["workers"]
    # Keep LingBot's FSDP and checkpoint settings, including the teacher architecture and resume fields.
    recipe["train"].update(output_dir=str(output), global_batch_size=t["global_batch_size"],
        max_steps=t["max_steps"], save_steps=t["save_interval"], micro_batch_size=t["batch_size"],
        lr=t["learning_rate"], seed=t["seed"], gradient_accumulation_steps=t["gradient_accumulation"])
    return recipe


def render(cfg, site, mode, output, checkpoint=None, host="0.0.0.0", port=7009, *, runtime_args=()):
    """Build the torchrun launch plan for WALL's or LingBot's trainer.

    Args:
        cfg: The merged experiment configuration; `policy.name` selects WALL or LingBot.
        site: The site configuration; its backend for the method names the checkout and Python.
        mode: Must be "train"; checkpoints are served by `rps serve --checkpoint`.
        output: Run directory for the recipes, checkpoints, statistics and experiment.json.
        checkpoint, host, port, runtime_args: Unused; part of the common launcher signature.

    Returns:
        dict: The launch plan (`argv`, `cwd`, `env`, `prepare`, and the statistics pass in `before`).

    Raises:
        ValueError: For serve mode, a dataset exported for the other method, or an unknown method.
        FileNotFoundError: If the dataset has no export marker.
    """
    family = cfg["policy"]["name"]
    if mode != "train":
        raise ValueError(f"Serve {family} checkpoints with `rps serve --checkpoint` (without --site)")
    settings, backend = cfg["upstream"][family], site_backend(site, family)
    repo, output = Path(backend["repo"]).expanduser().resolve(), Path(output).resolve()
    from robot_policy_suite.upstream.provenance import verify_checkout
    verify_checkout(repo, family)
    recipe = load(settings["config"])
    dataset = Path(settings["dataset"]).expanduser().resolve()
    marker = json.loads(export_marker(dataset).read_text())
    if marker["backend"] != family:
        raise ValueError(f"{dataset} is a {marker['backend']} export, not {family}")
    t = cfg["train"]
    python = backend["python"]
    torchrun = launcher(python, site["training"], t)
    rank = next(a.split("=", 1)[1] for a in torchrun if a.startswith("--node-rank="))
    lerobot_version = json.loads((dataset / "meta/info.json").read_text())["codebase_version"]
    env = cache_env(output)
    env.update({str(k): str(v) for k, v in backend.get("env", {}).items()})
    # The RPS source tree first, then the checkout and its src/ directory.
    env.update(PYTHONPATH=str(Path(__file__).resolve().parents[3]) + ":" + str(repo) + ":" + str(repo / "src"))
    entry = ["-m", "robot_policy_suite.methods._wall_lingbot.upstream_entry", "--trainer", family]
    init = init_mode(cfg)
    if init == "vlm":
        entry += ["--vlm-init", str(Path(cfg["policy"]["vlm"]).expanduser())]
    progress = ["--output", str(output), "--global-batch-size", str(t["global_batch_size"]),
                "--log-interval", str(t["log_interval"])]
    recipe_path = output / RECIPE.format(rank=rank)
    recipe = copy.deepcopy(recipe)
    files = {}  # Path -> YAML content written by prepare().
    before = []
    if family == "wall":
        files[recipe_path] = wall_recipe(recipe, cfg, marker, dataset, output, latest_wall_checkpoint(output))
        options = ["--video-decode-threads", str(settings.get("video_decode_threads", 1))]
        for key, flag in (("keep_checkpoint_every", "--keep-checkpoint-every"),
                          ("keep_last_checkpoints", "--keep-last-checkpoints")):
            value = t.get(key, KEEP_DEFAULTS[key])
            if value is not None:
                options += [flag, str(value)]
        argv = torchrun + entry + progress + options + ["wall_x/trainer/fsdp_trainer/train_fsdp.py", "--config",
                                                        str(recipe_path)]
        before = [[python, "-B", "-m", "robot_policy_suite.methods._wall_lingbot.stats", "--config", str(recipe_path)]]
        cwd = repo
    elif family == "lingbot":
        files[recipe_path] = lingbot_recipe(recipe, cfg, dataset, output)
        robot = load(dataset / "robot_configs/rps.yaml")
        robot["norm_stats"] = str(output / "normalize.json")
        files[output / "robot_configs/rps.yaml"] = robot
        entry += ["--lerobot-version", lerobot_version]
        scratch = ["--scratch"] if cfg["policy"].get("init", "pretrained") == "scratch" else []
        argv = torchrun + entry + progress + scratch + ["tasks/vla/train_lingbotvla.py", str(recipe_path)]
        stats_path = output / STATS_RECIPE.format(rank=rank)
        files[stats_path] = {k: recipe[k] for k in ("data", "train")}
        before = [[python, "-B", "-m", "robot_policy_suite.methods._wall_lingbot.stats", "--config", str(stats_path),
                   "--lingbot-version", lerobot_version]]
        cwd = output / "workdir"  # Created by private_workdir() in prepare().
    else:
        raise ValueError(f"No WALL/LingBot trainer for {family}")

    def prepare():
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".contract.lock").open("a") as lock:  # Nodes sharing the output take turns.
            fcntl.flock(lock, fcntl.LOCK_EX)
            experiment = cfg
            if family == "lingbot":
                # Record the serving assets relative to the run (see methods/lingbot/runtime.assets).
                experiment = copy.deepcopy(cfg)
                experiment["upstream"]["lingbot"]["dataset"] = str(dataset)
                experiment["upstream"]["lingbot"]["norm_stats"] = "normalize.json"
                experiment["upstream"]["lingbot"]["robot_config"] = "robot_configs/rps.yaml"
            write_json(output / "experiment.json", experiment)
            for path, content in files.items():
                rendered = yaml.safe_dump(content, sort_keys=False)
                # Leave identical files untouched, e.g. when another node already wrote them.
                if path.is_file() and path.read_text() == rendered:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(rendered)
            if family == "lingbot":
                private_workdir(repo, output)

    return dict(argv=argv, cwd=str(cwd), env=env, prepare=prepare, before=before,
                before_lock=str(output / ".stats.lock"))
