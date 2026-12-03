"""The `rps` command line: one `add_*` parser builder and one `cmd_*` handler per subcommand.

    prepare -> train      every method: the policy YAML selects the RPS training loop (ACT,
                          OpenVLA-OFT, π0/π0.5/SmolVLA fine-tuning) or the method's upstream trainer
                          (OpenPI, GR00T, WALL, LingBot, XR1); `prepare` writes the data it reads
    validate | export     check prepared data | convert it to an upstream format without training
    serve                 policy server on the GPU machine; with --site, it runs from the method's own
                          checkout and environment (GR00T)
    client                robot side: run your own robot script (--script) against `rps serve`
    backends              list the methods, their trainers and what was tested on a real robot

Robot controllers connect to `rps serve` with the ZMQ controller SDK (docs/controllers.md).
Handlers import heavy libraries (torch, model code) only when a command needs them.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

from robot_policy_suite.config import cache_env, experiment, load, require, use_cache_env
from robot_policy_suite.deployment import (
    DEFAULT_DEVICE,
    DEFAULT_HOST,
    DEFAULT_MAX_JOINT_STEP,
    DEFAULT_PORT,
    TRANSPORTS,
)

# Parsers ----------------------------------------------------------------------------------------

def add_options(group, options):
    """Add (flag, keyword arguments) pairs to `group` and return the attribute names they set."""
    return tuple(group.add_argument(flag, **kwargs).dest for flag, kwargs in options)


def add_experiment_command(sub, command, *, output=True, summary=None):
    """Add a subcommand that takes a task YAML and a policy YAML, and `--output` if `output` is set."""
    p = sub.add_parser(command, help=summary, description=summary)
    p.add_argument("--task", required=True, help="Task YAML: data sources, cameras, prompt, action space")
    p.add_argument("--policy", required=True, help="Policy YAML: model, trainer and training budget")
    if output:
        p.add_argument("--output", required=True)
    return p


def add_data(p):
    """Add the prepared-data options shared by `train` and `validate`."""
    p.add_argument("--data", help="`rps prepare` output directory")
    p.add_argument("--manifest", help="Instead of --data, for the RPS training loop: a prepared manifest.json")
    p.add_argument("--normalize", help="Instead of --data, for the RPS training loop: its normalize.json")


def add_prepare(sub):
    p = add_experiment_command(sub, "prepare", summary="Write the data the policy's trainer reads")
    p.add_argument("--max-samples", type=int, default=100000,
                   help="Maximum anchors sampled for ee6d20_anchor normalization statistics (default 100000)")


def add_export(sub):
    p = add_experiment_command(sub, "export", summary="Convert prepared data to an upstream trainer's format")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", help="Prepared manifest.json for LeRobot and GR00T, or for WALL/LingBot "
                                        "with one of the six joint or end-effector action spaces")
    src.add_argument("--source", help="Existing LeRobot export for WALL/LingBot with other action schemas")
    p.add_argument("--format", choices=("lerobot", "groot", "wall", "lingbot"), required=True)


def add_validate(sub):
    add_data(add_experiment_command(sub, "validate", output=False,
                                    summary="Check prepared data for the RPS training loop"))


def add_train(sub):
    p = add_experiment_command(sub, "train", summary="Train with the trainer the policy YAML selects")
    add_data(p)
    p.add_argument("--site", help="Site YAML: training.nodes and gpus_per_node, and for an upstream trainer "
                                  "backends.<method>.repo (required for upstream trainers)")
    r = p.add_mutually_exclusive_group()
    r.add_argument("--resume", help="RPS training loop: a step_* checkpoint to continue from")
    r.add_argument("--resume-latest", action="store_true", help="RPS training loop: continue from the newest "
                                                                "completed checkpoint in --output, if any")
    p.add_argument("--dry-run", action="store_true", help="Print the training command without running it")


def add_serve(sub):
    summary = "Serve a checkpoint to the robot"
    p = sub.add_parser("serve", help=summary, description=summary + (
        ". Transports: zmq (default) for the controller SDK any robot can use, openpi for MiBot's "
        "joint-space client (docs/controllers.md)."))
    p.add_argument("--checkpoint", help="A step_* directory or the upstream trainer's checkpoint (instead of "
                                        "--model); with --site, the method's own model bundle")
    p.add_argument("--host", help=f"Address to listen on (default {DEFAULT_HOST})")
    p.add_argument("--port", help=f"Port to listen on (default {DEFAULT_PORT})")
    p.add_argument("--dry-run", action="store_true", help="Print the server settings without starting it")
    runtime = p.add_argument_group("RPS runtime (default)")
    own = p.add_argument_group("site server (--site)",
                               "Run the server from the method's checkout and environment (GR00T)")
    p.set_defaults(runtime_options=add_options(runtime, [
        ("--config", dict(help="Deployment YAML naming models to serve (configs/deploy/example.yaml)")),
        ("--model", dict(help="Model name in the deployment YAML")),
        ("--experiment-dir", dict(help="Directory with the run's experiment.json, when it is not at or above "
                                       "the checkpoint")),
        ("--device", dict(help=f"Torch device (default {DEFAULT_DEVICE})")),
        ("--transport", dict(choices=TRANSPORTS, help=(
            "zmq (default): the controller SDK for any robot; "
            "openpi: MiBot's openpi client for joint-space checkpoints"))),
        ("--pretrained", dict(help="OpenVLA only: the base weights' location on this machine")),
        ("--record-dir", dict(help="Save the resized RGB frames and steps the model receives")),
        ("--client-tool-rotation", dict(metavar="JSON", help=(
            "3x3 rotation T, as JSON, when the robot reports end-effector orientations in another tool frame "
            "than the training data: R_robot = R_train @ T (default: the frames agree)"))),
        ("--max-joint-step", dict(type=float, metavar="RAD", help=(
            f"Reject joint-space plans that move an arm joint more than this per step "
            f"(default {DEFAULT_MAX_JOINT_STEP})"))),
    ]))
    add_options(own, [
        ("--site", dict(help="Site YAML with backends.<method>.repo and python")),
        ("--task", dict(help="Task YAML")),
        ("--policy", dict(help="Policy YAML selecting the server")),
        ("--output", dict(help="Required for GR00T site serving. Directory for download and compiler caches")),
    ])


def add_client(sub):
    summary = "Run your own robot script against rps serve"
    p = sub.add_parser("client", help=summary, description=(
        summary + ". Robot controllers can also connect directly with the ZMQ controller SDK "
                  "(docs/controllers.md)."))
    p.add_argument("--script", required=True, help="A robot script that reads MODEL_SERVER_HOST and "
                                                   "MODEL_SERVER_PORT and keeps its own camera and action handling")
    p.add_argument("--server-host", required=True, help="Address of rps serve")
    p.add_argument("--port", help=f"Port of rps serve (default {DEFAULT_PORT})")
    p.add_argument("--dry-run", action="store_true", help="Print the client settings without starting it")


def add_backends(sub):
    summary = "List the methods, their trainers and real-robot validation"
    sub.add_parser("backends", help=summary, description=summary)


def parser():
    """Build the `rps` argument parser."""
    cli = argparse.ArgumentParser(prog="rps", description="Train robot policies on your data and deploy them: "
                                                          "rps prepare -> rps train -> rps serve -> rps client")
    sub = cli.add_subparsers(dest="command", required=True, metavar="command")
    for add in (add_prepare, add_train, add_serve, add_client, add_backends, add_validate, add_export):
        add(sub)
    return cli


# Training ---------------------------------------------------------------------------------------

def cmd_prepare(args):
    """`rps prepare`: write the data the policy's trainer reads, then print the `rps train` command."""
    cfg = experiment(args.task, args.policy)
    from robot_policy_suite.backends import upstream_trainer
    from robot_policy_suite.data.prepared import prepare

    use_cache_env(args.output)
    output = prepare(cfg, args.output, args.max_samples)
    command = ["rps", "train", "--task", args.task, "--policy", args.policy, "--data", str(output)]
    train = cfg["train"]
    if upstream_trainer(cfg):
        command += ["--site", "SITE.yaml"]
    # Several rank shares, or a global batch larger than one device's batch x accumulation, need
    # several devices, which a site YAML allocates.
    elif (len(train.get("rank_batch_sizes", ())) > 1
          or train.get("global_batch_size", 1) > train.get("batch_size", 1) * train.get("gradient_accumulation", 1)):
        command += ["--site", "<site.yaml>"]
        print("These batch settings require multiple devices. Replace <site.yaml> with your site YAML.")
    print("Train with:\n  " + shlex.join([*command, "--output", "RUN_DIR"]))


def rps_data(cfg, args):
    """Return (manifest.json, normalize.json) for the RPS training loop, from --data or the explicit flags."""
    if args.data:
        from robot_policy_suite.data.prepared import locate
        found = locate(cfg, args.data)
        return found["manifest"], found["normalize"]
    if not (args.manifest and args.normalize):
        raise ValueError(f"{cfg['policy']['name']} trains with the RPS training loop; pass --data with the "
                         "`rps prepare` output")
    return args.manifest, args.normalize


def cmd_validate(args):
    """`rps validate`: check prepared data for the RPS training loop and print the report as JSON."""
    cfg = experiment(args.task, args.policy)
    from robot_policy_suite.backends import upstream_trainer
    if upstream_trainer(cfg):
        raise ValueError(f"{cfg['policy']['name']} trains with its upstream trainer; `rps validate` checks data "
                         "for the RPS training loop")
    from robot_policy_suite.data.prepared import check
    print(json.dumps(check(cfg, *rps_data(cfg, args)), indent=2))


def cmd_train(args):
    """Train with the RPS training loop or the method's upstream trainer, whichever the policy YAML selects."""
    cfg = experiment(args.task, args.policy)
    from robot_policy_suite.backends import upstream_trainer

    uses_upstream = upstream_trainer(cfg)
    site = None
    if args.site:
        if uses_upstream:
            from robot_policy_suite.upstream.launch import load_site
            site = load_site(args.site, cfg["policy"]["name"])
        else:
            site = load(args.site)
    if uses_upstream:
        return train_upstream(cfg, args, site)
    manifest, normalize = rps_data(cfg, args)
    from robot_policy_suite.training.resume import latest_checkpoint

    resume = args.resume
    if args.resume_latest:
        # None starts a fresh run, so the same command both launches a run and restarts it after a
        # preemption that came before the first checkpoint; latest_checkpoint prints where it looked.
        resume = latest_checkpoint(args.output, report_empty="LOCAL_RANK" not in os.environ)
    # torchrun (or another launcher) sets LOCAL_RANK in each worker. Outside a worker, --site
    # relaunches this command as torchrun workers.
    if site is not None and "LOCAL_RANK" not in os.environ:
        from robot_policy_suite.upstream.distributed import launcher
        from robot_policy_suite.upstream.launch import launch
        worker = ["-m", "robot_policy_suite.cli", "train", "--task", args.task, "--policy", args.policy,
                  "--manifest", manifest, "--normalize", normalize, "--output", args.output]
        worker += ["--resume", args.resume] if args.resume else []
        worker += ["--resume-latest"] if args.resume_latest else []
        plan = dict(argv=launcher(sys.executable, site["training"], cfg["train"],
                                  rps_training_loop=True) + worker,
                    cwd=os.getcwd(), env=cache_env(args.output))
        return launch(plan, execute=not args.dry_run)
    if args.dry_run:
        print(json.dumps(dict(trainer="rps", policy=cfg["policy"]["name"], manifest=manifest, normalize=normalize,
                              output=args.output, resume=resume), indent=2))
        return
    # Point the download and compiler caches at the run before importing torch or model libraries.
    use_cache_env(args.output)
    from robot_policy_suite.training.loop import train
    train(cfg, manifest, normalize, args.output, resume)


def upstream_data(cfg, args):
    """Point `upstream.<method>` at the prepared data and check that every path the trainer reads is set.

    Raises:
        ValueError: If --manifest/--normalize are given, or a required path is missing.
    """
    from robot_policy_suite.data.prepared import locate
    name = cfg["policy"]["name"]
    if args.manifest or args.normalize:
        raise ValueError(f"{name} trains with its upstream trainer; pass --data with the `rps prepare` output "
                         "instead of --manifest/--normalize")
    if name in ("pi0", "pi05"):
        from robot_policy_suite.methods.pi import prepared_inputs
        keys = [key for key, _ in prepared_inputs(cfg)]
    elif name in ("groot", "wall", "lingbot"):
        keys = ["dataset"]
    elif name == "xr1":
        keys = ["data_config"]
    else:
        return
    if args.data:
        cfg.setdefault("upstream", {}).setdefault(name, {}).update(locate(cfg, args.data))
    upstream = cfg.get("upstream", {}).get(name, {})
    for key in keys:
        try:
            require(upstream.get(key), f"upstream.{name}.{key}")
        except ValueError as error:
            raise ValueError(f"{error}; or pass --data with the `rps prepare` output") from None
    if name in ("wall", "lingbot"):
        require(upstream.get("config"), f"upstream.{name}.config (the training recipe, e.g. "
                                        f"configs/upstream/{name}.yaml)")


def train_upstream(cfg, args, site):
    """Build the upstream trainer's launch plan from the site YAML, then replace this process with it."""
    name = cfg["policy"]["name"]
    if args.resume or args.resume_latest:
        raise ValueError(f"{name}'s upstream trainer manages its own checkpoints; the --resume options are for "
                         "the RPS training loop")
    if site is None:
        raise ValueError(f"{name} trains with its upstream trainer; pass --site with backends.{name}.repo/python and "
                         "training.nodes/gpus_per_node (envs/setup.sh prints the backends entry)")
    upstream_data(cfg, args)
    from robot_policy_suite.upstream.launch import launch, render
    return launch(render(cfg, site, "train", args.output), execute=not args.dry_run)


def cmd_export(args):
    """`rps export`: convert prepared data to the LeRobot, GR00T, WALL or LingBot format."""
    cfg = experiment(args.task, args.policy)
    use_cache_env(Path(args.output).resolve().parent)
    from robot_policy_suite.data import spaces
    schema = cfg["data"]["action_schema"]
    if args.format in {"wall", "lingbot"} and spaces.is_space(schema):
        if not args.manifest:
            raise ValueError(f"--format {args.format} with data.action_schema={schema!r} needs a prepared --manifest")
        from robot_policy_suite.data.export.wall_lingbot_spaces import export
        print(export(cfg, args.manifest, args.output, args.format))
    elif args.format in {"wall", "lingbot"}:
        if not args.source:
            raise ValueError(f"--format {args.format} with data.action_schema={schema!r} needs an existing LeRobot "
                             "export passed as --source")
        from robot_policy_suite.data.export.wall_lingbot import export
        print(export(args.source, args.output, args.format))
    else:
        if not args.manifest:
            raise ValueError(f"--format {args.format} with data.action_schema={schema!r} needs a prepared --manifest")
        if args.format == "lerobot":
            from robot_policy_suite.data.export.lerobot import export
        else:
            from robot_policy_suite.data.export.groot import export
        print(export(cfg, args.manifest, args.output))


# Serving and robot client -----------------------------------------------------------------------

def serve_site(args):
    """Build the method's server launch plan from the site YAML, then replace this process with it."""
    missing = [f"--{name}" for name in ("task", "policy", "checkpoint") if not getattr(args, name)]
    if missing:
        raise ValueError(f"serve --site also needs {', '.join(missing)}")
    cfg = experiment(args.task, args.policy)
    method = cfg["policy"]["name"]
    runtime_args = []
    for name in args.runtime_options:
        value = getattr(args, name)
        if value is None:
            continue
        if name in {"experiment_dir", "record_dir"}:
            value = Path(value).expanduser().resolve()
        runtime_args.extend(("--" + name.replace("_", "-"), str(value)))
    from robot_policy_suite.upstream.launch import launch, load_site, render
    options = {"runtime_args": runtime_args} if runtime_args else {}
    plan = render(cfg, load_site(args.site, method), "serve", args.output, args.checkpoint, args.host or DEFAULT_HOST,
                  int(DEFAULT_PORT if args.port is None else args.port), **options)
    return launch(plan, execute=not args.dry_run)


def cmd_serve(args):
    """`rps serve`: serve a checkpoint with the RPS runtime, or launch the method's own server (--site)."""
    if args.site:
        return serve_site(args)
    from robot_policy_suite.deployment import serve_settings
    server, options = serve_settings(args)
    if args.dry_run:
        print(json.dumps(dict(server=server, **options), indent=2))
        return
    from robot_policy_suite.serve.runtime import find_experiment_dir
    directory = find_experiment_dir(options["checkpoint"], options["experiment_dir"])
    # Same cache placement as training, keeping caches the deployment already points elsewhere.
    use_cache_env(directory, keep_existing=True)
    from robot_policy_suite.serve.server import serve
    return serve(**options)


def cmd_client(args):
    """Run an existing robot script against the server; it keeps its own camera, action and prompt handling."""
    from robot_policy_suite.client.script import plan
    from robot_policy_suite.upstream.launch import launch
    return launch(plan(args.script, args.server_host, int(DEFAULT_PORT if args.port is None else args.port)),
                  execute=not args.dry_run)


def cmd_backends(args):
    """`rps backends`: print each method's trainer, serving support and real-robot validation as JSON."""
    from robot_policy_suite.backends import available

    def trainer(b):
        if b.build_training and b.upstream_launcher:
            return "RPS training loop or upstream trainer (policy.engine)"
        if b.build_training:
            return "rps"
        return "upstream" if b.upstream_launcher else "serving only"

    def serving(b):
        loads = (["RPS training loop checkpoints"] if b.load_runtime else []) + (
            ["upstream trainer checkpoints"] if b.load_upstream_runtime else [])
        return "rps serve: " + " and ".join(loads) if loads else None

    print(json.dumps([dict(name=b.name, description=b.description, trainer=trainer(b), serving=serving(b),
                           robot_verified=b.robot_verified or None, notes=b.notes or None)
                      for b in available()], indent=2, ensure_ascii=False))


COMMANDS = {
    "backends": cmd_backends,
    "prepare": cmd_prepare,
    "export": cmd_export,
    "validate": cmd_validate,
    "train": cmd_train,
    "serve": cmd_serve,
    "client": cmd_client,
}


def main(argv=None):
    """Run the `rps` command line with `argv` (default: `sys.argv[1:]`)."""
    args = parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
