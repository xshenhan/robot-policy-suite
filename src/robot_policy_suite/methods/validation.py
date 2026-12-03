"""Experiment checks shared by several methods; each method's `validate` composes them.

`rps_loop` and `upstream` are the entry points: together they cover everything a method needs when it
trains with the RPS training loop or with a named upstream trainer. Method-specific checks (supported
action spaces, horizons, models) live in the method's own `validate`. This module avoids heavyweight
imports because `rps` runs these checks before any model library is loaded.
"""
from robot_policy_suite.config import require
from robot_policy_suite.data.actions import dimensions
from robot_policy_suite.training import options

# XR1 predicts 30-step action chunks; xr1_arms_delta14 data keeps that horizon so that other methods
# trained on it stay comparable with XR1.
XR1_ARMS_HORIZON = 30


def init_mode(cfg):
    """Return and check the weight initialization selected by `policy.init`.

    The modes are `pretrained` (a robot-pretrained policy), `vlm` (VLM weights from `policy.vlm`,
    every action module randomly initialized) and `scratch` (every weight randomly initialized).

    Returns:
        str: One of "pretrained", "vlm" or "scratch"; defaults to "pretrained".

    Raises:
        ValueError: If `policy.init` is unknown, or `policy.vlm` is missing for the `vlm` mode.
    """
    init = cfg["policy"].get("init", "pretrained")
    if init not in ("pretrained", "vlm", "scratch"):
        raise ValueError("policy.init must be pretrained, vlm or scratch")
    if init == "vlm":
        require(cfg["policy"].get("vlm"), "policy.vlm")
    return init


def action_chunks(cfg):
    """Check the action-chunk settings: a known action space, one observation frame, and
    `policy.execution_horizon` within [1, `policy.horizon`]."""
    p, schema = cfg["policy"], cfg["data"].get("action_schema")
    dimensions(schema)
    init_mode(cfg)
    if p["n_obs_steps"] != 1 or not 1 <= p["execution_horizon"] <= p["horizon"]:
        raise ValueError("Use one observation (policy.n_obs_steps: 1) and execution_horizon within [1, horizon]")
    if schema == "xr1_arms_delta14" and p["horizon"] != XR1_ARMS_HORIZON:
        raise ValueError(f"xr1_arms_delta14 keeps XR1's {XR1_ARMS_HORIZON}-step action chunks; set policy.horizon: "
                         f"{XR1_ARMS_HORIZON}")


def rectified_videos(cfg):
    """Require rectified episode videos, since trainers read the videos as stored."""
    if cfg["data"].get("rectify", False):
        raise ValueError("Training reads rectified (pinhole) videos; prepare them rectified and set data.rectify: false")


def rps_loop(cfg):
    """Check an experiment that trains with the RPS training loop (`training/loop.py`).

    Raises:
        ValueError: If a training option is unsupported, inconsistent with the chosen scheduler, or a
            required model path is missing.
    """
    from robot_policy_suite.backends import get
    action_chunks(cfg)
    rectified_videos(cfg)
    t = cfg["train"]
    options.check(t, "rps", options.EMA_KEYS if get(cfg["policy"]["name"]).use_ema else ())
    if (t.get("sampling") or "uniform") not in ("uniform", "epochs"):
        raise ValueError(f"train.sampling must be uniform or epochs, not {t['sampling']!r}")
    scheduler = t.get("scheduler") or "cosine"
    if scheduler not in ("cosine", "multistep"):
        raise ValueError(f"train.scheduler must be cosine or multistep, not {t['scheduler']!r}")
    if scheduler == "multistep" and not t.get("decay_milestones"):
        raise ValueError("train.scheduler: multistep needs train.decay_milestones (optimizer steps)")
    unused = sorted({"cosine": {"decay_milestones", "decay_gamma"}, "multistep": {"cosine_min_ratio", "warmup_steps"}}[scheduler] & set(t))
    if unused:
        raise ValueError(f"train.scheduler {scheduler} does not read train.{', train.'.join(unused)}")
    p = cfg["policy"]
    if p["name"] == "act":
        for key in ("backbone_repo", "backbone_weights"):
            if key in p:
                require(p[key], f"policy.{key}")
        if p.get("language", True):
            require(p.get("text_encoder"), "policy.text_encoder")


def upstream(cfg, trainer):
    """Check an experiment that trains with an upstream trainer.

    Args:
        cfg: The merged experiment configuration.
        trainer: A trainer name from `training/options.TRAINERS`.
    """
    action_chunks(cfg)
    rectified_videos(cfg)
    options.check(cfg["train"], trainer)
    policy = cfg["policy"]
    # GR00T always starts from a pretrained checkpoint, and LingBot does unless it starts from the VLM;
    # the other trainers need one only for policy.init: pretrained.
    if trainer == "groot" or (trainer == "lingbot" and policy.get("init", "pretrained") != "vlm") or policy.get("init", "pretrained") == "pretrained":
        require(policy.get("pretrained"), "policy.pretrained")
