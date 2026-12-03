"""Method registration for LingBot-VLA 2.0.

Training uses LingBot's own FSDP2 trainer (launched by `methods._wall_lingbot`); `export` converts its
checkpoints and `runtime` serves them in `rps serve`.
"""
from robot_policy_suite.backends import Backend


def validate(cfg):
    """Check a LingBot experiment: upstream-trainer options and a supported action space."""
    from robot_policy_suite.data import spaces
    from robot_policy_suite.data.actions import SCHEMA
    from robot_policy_suite.methods.validation import upstream
    upstream(cfg, "lingbot")
    if cfg["data"]["action_schema"] != SCHEMA and not spaces.is_space(cfg["data"]["action_schema"]):
        raise ValueError("LingBot trains on ee6d20_anchor or a joint/end-effector space")


BACKEND = Backend(
    "lingbot", "LingBot-VLA 2.0",
    load_upstream_runtime=f"{__name__}.runtime:load_upstream_runtime",
    upstream_launcher="robot_policy_suite.methods._wall_lingbot.launch:render",
    validate=validate,
    robot_verified="LingBot's own trainer and rps serve across all six joint and end-effector spaces",
)
