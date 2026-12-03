"""Method registration for WALL-OSS-0.5.

Training uses WALL's own FSDP trainer (launched by `methods._wall_lingbot`); `runtime` serves its
checkpoints in `rps serve`.
"""
from robot_policy_suite.backends import Backend


def validate(cfg):
    """Check a WALL-OSS experiment: upstream-trainer options and a supported action space."""
    from robot_policy_suite.data import spaces
    from robot_policy_suite.data.actions import SCHEMA
    from robot_policy_suite.methods.validation import upstream
    upstream(cfg, "wall")
    if cfg["data"]["action_schema"] != SCHEMA and not spaces.is_space(cfg["data"]["action_schema"]):
        raise ValueError("WALL trains on ee6d20_anchor or a joint/end-effector space")


BACKEND = Backend(
    "wall", "WALL-OSS-0.5",
    load_upstream_runtime=f"{__name__}.runtime:load_upstream_runtime",
    upstream_launcher="robot_policy_suite.methods._wall_lingbot.launch:render",
    validate=validate,
    robot_verified="WALL's own trainer and rps serve across all six joint and end-effector spaces",
)
