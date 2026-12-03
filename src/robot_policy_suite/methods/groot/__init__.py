"""Method registration for NVIDIA GR00T N1.7.

Training uses GR00T's own trainer (`launch`, `upstream_entry`); `runtime` serves its checkpoints in
`rps serve`.
"""
from robot_policy_suite.backends import Backend


def validate(cfg):
    """Check a GR00T experiment: upstream-trainer options, a supported action space and a 40-step horizon."""
    from robot_policy_suite.data import spaces
    from robot_policy_suite.data.actions import SCHEMA
    from robot_policy_suite.methods.validation import upstream
    upstream(cfg, "groot")
    schema = cfg["data"]["action_schema"]
    if (schema != SCHEMA and not spaces.is_space(schema)) or cfg["policy"]["horizon"] != 40:
        raise ValueError("GR00T N1.7 requires ee6d20_anchor or a joint/end-effector space and a 40-frame horizon")


BACKEND = Backend(
    "groot", "NVIDIA GR00T N1.7",
    load_upstream_runtime=f"{__name__}.runtime:load_upstream_runtime",
    upstream_launcher=f"{__name__}.launch:render",
    validate=validate,
    robot_verified="GR00T's own trainer and rps serve across all six joint and end-effector spaces",
)
