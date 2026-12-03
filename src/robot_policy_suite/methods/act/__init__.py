"""Method registration for Re3Sim ACT, trained by the RPS training loop and served by RPS (`model`)."""
from robot_policy_suite.backends import Backend

BACKEND = Backend(
    "act", "Re3Sim ACT",
    build_training=f"{__name__}.model:build_training",
    load_runtime=f"{__name__}.model:load_runtime",
    validate="robot_policy_suite.methods.validation:rps_loop",
    robot_verified="RPS training loop and rps serve across all six joint and end-effector spaces",
)
