"""Method registration for OpenVLA-OFT, trained by the RPS training loop and served by RPS (`model`)."""
from robot_policy_suite.backends import Backend


def validate(cfg):
    """Check an OpenVLA-OFT experiment for the RPS training loop."""
    from robot_policy_suite.config import require
    from robot_policy_suite.methods.validation import rps_loop
    rps_loop(cfg)
    if cfg["train"]["workers"] != 0:
        raise ValueError("OpenVLA-OFT's processor runs in the training process; set train.workers: 0")

    require(cfg["policy"].get("pretrained"), "policy.pretrained")


BACKEND = Backend(
    "openvla", "OpenVLA-OFT",
    build_training=f"{__name__}.model:build_training",
    load_runtime=f"{__name__}.model:load_runtime",
    validate=validate, autocast_bf16=True, find_unused_parameters=True,
    robot_verified="RPS training loop and rps serve (pretrained and VLM-initialized checkpoints)",
)
