"""Method registration for Hugging Face SmolVLA, fine-tuned by the RPS training loop and served by RPS.

This package only registers the method: SmolVLA shares its model module with LeRobot's π0 and π0.5
(`methods._lerobot_vla.model`) and has no upstream trainer in RPS.
"""
from robot_policy_suite.backends import Backend


def validate(cfg):
    """Check a SmolVLA experiment; only the RPS training loop is supported."""
    from robot_policy_suite.methods._lerobot_vla import validate as lerobot_vla
    if cfg["policy"].get("engine", "rps") != "rps":
        raise ValueError("SmolVLA trains only with the RPS training loop; remove policy.engine")
    lerobot_vla(cfg)


# LeRobot's SmolVLA keeps VLM layers beyond num_vlm_layers that never reach the loss, hence
# find_unused_parameters for DDP.
BACKEND = Backend(
    "smolvla", "Hugging Face SmolVLA",
    build_training="robot_policy_suite.methods._lerobot_vla.model:build_training",
    load_runtime="robot_policy_suite.methods._lerobot_vla.model:load_runtime",
    validate=validate, find_unused_parameters=True,
    robot_verified="RPS training loop and rps serve across all six joint and end-effector spaces",
)
