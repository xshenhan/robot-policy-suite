"""Shared support for LeRobot's π0, π0.5 and SmolVLA on the RPS training loop; a helper, not a method.

`model` builds these models for training and serving; the `pi` and `smolvla` packages register the
methods. The leading underscore marks a package of shared code that defines no backend.
"""


def validate(cfg):
    """Check an experiment that trains π0, π0.5 or SmolVLA (LeRobot models) with the RPS training loop."""
    from robot_policy_suite.methods.validation import rps_loop
    policy = cfg["policy"]
    rps_loop(cfg)
    validate_model_paths(policy)


def validate_model_paths(policy):
    """Require `policy.pretrained`, and `policy.tokenizer` when one is configured."""
    from robot_policy_suite.config import require

    require(policy.get("pretrained"), "policy.pretrained")
    if policy.get("tokenizer"):
        require(policy["tokenizer"], "policy.tokenizer")
