"""Method registration for XR1, trained with its upstream trainer.

- `launch`: launch plans for `rps train --site`;
- `upstream_entry`: runs XR1's tools/train.py and writes checkpoint commit markers;
- `datamodule`: XR1 data modules that read `rps prepare` output (`robot_policy_suite.data.xr1_native`);
- `runtime`: the `rps serve` runtime for XR1 checkpoints, with `prefill` (CUDA-graph VLM prefill).
"""

from robot_policy_suite.backends import Backend


def validate_action_schema(schema):
    """Raise ValueError unless `schema` is XR1's native schema or a joint/end-effector space."""
    from robot_policy_suite.data import spaces, xr1

    if schema != xr1.SCHEMA and not spaces.is_space(schema):
        raise ValueError(f"XR1 does not support data.action_schema {schema!r}. "
                         f"Set it to {xr1.SCHEMA} or one of {', '.join(spaces.SCHEMAS)}.")


def validate(cfg):
    """Check an XR1 experiment: the action schema, when set, and XR1's training options."""
    from robot_policy_suite.training.options import check

    data = cfg.get("data", {})
    if "action_schema" in data:
        validate_action_schema(data["action_schema"])
    check(cfg["train"], "xr1")

BACKEND = Backend(
    "xr1", "XR1",
    load_upstream_runtime=f"{__name__}.runtime:load_upstream_runtime",
    upstream_launcher=f"{__name__}.launch:render",
    validate=validate,
    robot_verified="XR1's own trainer and rps serve across XR1 native and all six joint/end-effector spaces",
)
