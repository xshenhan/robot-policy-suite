"""Helpers that build the records `rps prepare` would write, so tests can skip data preparation."""

from robot_policy_suite.data import actions, manifest


def export_contract(cfg):
    """Return the data contract a checkpoint trained with `cfg` would carry.

    Args:
        cfg: Run configuration with `task`, `data` and `policy` sections.

    Returns:
        The contract dict; `image_size` is included for every policy except XR1.
    """
    data = cfg["data"]
    contract = dict(task=cfg["task"], action_schema=data.get("action_schema", actions.SCHEMA),
                    cameras=data.get("cameras"), fps=data.get("fps"))
    if cfg["policy"]["name"] != "xr1":
        contract["image_size"] = list(data.get("image_size", [224, 224]))
    return contract


def manifest_record(cfg, **overrides):
    """Return the prepared-data manifest record for `cfg`.

    Args:
        cfg: Run configuration with `task`, `prompt`, `data` and `policy` sections.
        **overrides: Top-level fields that replace the computed ones.

    Returns:
        The manifest record dict.
    """
    data = cfg["data"]
    selection = dict(data, image_size=data.get("image_size", [224, 224]))
    if manifest.trainer_allows_short_episodes(cfg):
        selection.pop("tail_policy", None)
    record = dict(schema_version=1, task=cfg["task"], prompt=cfg["prompt"],
                  action_schema=data.get("action_schema", actions.SCHEMA),
                  cameras=data.get("cameras"), fps=data.get("fps"), horizon=cfg["policy"]["horizon"],
                  selection=selection)
    return dict(record, **overrides)
