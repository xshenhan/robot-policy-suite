"""Write the data a policy's trainer reads (`rps prepare`) and locate it again (`rps train --data`).

`rps prepare` is the supported way to produce training data; `rps export` and the module
command lines (`python -m robot_policy_suite.data.<module>`) run single steps of it by hand.
One prepared directory holds everything for one task and trainer:

    manifest.json, normalize.json   the RPS training loop (ACT, OpenVLA-OFT, LeRobot π0/π0.5/SmolVLA)
    manifest.json                   OpenPI JAX on ee6d20_anchor / xr1_arms_delta14 ([N, 112] arrays)
    manifest.json                   OpenPI (JAX or PyTorch) on joint/end-effector spaces
    groot/                          GR00T's LeRobot layout
    lerobot/                        canonical LeRobot export (OpenPI PyTorch, and the WALL/LingBot source)
    wall/, lingbot/                 WALL and LingBot datasets
    xr1/                            XR1's JSON episodes and data configs
    PREPARED.json                   what was written, so `rps train` can find it

Trainers that read fixed camera names are checked before anything is written (`check_cameras`).
"""
from __future__ import annotations

import json
from pathlib import Path

from robot_policy_suite.config import write_json
from robot_policy_suite.data import spaces
from robot_policy_suite.data.actions import SCHEMA

MARKER = "PREPARED.json"
REPREPARE = "rerun rps prepare into a new directory"  # remedy quoted in error messages
CAMERAS = ("ego", "wrist_left", "wrist_right")  # the camera names OpenPI, LingBot and XR1 read


def engine(cfg):
    """Return `policy.engine`, the trainer a π0/π0.5 experiment uses (None for other methods)."""
    return cfg.get("policy", {}).get("engine")


def inputs(cfg):
    """Return what the selected trainer reads, as `(key, kind)` pairs.

    `key` is the `upstream.<method>` config key, or the RPS training loop's argument; `kind` is
    the prepared data kind, as keyed in `PREPARED.json`.

    Raises:
        ValueError: If the method has no trainer that reads `rps prepare` data.
    """
    from robot_policy_suite.backends import upstream_trainer
    name = cfg["policy"]["name"]
    if not upstream_trainer(cfg):
        return [("manifest", "manifest"), ("normalize", "normalize")]
    if name == "groot":
        return [("dataset", "groot")]
    if name in ("wall", "lingbot"):
        return [("dataset", name)]
    if name == "xr1":
        return [("data_config", "xr1")]
    if name in ("pi0", "pi05"):
        from robot_policy_suite.methods.pi import prepared_inputs  # defined by the π0/π0.5 engine table
        return prepared_inputs(cfg)
    raise ValueError(f"{name} has no upstream trainer that reads `rps prepare` data")


def require_supported_inputs(cfg):
    """Return `inputs(cfg)`, raising an error that points to the method's own preparation if unsupported."""
    try:
        return inputs(cfg)
    except ValueError as exc:
        method = cfg["policy"]["name"]
        raise ValueError(f"RPS does not prepare data for {method}; use its own preparation and "
                         "`rps train` without --data") from exc


def check_cameras(cfg):
    """Fail before preparing when the trainer reads fixed camera names that `data.cameras` does not have."""
    name, cameras = cfg["policy"]["name"], cfg["data"].get("cameras")
    if cameras is None:
        return  # an unset data.cameras fails in the manifest step with its own message
    if name == "lingbot":
        from robot_policy_suite.data.export.wall_lingbot import check_lingbot_cameras
        check_lingbot_cameras(cameras)
    elif name == "xr1" or str(engine(cfg)).startswith("openpi"):
        # XR1's prompt shows the views in this order; OpenPI maps each name to its own image key.
        trainer, exact = ("XR1", True) if name == "xr1" else ("OpenPI", False)
        if (list(cameras) != list(CAMERAS)) if exact else (sorted(cameras) != sorted(CAMERAS)):
            raise ValueError(f"{trainer} reads exactly the cameras {', '.join(CAMERAS)}"
                             f"{' (in this order)' if exact else ''}; data.cameras is {list(cameras)}. Name the "
                             "cameras so in the episodes' `observations` and in data.cameras (docs/data.md#cameras)")


def prepare(cfg, output, max_samples=100000):
    """Write the selected trainer's data to a new `output` directory and describe it in `PREPARED.json`.

    Args:
        cfg: Resolved experiment config.
        output: New (or empty, apart from a `cache` directory) output directory.
        max_samples: Largest number of anchors sampled for `ee6d20_anchor` statistics.

    Returns:
        The resolved output directory.

    Raises:
        ValueError: If the trainer is unsupported or its cameras do not match `data.cameras`.
        FileExistsError: If `output` already holds files.
    """
    from robot_policy_suite.data.manifest import validate_source_paths

    needed = {kind for _, kind in require_supported_inputs(cfg)}
    validate_source_paths(cfg["data"])
    check_cameras(cfg)
    output = Path(output).resolve()
    if output.exists() and any(child.name != "cache" or not child.is_dir() for child in output.iterdir()):
        raise FileExistsError(f"{output} already holds files; use a new output directory")
    _prepare(cfg, output, max_samples, needed)
    return output


def _prepare(cfg, output, max_samples, needed):
    """Write each data kind in `needed` to `output`, then `PREPARED.json`."""
    name, schema = cfg["policy"]["name"], cfg["data"].get("action_schema", SCHEMA)
    files, recorded = {}, schema
    if "xr1" in needed:
        files["xr1"] = prepare_xr1(cfg, schema, output / "xr1")
    elif engine(cfg) == "openpi_jax" and not spaces.is_space(schema):
        files["manifest"] = prepare_openpi_arrays(cfg, output)
        if schema != SCHEMA or cfg["data"].get("reference") is not None:
            # Full XR1 arrays serve both action spaces, so PREPARED.json pins none.
            recorded = None
    else:
        files.update(prepare_rps(cfg, output, "normalize" in needed, max_samples))
        manifest = output / files["manifest"]
        if "groot" in needed:
            from robot_policy_suite.data.export.groot import export
            export(cfg, manifest, output / "groot")
            files["groot"] = "groot"
        if "lerobot" in needed or (needed & {"wall", "lingbot"} and schema == SCHEMA):
            # The canonical LeRobot export, which WALL and LingBot convert for ee6d20_anchor.
            from robot_policy_suite.data.export.lerobot import export
            export(cfg, manifest, output / "lerobot")
            files["lerobot"] = "lerobot"
        for kind in sorted(needed & {"wall", "lingbot"}):
            if schema == SCHEMA:
                from robot_policy_suite.data.export.wall_lingbot import export
                export(output / "lerobot", output / kind, kind)
            else:
                from robot_policy_suite.data.export.wall_lingbot_spaces import export
                export(cfg, manifest, output / kind, kind)
            files[kind] = kind
    write_json(output / MARKER, dict(version=2, policy=name, engine=engine(cfg),
                                     action_schema=recorded, files=files))


def prepare_openpi_arrays(cfg, output):
    """Write a manifest of compiled `[N, 112]` arrays for OpenPI JAX with ee6d20_anchor or xr1_arms_delta14.

    Both action spaces use the same layout (`data.openpi.OpenPIDataset`). Without the parity gate,
    ee6d20_anchor fills only the pose slots. Setting `data.reference` opts into the XR1 parity
    gate (`data.prepare_aligned`) instead.

    Returns:
        The manifest's file name within `output`.
    """
    from robot_policy_suite.data import xr1
    from robot_policy_suite.data.manifest import create
    if cfg["data"].get("reference") is not None:
        from robot_policy_suite.data.prepare_aligned import prepare as prepare_aligned
        prepare_aligned(cfg, output)
        return "manifest.json"
    arrays = dict(cfg, data=dict(cfg["data"], action_schema=xr1.SCHEMA, compile_arrays=True))
    output.mkdir(parents=True, exist_ok=True)
    manifest = create(arrays, output / "manifest.json", cfg["policy"]["horizon"],
                      pose_only=cfg["data"].get("action_schema", SCHEMA) == SCHEMA)
    print(f"Prepared {len(manifest['episodes'])} episodes, {manifest['total_frames']} frames")
    return "manifest.json"


def prepare_rps(cfg, output, statistics, max_samples):
    """Write the manifest and, if `statistics`, the `normalize.json` of the RPS training loop.

    Returns:
        The written files keyed by data kind, relative to `output`.
    """
    from robot_policy_suite.data.manifest import create, trainer_allows_short_episodes
    from robot_policy_suite.data.normalize import compute
    output.mkdir(parents=True, exist_ok=True)
    manifest = create(cfg, output / "manifest.json", cfg["policy"]["horizon"],
                      allow_short=trainer_allows_short_episodes(cfg))
    files = dict(manifest="manifest.json")
    if statistics:
        compute(output / "manifest.json", output / "normalize.json", cfg["policy"]["horizon"], max_samples,
                cfg["train"]["seed"])
        files["normalize"] = "normalize.json"
    print(f"Prepared {len(manifest['episodes'])} episodes, {manifest['total_frames']} frames")
    return files


def prepare_xr1(cfg, schema, output):
    """Write XR1's own episode layout and data config (`data.xr1_native.prepare_task`).

    Returns:
        The data config's path relative to the prepared directory.
    """
    from robot_policy_suite.data.xr1_native import prepare_task
    prepare_task(cfg, schema, output)
    return f"xr1/configs/{schema}.yaml"


def locate(cfg, prepared):
    """Return the paths in `prepared` of what the selected trainer reads, keyed as in `inputs`.

    Raises:
        ValueError: If `PREPARED.json` is missing, records another action space, or lacks a
            data kind the trainer needs.
    """
    prepared = Path(prepared).expanduser().resolve()
    marker_path = prepared / MARKER
    marker = json.loads(marker_path.read_text()) if marker_path.is_file() else {}
    if not marker:
        raise ValueError(f"{marker_path} is missing; run rps prepare")
    schema = cfg["data"].get("action_schema", SCHEMA)
    if marker.get("action_schema") not in (None, schema):
        raise ValueError(f"{marker_path} records data.action_schema={marker['action_schema']!r}, expected {schema!r}; "
                         f"{REPREPARE}")
    needed = inputs(cfg)
    missing = [kind for _, kind in needed if kind not in marker["files"]]
    if missing:
        raise ValueError(f"{prepared} has no {', '.join(missing)} data for {cfg['policy']['name']}; run "
                         "`rps prepare` with this policy")
    files = marker["files"]
    return {key: str(prepared / files[kind]) for key, kind in needed}


def check(cfg, manifest, normalize):
    """Check that an RPS training manifest loads.

    Reads its normalization statistics and its first and last samples.

    Returns:
        A summary of the episodes, anchors, horizon, prompt and action space.
    """
    from robot_policy_suite.data.dataset import RobotDataset
    from robot_policy_suite.data.normalize import Normalizer
    schema = cfg["data"].get("action_schema", SCHEMA)
    ds = RobotDataset(manifest, cfg["policy"]["horizon"], cfg["data"]["image_size"])
    Normalizer(normalize)
    # The first and last samples expose wrong frame offsets and out-of-range tails.
    for index in (0, len(ds) - 1):
        ds.raw(index)
    return dict(episodes=len(ds.rows), anchors=len(ds), horizon=ds.horizon, prompt=cfg["prompt"],
                action_schema=schema)
