"""Opt-in XR1 parity gate: prepare a frozen XR1 subset and check it against XR1's own conversion.

`rps prepare` with `policy.engine: openpi_jax` normally writes the `[N, 112]` arrays and a
manifest directly (`data.prepared`). Setting `data.reference` routes it here instead, for a
subset whose XR1 normalization statistics are known. Besides writing the manifest, the gate
computes XR1 statistics over `HORIZON`-frame windows and compares them with the reference,
recomputes every action window and state with XR1's public `tools/compute_normalize.py`
(`make_action`, `make_state`), and only then publishes `READY.json`. It requires:

- `data.source_manifest`: a JSON file, supplied by the dataset curator, that freezes the XR1
  subset; each `kept[]` entry records the annotation path as `target`.
- `data.reference.code`: XR1's code directory (the one holding `tools/compute_normalize.py`);
  the gate must run in XR1's environment.
- `data.reference.normalize`: the reference XR1 normalization statistics.
- `data.reference.action_windows`: the number of complete windows behind them.

Advanced use: `python -m robot_policy_suite.data.prepare_aligned --task T --policy P --output DIR`
runs the gate alone.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from robot_policy_suite.config import experiment, use_cache_env, write_json
from robot_policy_suite.data import xr1
from robot_policy_suite.data.dataset import RobotDataset
from robot_policy_suite.data.manifest import create, validate_source_paths
from robot_policy_suite.data.normalize import compute

HORIZON = 30  # XR1's action window, as the reference conversion computes it
READY = "READY.json"  # written last; its presence marks a checked, reusable output
REFERENCE_KEYS = ("code", "normalize", "action_windows")
TOOL = "tools/compute_normalize.py"  # XR1's public statistics tool, within data.reference.code
TOLERANCE = 1e-5  # largest action or state difference to XR1's tool (float32 operation order differs)


def reference_parity(manifest, stats, reference):
    """Check a prepared subset against the reference XR1 conversion and return the differences.

    Compares the action mean/std and state q01/q99 with `data.reference.normalize`, then
    recomputes every complete action window and every state with XR1's own tool.

    Args:
        manifest: Path of the prepared `manifest.json`.
        stats: Normalization statistics computed for `manifest` (`normalize.compute`).
        reference: The `data.reference` config section.

    Returns:
        The largest absolute differences found and the number of checked episodes.

    Raises:
        ValueError: If a key is missing, the window count differs, a value is not finite or a
            difference exceeds its tolerance.
        FileNotFoundError: If XR1's tool is not found under `data.reference.code`.
    """
    missing = [key for key in REFERENCE_KEYS if key not in reference]
    if missing:
        raise ValueError(f"The XR1 parity gate needs data.reference.{', data.reference.'.join(missing)}")
    reference_path = Path(reference["normalize"])
    original = json.loads(reference_path.read_text())
    if stats["normalization_anchors"] != reference["action_windows"]:
        raise ValueError("XR1 complete-window count changed")
    differences = {}
    for field in ("mean", "std"):
        expected = np.asarray(original[field], np.float32)[:, xr1.XR1_ACTION_INDICES]
        actual = np.asarray(stats["action"][field], np.float32)
        if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
            raise ValueError(f"Non-finite XR1 normalization values for {field} in {manifest} or {reference_path}; "
                             "check the input annotations and reference normalization, then rerun rps prepare")
        np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=2e-5, err_msg=field)
        differences[field] = float(np.max(np.abs(actual - expected)))
    for field in ("q01", "q99"):
        expected = np.asarray(original[field], np.float32).reshape(-1)
        actual = np.asarray(stats["state"][field], np.float32)
        if not (np.isfinite(actual).all() and np.isfinite(expected).all()):
            raise ValueError(f"Non-finite XR1 normalization values for {field} in {manifest} or {reference_path}; "
                             "check the input annotations and reference normalization, then rerun rps prepare")
        np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0, err_msg=field)
        differences[field] = float(np.max(np.abs(actual - expected)))

    # Recompute every window with XR1's own public tool rather than comparing two calls to the RPS encoder.
    tool_path = Path(reference["code"]) / TOOL
    if not tool_path.is_file():
        raise FileNotFoundError(f"data.reference.code must be XR1's code directory holding {TOOL}: {tool_path}")
    spec = importlib.util.spec_from_file_location("xr1_compute_normalize", tool_path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    ds = RobotDataset(manifest, HORIZON)
    max_action_error, max_state_error = 0.0, 0.0
    for index, row in enumerate(ds.rows):
        ep = ds.episode(row)
        array = ds.compiled_array(row)
        actual = xr1.complete_chunks(array, HORIZON).astype(np.float64)
        for start in range(len(actual)):  # One window at a time, in float64.
            expected = tool.make_action(ep, start, HORIZON).astype(np.float64)[:, xr1.XR1_ACTION_INDICES]
            error = float(np.max(np.abs(actual[start] - expected)))
            if not np.isfinite(error):
                raise ValueError(f"{row['path']}: non-finite XR1 action difference in window starting at frame "
                                 f"{start}; check the annotation and reference tool, then rerun rps prepare")
            max_action_error = max(max_action_error, error)
        for frame in range(len(array)):
            expected_state = tool.make_state(ep, frame).astype(np.float64).reshape(-1)
            error = float(np.max(np.abs(array[frame, xr1.STATE] - expected_state)))
            if not np.isfinite(error):
                raise ValueError(f"{row['path']}: non-finite XR1 state difference at frame {frame}; "
                                 "check the annotation and reference tool, then rerun rps prepare")
            max_state_error = max(max_state_error, error)
        if max(max_action_error, max_state_error) > TOLERANCE:
            raise ValueError(f"{row['path']} differs from XR1's {TOOL}: action error {max_action_error:.3g}, "
                             f"state error {max_state_error:.3g} (tolerance {TOLERANCE:g})")
        if (index + 1) % 50 == 0:
            print(f"XR1 reference parity: {index + 1}/{len(ds.rows)} trajectories", flush=True)
    return dict(normalization_max_abs_error=differences, action_max_abs_error=max_action_error,
                state_max_abs_error=max_state_error, checked_episodes=len(ds.rows))


def prepare(cfg, output):
    """Build, check and publish the frozen XR1 subset in `output`.

    An `output` that already holds `READY.json` is reused as is.

    Returns:
        The contents of `READY.json`.

    Raises:
        ValueError: If the config combines the gate with other episode selectors or lacks
            `data.reference` or `data.source_manifest`, or if a parity check fails.
        FileExistsError: If `output` holds files but no `READY.json`.
    """
    data = dict(cfg["data"], action_schema=xr1.SCHEMA, compile_arrays=True)
    cfg = dict(cfg, data=data)
    validate_source_paths(data)
    selectors = [f"data.{key}" for key in ("quality_report", "exclude_files", "exclude_dates",
                                         "dagger_modes", "min_frames") if data.get(key)]
    if selectors:
        raise ValueError(f"Remove {', '.join(selectors)} when using the XR1 parity gate; "
                         "data.source_manifest must define the entire subset")
    if data.get("reference") is None or not data.get("source_manifest"):
        raise ValueError("The XR1 parity gate needs data.reference (the reference XR1 conversion) and "
                         "data.source_manifest (the frozen subset); without data.reference, rps prepare writes "
                         "the arrays directly")
    output = Path(output).resolve()
    if (output / READY).is_file():
        return json.loads((output / READY).read_text())
    if output.exists() and any(child.name != "cache" or not child.is_dir() for child in output.iterdir()):
        raise FileExistsError(f"{output} holds files without {READY}; use a new or empty output directory")
    manifest_path, normalize_path = output / "manifest.json", output / "normalize.json"
    manifest = create(cfg, manifest_path, HORIZON, frozen=True)
    stats = compute(manifest_path, normalize_path, HORIZON)
    report = reference_parity(manifest_path, stats, data["reference"])
    write_json(output / "parity.json", report)
    ready = dict(episodes=len(manifest["episodes"]), frames=manifest["total_frames"],
                 action_windows=stats["normalization_anchors"], action_schema=xr1.SCHEMA)
    write_json(output / READY, ready)
    print(json.dumps(ready, indent=2), flush=True)
    return ready


def main():
    """Command line: run the parity gate for one task and policy."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    use_cache_env(output.parent / "preparation")
    prepare(experiment(args.task, args.policy), output)


if __name__ == "__main__":
    main()
