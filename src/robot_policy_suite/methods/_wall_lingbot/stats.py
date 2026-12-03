"""Compute run-local normalization statistics for WALL and LingBot exports.

Runs before training, under the run's statistics lock, and writes the normalization statistics file
named in the trainer configuration. WALL's relative action dimensions are measured as WALL's loader
produces them: targets up to the horizon ahead within the episode (the final target repeats), minus the
anchor state; rotations as R_action @ R_state.T on WALL's row-major 6D rotations.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from robot_policy_suite.config import load, write_json
from robot_policy_suite.data.actions import matrix_from_6d


def statistics(values):
    """Return per-column mean, std, q01 and q99 of `values` (shape `(N, D)`) as lists."""
    return dict(mean=values.mean(0, dtype=np.float64).tolist(),
                std=values.std(0, dtype=np.float64).tolist(),
                q01=np.quantile(values, .01, axis=0).tolist(),
                q99=np.quantile(values, .99, axis=0).tolist())


def relative_rotation(action, state):
    """Return WALL's relative rotation R_action @ R_state.T as `(N, 6)` row-major 6D rotations.

    Args:
        action: `(N, 6)` target rotations in WALL's 6D layout.
        state: `(N, 6)` anchor-state rotations in the same layout.
    """
    # WALL stores the first two rows of R; RPS's matrix_from_6d reads the same six values as columns of R.T.
    ar = matrix_from_6d(action).swapaxes(-2, -1)
    sr = matrix_from_6d(state).swapaxes(-2, -1)
    return (ar @ sr.swapaxes(-2, -1))[..., :2, :].reshape(-1, 6)


def compute_lingbot(config_path, lerobot_version):
    """Compute LingBot's statistics with LingBot's own scripts/compute_norm_stats.py, once per run.

    Args:
        config_path: The LingBot training configuration written by the launch plan.
        lerobot_version: The export's LeRobot codebase_version, passed to `upstream_entry`.

    Returns:
        Path: The statistics file named by the robot configuration (`norm_stats`).
    """
    config = load(config_path)
    data = config["data"]
    robot = load(Path(data["robot_config_root"]) / f"{data['data_name']}.yaml")
    output = Path(robot["norm_stats"])
    if output.is_file():
        return output
    # The launch plan holds the run's statistics lock, and a single process covers the full export. The
    # file is written to a temporary name and moved into place, so a partial file is never read.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".normalize-") as temporary:
        pending = Path(temporary) / output.name
        subprocess.run([sys.executable, "-B", "-m", "robot_policy_suite.methods._wall_lingbot.upstream_entry",
                        "--trainer", "lingbot", "--lerobot-version", lerobot_version,
                        "scripts/compute_norm_stats.py", str(config_path),
                        "--data.norm_path", str(pending), "--data.robot_name", data["data_name"]],
                       env=dict(os.environ, LOCAL_RANK="0", RANK="0", WORLD_SIZE="1"), check=True)
        pending.replace(output)
    return output


def compute(config):
    """Compute WALL's state and action statistics from its LeRobot export, once per run.

    Absolute dimensions use the recorded values. Dimensions in `task.dof_config` whose name ends in
    `_relative` are measured over every anchor and offset within `task.action_horizon`, as described in
    the module docstring.

    Args:
        config: The WALL training configuration (a mapping).

    Returns:
        Path: `data.norm_stats_path`.

    Raises:
        ValueError: If a parquet file holds more than one episode or the dataset is empty.
    """
    import pyarrow.parquet as pq

    root = Path(config["data"]["lerobot_config"]["root"])
    horizon = int(config["task"]["action_horizon"])
    output = Path(config["data"]["norm_stats_path"])
    layout = list(map(list, config["task"]["dof_config"].items()))
    if output.is_file():
        return output
    episodes = []
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path, columns=["observation.state", "action", "episode_index"])
        if len(set(table["episode_index"].to_pylist())) != 1:
            raise ValueError(f"Expected one episode per parquet: {path}")
        episodes.append(tuple(np.asarray(table[key].to_pylist(), np.float32)
                              for key in ("observation.state", "action")))
    if not episodes:
        raise ValueError("Empty WALL dataset")
    states = np.concatenate([s for s, _ in episodes])
    result = {"observation.state": statistics(states),
              "action": statistics(np.concatenate([a for _, a in episodes]))}
    current = 0
    for name, width in layout:
        if name == "action_padding":
            continue
        start, end = current, current + width
        current = end
        if not name.endswith("_relative"):
            continue
        chunks = []
        for state, action in episodes:
            anchors = np.arange(len(state))
            for offset in range(horizon):
                targets = action[np.minimum(anchors + offset, len(action) - 1), start:end]
                anchor_state = state[:, start:end]
                chunks.append(relative_rotation(targets, anchor_state) if "rotation" in name
                              else targets - anchor_state)
        values = statistics(np.concatenate(chunks))
        for key, value in values.items():
            result["action"][key][start:end] = value
        print(f"WALL statistics: {name}", flush=True)
    write_json(output, {"norm_stats": result})
    return output


def main():
    """Command-line entry point: LingBot statistics with `--lingbot-version`, WALL statistics otherwise."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--lingbot-version")
    args = parser.parse_args()
    result = compute_lingbot(args.config, args.lingbot_version) if args.lingbot_version else compute(load(args.config))
    print(result, flush=True)


if __name__ == "__main__":
    main()
