"""Checkpoint files that other code reads back: the completion marker and the RPS training loop's names.

A save can be cut short (preemption, a full disk) and leave a checkpoint directory that looks
complete. The RPS training loop, and RPS's entry points into the upstream trainers whose
checkpoints it resumes or prunes (WALL, XR1 and GR00T), therefore write COMPLETED.json into a
checkpoint directory after its last file. GR00T also resumes checkpoints that have no marker when
their training files exist. OpenPI publishes a checkpoint by renaming `tmp_<step>` to `<step>`,
and LingBot uses its DCP manager; docs/training.md lists how each trainer resumes.
"""
from __future__ import annotations

import json
from pathlib import Path

from robot_policy_suite.config import write_json

COMPLETED = "COMPLETED.json"
# Legacy marker of older WALL checkpoints -> the key that holds its step.
_EARLIER_MARKERS = {"RPS_CHECKPOINT_COMPLETE.json": "completed_steps"}

LATEST = "latest.json"  # RPS training loop: points at the newest checkpoint; a hint, COMPLETED.json decides.
EMA_WEIGHTS = "ema.pt"  # RPS training loop: the EMA copy of the weights (`Backend.use_ema`), which rps serve loads.


def mark_completed(directory, step, **info):
    """Write the completion marker; call it after every other file of the checkpoint is saved.

    For the RPS training loop, `step` counts scheduled global batches. Extra keyword arguments are
    stored in the marker.
    """
    write_json(Path(directory) / COMPLETED, dict(step=step, **info))


def completed(directory):
    """Return the completion marker of a checkpoint directory (with its `step`), or None if the save never finished."""
    directory = Path(directory)
    if (directory / COMPLETED).is_file():
        return json.loads((directory / COMPLETED).read_text())
    for name, step in _EARLIER_MARKERS.items():
        if (directory / name).is_file():
            info = json.loads((directory / name).read_text())
            return dict(info, step=int(info[step]))
    return None
