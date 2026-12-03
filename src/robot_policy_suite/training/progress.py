"""Training progress files in the run directory, written the same way by every trainer (rank 0 only).

`metrics.jsonl` gets one row per logged step: `step`, `loss` and `global_batch`. In the RPS
training loop, `step` counts scheduled global batches, including skipped ones. `seconds_per_step`
is the wall-clock time per step since the previous row or since the start or resume baseline; the
first row omits it when there is no baseline. `progress.json` holds the last logged step. It is
distinct from latest.json, the RPS training loop's checkpoint pointer (training/checkpoints.py).
"""
import fcntl
import json
import time
from pathlib import Path

from robot_policy_suite.config import write_json

METRICS = "metrics.jsonl"
PROGRESS = "progress.json"


class ProgressWriter:
    """Append metric rows and update progress.json, under a file lock in the run directory.

    Args:
        output: Run directory.
        global_batch: Global batch size, logged with every row.
        clock: Monotonic time source, in seconds.
    """

    def __init__(self, output, global_batch, clock=time.monotonic):
        self.output = Path(output)
        self.global_batch = global_batch
        self.clock = clock
        self.step, self.started = -1, None

    def begin(self, step):
        """Set the timing baseline at `step`; a fresh run (step 0) also clears earlier metrics."""
        if step == 0:
            with (self.output / ".progress.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self._reset()
        self.step, self.started = step, self.clock()

    def _reset(self):
        (self.output / METRICS).unlink(missing_ok=True)
        (self.output / PROGRESS).unlink(missing_ok=True)

    def log(self, step, logs):
        """Append a row for `step` if `logs` has a loss and the step is new; return the row or None."""
        if "loss" not in logs or step <= self.step:
            return None
        now = self.clock()
        loss = logs["loss"]
        row = dict(step=step, loss=None if loss is None else float(loss), global_batch=self.global_batch)
        if self.started is not None:
            row["seconds_per_step"] = (now - self.started) / (step - self.step)
        with (self.output / ".progress.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.started is None:
                self._reset()
            with (self.output / METRICS).open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, allow_nan=False) + "\n")
            write_json(self.output / PROGRESS, dict(step=step))
        self.step, self.started = step, now
        return row
