"""Find the newest completed checkpoint of the RPS training loop to resume from."""
import os
from pathlib import Path

from robot_policy_suite.training.checkpoints import completed


def latest_checkpoint(output, *, explicit_resume=False, report_empty=True):
    """Return the newest `step_*` checkpoint in `output` that has a completion marker, or None.

    Completion markers are authoritative: a preemption can leave latest.json pointing at an
    unfinished save.

    Args:
        output: Run directory to search.
        explicit_resume: Set by callers other than `--resume-latest`; suppresses the note below.
        report_empty: On rank 0, print a note when no completed checkpoint is found.
    """
    candidates = []
    for path in Path(output).glob("step_*"):
        info = completed(path) if path.is_dir() else None
        if info is not None:
            step = int(path.name.removeprefix("step_"))
            candidates.append((step, path.resolve()))
    if candidates:
        return str(max(candidates)[1])
    if report_empty and not explicit_resume and int(os.getenv("RANK", 0)) == 0:
        print(f"Resume latest: No completed checkpoint found in {Path(output).resolve()}. Starting a fresh run.",
              flush=True)
    return None
