"""Training entry point that `rps train` launches for XR1: XR1's tools/train.py with checkpoint commit
markers and local metrics.

Every rank writes its part of a DeepSpeed checkpoint directory, and XR1's trainer records nothing that
shows a save finished on all of them, so a save cut short by preemption looks like any other checkpoint.
Once every rank has written one, rank 0 adds COMPLETED.json (with the step);
`methods.xr1.launch.resume_checkpoint` resumes only from a checkpoint that has it.

XR1's trainer logs to Weights & Biases, which needs an account; this entry point writes the same metrics
to `$RUN/outputs/metrics/metrics.csv` instead.

    torchrun ... -m robot_policy_suite.methods.xr1.upstream_entry <XR1 Hydra overrides>   # cwd: XR1's xr1/ directory
"""
from __future__ import annotations

import runpy
from pathlib import Path

from lightning.pytorch import callbacks, loggers

from robot_policy_suite.config import write_json
from robot_policy_suite.training.checkpoints import COMPLETED


class CommittedCheckpoint(callbacks.ModelCheckpoint):
    """Lightning ModelCheckpoint that marks a checkpoint directory once every rank has written it."""

    def _save_checkpoint(self, trainer, filepath):
        marker = Path(filepath) / COMPLETED
        if trainer.is_global_zero and marker.parent.is_dir():
            marker.unlink(missing_ok=True)  # last.ckpt is rewritten in place.
        trainer.strategy.barrier("rps_checkpoint_unmarked")
        super()._save_checkpoint(trainer, filepath)  # Trainer.save_checkpoint ends with a barrier.
        if trainer.is_global_zero and marker.parent.is_dir():
            write_json(marker, dict(step=trainer.global_step))
        trainer.strategy.barrier("rps_checkpoint_marked")


def metrics_logger(project=None, name=None, config=None, **_):
    """Replace `WandbLogger(project, name, config)` with a CSV logger in XR1's run directory."""
    return loggers.CSVLogger(save_dir=config["trainer"]["default_root_dir"], name="metrics", version="",
                             flush_logs_every_n_steps=50)


def main():
    """Patch Lightning's checkpoint callback and logger, then run XR1's tools/train.py as `__main__`."""
    # tools/train.py looks up ModelCheckpoint and WandbLogger from Lightning when it runs, so patching the
    # modules is enough. Hydra finds XR1's configs relative to the script, so the script runs as the main
    # module rather than being imported.
    callbacks.ModelCheckpoint = CommittedCheckpoint
    loggers.WandbLogger = metrics_logger
    runpy.run_path(str(Path("tools/train.py").resolve()), run_name="__main__")


if __name__ == "__main__":
    main()
