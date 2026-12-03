"""`methods.xr1.upstream_entry` runs XR1's tools/train.py through Hydra, marks every completed checkpoint,
and logs metrics to a CSV file instead of Weights & Biases."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("lightning")
pytest.importorskip("hydra")

ROOT = Path(__file__).resolve().parents[1]

# The structure of XR1's tools/train.py (Hydra main, ModelCheckpoint and WandbLogger imported at
# module level, save_last rewritten in place), with a CPU strategy that writes DeepSpeed's layout.
TRAIN = '''
from pathlib import Path

import hydra
import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.strategies import SingleDeviceStrategy
from torch.utils.data import DataLoader, TensorDataset


class DirectoryStrategy(SingleDeviceStrategy):
    def save_checkpoint(self, checkpoint, filepath, storage_options=None):
        assert not (Path(filepath) / "COMPLETED.json").exists(), "marker must be removed before a save"
        tag = Path(filepath) / "checkpoint"
        tag.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, tag / "mp_rank_00_model_states.pt")
        torch.save({}, tag / "zero_pp_rank_0_mp_rank_00_optim_states.pt")
        (Path(filepath) / "latest").write_text("checkpoint")


class Model(LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(2, 1)

    def training_step(self, batch, index):
        loss = self.layer(batch[0]).pow(2).mean()
        self.log("train/loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg):
    print("checkpoint callback:", ModelCheckpoint.__name__)
    callback = ModelCheckpoint(save_top_k=-1, save_last=True, every_n_train_steps=cfg.save_interval,
                               dirpath=cfg.root, enable_version_counter=False)
    # XR1 passes its resolved config, whose trainer.default_root_dir is the run directory.
    logger = WandbLogger(project="rps", name="run", config={"trainer": {"default_root_dir": cfg.root}})
    trainer = Trainer(max_steps=cfg.max_steps, callbacks=[callback], logger=logger, log_every_n_steps=1,
                      enable_progress_bar=False, enable_model_summary=False,
                      strategy=DirectoryStrategy(device=torch.device("cpu")))
    trainer.fit(Model(), DataLoader(TensorDataset(torch.randn(16, 2)), batch_size=2))


if __name__ == "__main__":
    main()
'''


def test_xr1_checkpoints_are_marked_and_resumable(tmp_path):
    """Each periodic and final checkpoint gets a fresh COMPLETED.json, and resuming picks the last one."""
    from robot_policy_suite.methods.xr1.launch import resume_checkpoint as xr1_resume
    xr1 = tmp_path / "xr1"
    (xr1 / "tools").mkdir(parents=True)
    (xr1 / "configs").mkdir()
    (xr1 / "tools/train.py").write_text(TRAIN)
    (xr1 / "configs/config.yaml").write_text("save_interval: 2\nmax_steps: 5\nroot: ???\n")
    root = tmp_path / "outputs"
    (root / "last.ckpt").mkdir(parents=True)  # A stale marker from an earlier run.
    (root / "last.ckpt/COMPLETED.json").write_text(json.dumps(dict(step=999, world_size=1)))
    paths = [ROOT / "src", *os.environ.get("PYTHONPATH", "").split(os.pathsep)]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in paths if str(p)))
    result = subprocess.run([sys.executable, "-m", "robot_policy_suite.methods.xr1.upstream_entry", f"root={root}"],
                            cwd=xr1, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "checkpoint callback: CommittedCheckpoint" in result.stdout
    markers = {path.parent.name: json.loads(path.read_text()) for path in root.glob("*.ckpt/COMPLETED.json")}
    assert markers == {"epoch=0-step=2.ckpt": dict(step=2),
                       "epoch=0-step=4.ckpt": dict(step=4),
                       "last.ckpt": dict(step=5)}  # Also saved when training ends.
    assert xr1_resume(root) == str(root / "last.ckpt")
    metrics = (root / "metrics/metrics.csv").read_text().splitlines()
    assert "train/loss" in metrics[0] and len(metrics) == 1 + 5
