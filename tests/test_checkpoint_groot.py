"""Choosing the GR00T checkpoint to resume from."""

import json

import pytest

from robot_policy_suite.methods.groot.upstream_entry import resume_checkpoint
from robot_policy_suite.training.checkpoints import mark_completed


def checkpoint(root, step, files):
    """Create a Trainer-style `checkpoint-<step>` directory holding placeholder `files`."""
    path = root / f"checkpoint-{step}"
    path.mkdir()
    (path / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    for name in files:
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("state")
    return path


def test_groot_resume_checks_older_files(tmp_path, capsys):
    """Unmarked checkpoints are accepted only with all their files, with a warning; a checkpoint
    marked COMPLETED.json is taken without one."""
    files = ["model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth"]
    older = checkpoint(tmp_path, 10, files)
    # The newer checkpoint lacks its model weights, so the older one is chosen.
    checkpoint(tmp_path, 20, files[1:])
    assert resume_checkpoint(tmp_path, 1, False) == str(older)
    assert "without COMPLETED.json" in capsys.readouterr().out

    (tmp_path / "experiment.json").write_text("{}")
    latest = checkpoint(tmp_path, 30, files)
    mark_completed(latest, 30)
    assert resume_checkpoint(tmp_path, 1, False) == str(latest)
    assert capsys.readouterr().out == ""


def test_groot_resume_requires_all_deepspeed_optimizer_shards(tmp_path):
    # Two DeepSpeed ranks: the checkpoint starts with the ZeRO optimizer shard of rank 0 only.
    path = checkpoint(tmp_path, 10, ["scheduler.pt", "rng_state_0.pth", "rng_state_1.pth",
                                     "global_step10/mp_rank_00_model_states.pt",
                                     "global_step10/zero_pp_rank_0_mp_rank_00_optim_states.pt"])
    (path / "latest").write_text("global_step10")
    with pytest.raises(ValueError, match="Restore a complete checkpoint"):
        resume_checkpoint(tmp_path, 2, True)
    (path / "global_step10/zero_pp_rank_1_mp_rank_00_optim_states.pt").write_text("state")
    assert resume_checkpoint(tmp_path, 2, True) == str(path)
