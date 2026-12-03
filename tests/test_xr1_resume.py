"""Checkpoint selection when resuming XR1 training."""

import json

from robot_policy_suite.methods.xr1.launch import resume_checkpoint


def test_xr1_resume_skips_unfinished_newer_checkpoint(tmp_path):
    # A complete DeepSpeed checkpoint at step 10, marked by COMPLETED.json.
    selected = tmp_path / "epoch=0-step=10.ckpt"
    shard = selected / "global_step10"
    shard.mkdir(parents=True)
    (shard / "mp_rank_00_model_states.pt").write_bytes(b"weights")
    (shard / "rank_00_optim_states.pt").write_bytes(b"optimizer")
    (selected / "latest").write_text(shard.name)
    (selected / "COMPLETED.json").write_text(json.dumps(dict(step=10, world_size=1)))

    # A newer directory without shards or a completion marker, as left by an interrupted save.
    rejected = tmp_path / "epoch=0-step=20.ckpt"
    rejected.mkdir()
    assert resume_checkpoint(tmp_path) == str(selected)
