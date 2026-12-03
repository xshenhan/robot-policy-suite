"""Loading an XR1 checkpoint for serving."""

import pytest

from robot_policy_suite.methods.xr1.runtime import load_upstream_runtime
from robot_policy_suite.serve.runtime import find_experiment_dir


def test_xr1_runtime_requires_marker_with_separate_experiment_dir(tmp_path):
    """A checkpoint exported apart from its experiment directory still needs COMPLETED.json."""
    experiment = tmp_path / "experiment"
    experiment.mkdir()
    (experiment / "experiment.json").write_text("{}")
    checkpoint = tmp_path / "export" / "last.ckpt"
    weights = checkpoint / "checkpoint" / "mp_rank_00_model_states.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()
    (checkpoint.parent / "config.py").touch()
    contract = find_experiment_dir(checkpoint, experiment)
    with pytest.raises(ValueError, match="needs COMPLETED.json"):
        load_upstream_runtime({"policy": {}}, checkpoint, contract, "cpu")
