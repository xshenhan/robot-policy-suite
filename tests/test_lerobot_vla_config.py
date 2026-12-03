"""LeRobot VLA configs reject model paths whose environment variables were never expanded."""
import pytest

from robot_policy_suite.methods._lerobot_vla import validate
from robot_policy_suite.methods._lerobot_vla.model import policy_config


@pytest.mark.parametrize("key", ["pretrained", "tokenizer"])
def test_lerobot_rejects_unexpanded_model_paths(key, monkeypatch):
    monkeypatch.setattr("robot_policy_suite.methods.validation.rps_loop", lambda cfg: None)
    policy = dict(name="smolvla", pretrained="/models/base", tokenizer="/models/tokenizer")
    policy[key] = "${MODEL_PATH}"
    cfg = {"policy": policy, "data": {}}
    with pytest.raises(ValueError, match=rf"policy.{key}.*set the environment variable MODEL_PATH"):
        validate(cfg)
    with pytest.raises(ValueError, match=rf"policy.{key}.*set the environment variable MODEL_PATH"):
        policy_config(cfg)
