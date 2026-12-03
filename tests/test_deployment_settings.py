"""Resolution of environment placeholders in `rps serve` deployment profiles."""

import pytest
import yaml

from robot_policy_suite.cli import parser
from robot_policy_suite.deployment import serve_settings


@pytest.mark.parametrize("key", [
    "models.demo.checkpoint", "models.demo.experiment_dir", "models.demo.pretrained",
])
def test_deployment_rejects_unresolved_active_settings(tmp_path, monkeypatch, key):
    """A setting of the selected model that names an unset variable fails with the variable's name."""
    monkeypatch.delenv("RPS_TEST_UNSET", raising=False)
    profile = tmp_path / "deploy.yaml"
    cfg = dict(models=dict(demo=dict(checkpoint="checkpoint", relocate={})), server={})
    section = cfg
    *parents, field = key.split(".")
    for parent in parents:
        section = section[parent]
    section[field] = "${RPS_TEST_UNSET}"
    profile.write_text(yaml.safe_dump(cfg))
    args = parser().parse_args(["serve", "--config", str(profile), "--model", "demo"])
    with pytest.raises(ValueError, match=rf"{key} .*set the environment variable RPS_TEST_UNSET"):
        serve_settings(args)


def test_deployment_coerces_numeric_placeholders_and_port_overrides(tmp_path, monkeypatch):
    """Expanded placeholders become numbers, and `--port` overrides the profile's port."""
    profile = tmp_path / "deploy.yaml"
    profile.write_text(yaml.safe_dump(dict(server=dict(port="${MODEL_PORT}", max_joint_step="${JOINT_STEP}"))))
    monkeypatch.setenv("MODEL_PORT", "7009")
    monkeypatch.setenv("JOINT_STEP", "0.25")
    serve = ["serve", "--config", str(profile), "--checkpoint", "checkpoint"]
    _, server_options = serve_settings(parser().parse_args(serve))
    assert server_options["port"] == 7009
    assert server_options["max_joint_step"] == 0.25
    assert serve_settings(parser().parse_args([*serve, "--port", "65535"]))[1]["port"] == 65535
