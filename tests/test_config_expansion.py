"""Environment-variable expansion and migration of run configurations."""

import pytest

from robot_policy_suite.config import load, migrate, require


def test_yaml_expands_text_before_parsing(tmp_path, monkeypatch):
    """Set variables are expanded into the YAML text, so values keep their YAML types; unset ones stay
    literal until `require` rejects them."""
    config = tmp_path / "config.yaml"
    config.write_text('roots: ["${MISSING}/data", "${RPS_PATH}"]\n'
                      'values: {number: ${NUMBER}}\nenabled: true\n')
    monkeypatch.delenv("MISSING", raising=False)
    # YAML syntax inside a quoted value must survive as plain text.
    monkeypatch.setenv("RPS_PATH", 'folder: [raw] # value')
    monkeypatch.setenv("NUMBER", "42")
    cfg = load(config)
    assert cfg == dict(roots=["${MISSING}/data", "folder: [raw] # value"],
                       values=dict(number=42), enabled=True)
    with pytest.raises(ValueError, match="MISSING"):
        require(cfg["roots"][0], "roots[0]")


def test_migrate_preserves_current_and_fills_missing_settings():
    """Legacy `native` options are merged into `upstream` without overriding values already there."""
    cfg = dict(policy=dict(name="pi05", engine="openpi_pytorch"),
               native=dict(pi05=dict(engine="openpi", options=dict(batch=4, drop=False))),
               upstream=dict(pi05=dict(options=dict(batch=4, warmup=5))))
    assert migrate(cfg) == dict(policy=cfg["policy"], upstream=dict(pi05=dict(
        options=dict(batch=4, drop=False, warmup=5))))
