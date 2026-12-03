"""Command-line support for third-party backends registered through entry points."""

import os
from types import SimpleNamespace

import pytest

from robot_policy_suite import backends, cli


@pytest.fixture
def plugin_config(monkeypatch, tmp_path):
    """Return a function that registers a plugin backend with the given launcher and returns the
    `--task`/`--policy` arguments that select it."""
    task = tmp_path / "task.yaml"
    task.write_text("task: test\nprompt: Test.\ndata: {action_schema: ee6d20_anchor}\n")
    policy = tmp_path / "policy.yaml"
    policy.write_text("policy: {name: example_plugin}\ntrain: {max_steps: 2}\n")

    def install(launcher):
        plugin = backends.Backend("example_plugin", "Third-party example",
                                  build_training=lambda cfg: None, upstream_launcher=launcher)
        entry = SimpleNamespace(name=plugin.name, load=lambda: plugin)
        monkeypatch.setattr(backends, "_REGISTRY", {})
        monkeypatch.setattr(backends, "_DISCOVERED", False)
        monkeypatch.setattr(backends.metadata, "entry_points", lambda: SimpleNamespace(select=lambda **kw: [entry]))
        return ["--task", str(task), "--policy", str(policy)]

    return install


def test_serve_site_passes_runtime_options_to_plugin(plugin_config, tmp_path, monkeypatch, capsys):
    """`rps serve --site` hands the plugin launcher its endpoint and runtime flags, with the record
    directory made absolute and numbers normalized."""
    monkeypatch.chdir(tmp_path)
    site = tmp_path / "site.yaml"
    site.write_text("{}\n")
    calls = []

    def launcher(cfg, site, mode, output, checkpoint, host, port, *, runtime_args):
        calls.append((cfg["policy"]["name"], mode, output, checkpoint, host, port, runtime_args))
        return dict(argv=["example-server"], cwd=str(tmp_path), env=dict(os.environ))

    cli.main(["serve", *plugin_config(launcher), "--site", str(site), "--checkpoint", "bundle",
              "--output", "cache", "--host", "localhost", "--port", "7012", "--transport", "zmq",
              "--device", "cpu", "--model", "custom", "--record-dir", "recordings", "--max-joint-step", "0",
              "--dry-run"])
    name, mode, output, checkpoint, host, port, flags = calls[0]
    assert (name, mode, output, checkpoint, host, port) == (
        "example_plugin", "serve", "cache", "bundle", "localhost", 7012)
    assert dict(zip(flags[::2], flags[1::2], strict=True)) == {
        "--transport": "zmq", "--device": "cpu", "--model": "custom",
        "--record-dir": str(tmp_path / "recordings"), "--max-joint-step": "0.0",
    }
    assert "example-server" in capsys.readouterr().out
