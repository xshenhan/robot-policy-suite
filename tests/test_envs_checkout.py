"""Fetching and verifying the pinned upstream source checkouts."""

import json
from pathlib import Path
from runpy import run_path
from subprocess import CompletedProcess

import pytest


def test_checkout_reports_fetch_stderr(tmp_path, monkeypatch):
    """A failed `git fetch` stops the checkout with git's error message."""
    checkout = run_path(str(Path(__file__).resolve().parents[1] / "envs/checkout.py"))["checkout"]
    source = {"url": "https://example.invalid/project", "commit": "a" * 40}
    (tmp_path / "third_party").mkdir()
    (tmp_path / "third_party/sources.json").write_text(json.dumps({"upstream": {"example": source}}))
    monkeypatch.setitem(checkout.__globals__, "ROOT", tmp_path)
    dest = tmp_path / "checkout"
    calls = []

    # Fake git: every command succeeds except `fetch`.
    def run(argv, **kwargs):
        assert argv[:3] == ["git", "-C", str(dest)]
        args = argv[3:]
        calls.append(args[0])
        if args[0] == "remote":
            assert args == ["remote", "add", "origin", source["url"]]
        if args[0] == "fetch":
            return CompletedProcess(argv, 128, "", "fatal: could not reach origin")
        return CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("subprocess.run", run)
    with pytest.raises(SystemExit, match="fatal: could not reach origin"):
        checkout("example", dest)
    assert calls == ["init", "remote", "fetch"]


def test_verify_checkout_reads_pinned_revision_from_subdir(tmp_path):
    from robot_policy_suite.upstream.provenance import ROOT, verify_checkout

    revision = json.loads((ROOT / "third_party/sources.json").read_text())["upstream"]["xr1"]["commit"]

    # A minimal repository with a detached HEAD at the pinned commit.
    git_dir = tmp_path / ".git"
    (git_dir / "objects").mkdir(parents=True)
    (git_dir / "refs").mkdir()
    (git_dir / "HEAD").write_text(revision + "\n")
    (tmp_path / "xr1").mkdir()
    assert verify_checkout(tmp_path, "xr1") == revision
    assert verify_checkout(tmp_path / "xr1", "xr1") == revision


def test_upstream_launch_requires_source_checkout_even_with_wheel_metadata(tmp_path, monkeypatch):
    from robot_policy_suite.upstream import provenance

    # An installed wheel ships sources.json under sys.prefix, but there is no source checkout.
    prefix = tmp_path / "venv"
    wheel_metadata = prefix / "share/robot-policy-suite/provenance/sources.json"
    wheel_metadata.parent.mkdir(parents=True)
    wheel_metadata.write_text("{}")
    monkeypatch.setattr("sys.prefix", str(prefix))
    monkeypatch.setattr(provenance, "ROOT", tmp_path / "checkout")

    with pytest.raises(ValueError, match=r"Upstream launches need the RPS source checkout.*sources.json"):
        provenance.verify_checkout(tmp_path / "upstream", "openpi")
