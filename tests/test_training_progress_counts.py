"""Console output of `latest_checkpoint` when a run has no completed checkpoint yet."""

from robot_policy_suite.training.resume import latest_checkpoint


def test_resume_latest_announces_fresh_start_only_on_rank_zero(tmp_path, monkeypatch, capsys):
    """Only rank 0 prints the fresh-start notice, and `report_empty=False` silences it."""
    output = tmp_path / "new-run"
    monkeypatch.setenv("RANK", "1")
    assert latest_checkpoint(output) is None
    assert capsys.readouterr().out == ""
    monkeypatch.setenv("RANK", "0")
    assert latest_checkpoint(output) is None
    assert capsys.readouterr().out.splitlines() == [
        f"Resume latest: No completed checkpoint found in {output}. Starting a fresh run."
    ]
    assert latest_checkpoint(output, report_empty=False) is None
    assert capsys.readouterr().out == ""
