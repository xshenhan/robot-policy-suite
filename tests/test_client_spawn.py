"""`rps client --script` plans, exercised without sockets, cameras or robot commands."""


def test_generic_script_preserves_web_control_host(tmp_path, monkeypatch):
    from robot_policy_suite.client.script import plan

    script = tmp_path / "run.sh"
    script.touch()
    monkeypatch.setenv("WEB_CONTROL_HOST", "127.0.0.1")
    env = plan(script, "policy.example", 7009)["env"]
    assert env["WEB_CONTROL_HOST"] == "127.0.0.1"
