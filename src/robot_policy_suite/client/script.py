"""Launch plan for `rps client --script`: run an existing robot script against `rps serve`.

The script keeps its own cameras, action handling and prompt. It receives the server address in
the MODEL_SERVER_HOST and MODEL_SERVER_PORT environment variables, and the address its operator
web page should bind to in WEB_CONTROL_HOST (0.0.0.0 unless already set).
"""
from __future__ import annotations

import os
from pathlib import Path

from robot_policy_suite.deployment import DEFAULT_HOST


def plan(script, server_host, port):
    """Return the launch plan (`argv`, `cwd`, `env`) that runs `script` with bash from its directory.

    Raises:
        FileNotFoundError: If `script` is not a file.
    """
    script = Path(script).expanduser().resolve()
    if not script.is_file():
        raise FileNotFoundError(script)
    env = dict(os.environ, MODEL_SERVER_HOST=server_host, MODEL_SERVER_PORT=str(port),
               PYTHONDONTWRITEBYTECODE="1")
    env.setdefault("WEB_CONTROL_HOST", DEFAULT_HOST)
    return dict(argv=["bash", str(script)], cwd=str(script.parent), env=env)
