"""HTTP health endpoint beside a `--transport zmq` server, for platforms whose probes speak HTTP.

`--transport openpi` answers GET /health on its own port. The zmq transport speaks no HTTP, so
run this next to it: GET /health returns 200 when the policy port accepts a TCP connection and
503 otherwise. `rps serve` opens its port only after loading and warming up the model, so a load
balancer routes only to instances that are ready.

    python -m robot_policy_suite.serve.tcp_health --target-port 7009 &   # health on port 7008
"""
from __future__ import annotations

import argparse
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from robot_policy_suite.deployment import DEFAULT_HOST, DEFAULT_PORT

DEFAULT_HEALTH_PORT = DEFAULT_PORT - 1  # 7008, beside the default port of `rps serve`.
PROBE_TIMEOUT_S = 2  # Seconds to wait for the policy port to accept a connection.


def main():
    """Serve GET /health until the process is stopped."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=DEFAULT_HEALTH_PORT, help="Port of the health endpoint")
    parser.add_argument("--target-host", default="127.0.0.1", help="Address of rps serve")
    parser.add_argument("--target-port", type=int, default=DEFAULT_PORT, help="Port of rps serve")
    args = parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.rstrip("/") != "/health":
                self.send_error(404)
                return
            try:
                socket.create_connection((args.target_host, args.target_port), timeout=PROBE_TIMEOUT_S).close()
                status, body = 200, b"ok\n"
            except OSError:
                status, body = 503, b"policy server not listening\n"
            self.send_response(status)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # Probes arrive every few seconds; keep the log readable.
            pass

    ThreadingHTTPServer((DEFAULT_HOST, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
