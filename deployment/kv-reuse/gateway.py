"""One loopback gateway per launcher, forwarding to its private SSH tunnel."""

import http.client
import json
import os
import sys
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from adapter import adapt

LIMIT = 500_000
# Keep the summary allowance independent of the 450K auto-compaction trigger.
RESERVE = 5_000
HOST = "127.0.0.1"
ROUTES = {
    ("GET", "/v1/models"),
    ("POST", "/v1/responses"),
    ("POST", "/v1/responses/input_tokens"),
}


class Gateway(ThreadingHTTPServer):
    def __init__(self, port):
        super().__init__((HOST, 0), Handler)
        self.upstream = port
        self.previous = None
        self.lock = threading.Lock()

    def connection(self):
        return http.client.HTTPConnection(HOST, self.upstream, timeout=14_400)

    def count(self, body):
        with closing(self.connection()) as conn:
            conn.request(
                "POST",
                "/v1/responses/input_tokens",
                body,
                {"Content-Type": "application/json"},
            )
            with conn.getresponse() as reply:
                if reply.status != 200:
                    raise ValueError("count failed")
                n = json.load(reply)["input_tokens"]
                if type(n) is not int or n <= 0:
                    raise ValueError("invalid count")
                return n

    def prepare(self, q, body):
        candidate = adapt(self.previous, q)
        n = None
        if candidate is not q:
            encoded = json.dumps(candidate, ensure_ascii=False).encode()
            try:
                size = self.count(encoded)
                if size <= LIMIT - RESERVE:
                    n, q = size, candidate
            except (
                OSError,
                http.client.HTTPException,
                ValueError,
                KeyError,
                TypeError,
            ):
                pass
        if n is None:
            n = self.count(body)
        if n >= LIMIT:
            raise ValueError("context exhausted")
        cap = min(q.get("max_output_tokens") or LIMIT, LIMIT - n)
        return json.dumps(dict(q, max_output_tokens=cap), ensure_ascii=False).encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def forward(self):
        if (
            (self.command, self.path) not in ROUTES
            or self.headers.get("Origin")
            or self.headers.get("Host") != f"{HOST}:{self.server.server_port}"
        ):
            self.send_error(403)
            return
        started = False
        try:
            body = None
            if self.command == "POST":
                size = int(self.headers.get("Content-Length", "0"))
                if (
                    size <= 0
                    or self.headers.get("Transfer-Encoding")
                    or self.headers.get("Content-Encoding")
                ):
                    self.send_error(400)
                    return
                body = self.rfile.read(size)
                q = json.loads(body)
                if not isinstance(q, dict) or q.get("model") != "nano-local":
                    self.send_error(400)
                    return
            inference = self.path == "/v1/responses"
            with self.server.lock, closing(self.server.connection()) as conn:
                if inference:
                    body = self.server.prepare(q, body)
                    self.server.previous = None
                conn.request(
                    self.command, self.path, body, {"Content-Type": "application/json"}
                )
                with conn.getresponse() as reply:
                    started = True
                    self.send_response(reply.status)
                    self.send_header(
                        "Content-Type",
                        reply.getheader("Content-Type", "application/json"),
                    )
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while chunk := reply.read1(65536):
                        self.wfile.write(chunk)
                    if inference and reply.status == 200 and q.get("tools"):
                        self.server.previous = q
        except (ValueError, TypeError, KeyError):
            if not started:
                self.send_error(400)
        except (OSError, http.client.HTTPException):
            if not started:
                self.send_error(502)

    do_GET = do_POST = forward


if __name__ == "__main__":
    parent = int(sys.argv[2])
    with Gateway(int(sys.argv[1])) as server:
        server.timeout = 1
        print(server.server_port, flush=True)
        while os.getppid() == parent:
            server.handle_request()
