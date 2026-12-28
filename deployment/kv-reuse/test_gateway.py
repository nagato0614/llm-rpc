import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer

from gateway import HOST, Gateway
from test_kv import request


class Stub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.end_headers()
        if self.path.endswith("/input_tokens"):
            self.wfile.write(
                json.dumps(
                    {"input_tokens": self.server.size if q["tools"] else 494000}
                ).encode()
            )
        else:
            self.server.seen.append(q)
            self.wfile.write(b'data: {"type":"response.completed"}\n\n')


class TestGateway(unittest.TestCase):
    def setUp(self):
        self.stub = HTTPServer((HOST, 0), Stub)
        self.stub.seen = []
        self.stub.size = 495000
        self.gateway = Gateway(self.stub.server_port)
        for server in (self.stub, self.gateway):
            threading.Thread(
                target=server.serve_forever, args=(0.01,), daemon=True
            ).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
        self.turn = request("turn")
        self.turn["tools"] = [{"type": "function", "name": "read"}]
        self.compact = request("compaction")
        self.compact["input"].append({"role": "user", "content": "summary"})

    def post(self, q, status=200):
        conn = HTTPConnection(HOST, self.gateway.server_port, timeout=2)
        try:
            conn.request("POST", "/v1/responses", json.dumps(q))
            response = conn.getresponse()
            self.assertEqual(response.status, status)
            if status == 200:
                self.assertEqual(
                    response.read(), b'data: {"type":"response.completed"}\n\n'
                )
                return self.stub.seen[-1]
        finally:
            conn.close()

    def test_compact_and_reset(self):
        self.post(self.turn)
        out = self.post(self.compact)
        self.assertEqual(
            out,
            dict(
                self.compact,
                tools=self.turn["tools"],
                tool_choice="none",
                max_output_tokens=5000,
            ),
        )
        self.assertEqual(self.post(self.compact)["tools"], [])

    def test_trigger_is_not_the_reuse_ceiling(self):
        self.stub.size = 450760
        self.post(self.turn)
        out = self.post(self.compact)
        self.assertEqual(out["tools"], self.turn["tools"])
        self.assertEqual(out["max_output_tokens"], 49240)

    def test_last_available_token(self):
        self.stub.size = 499999
        self.assertEqual(self.post(self.turn)["max_output_tokens"], 1)

    def test_headroom(self):
        self.post(self.turn)
        self.stub.size = 495001
        out = self.post(self.compact)
        self.assertEqual(out, dict(self.compact, max_output_tokens=6000))
        self.stub.size = 500000
        self.post(self.turn, 400)

    def test_session_and_model(self):
        self.post(self.turn)
        self.compact["client_metadata"]["session_id"] = "other"
        self.assertEqual(self.post(self.compact)["tools"], [])
        self.post(dict(self.turn, model="other"), 400)
