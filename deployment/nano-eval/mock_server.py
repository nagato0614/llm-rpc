"""Loopback-only synthetic fixture. Never load a model or a GPU library."""
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import struct
import sys
import time

def micro(spec, output):
    request = json.loads(Path(spec).read_text())
    names = request["ops" if request["mode"]=="op" else "layers"]
    rows = []
    for phase in request["phases"]:
        for name in names:
            rows.append(dict(phase=phase,name=name,ms=.1,reference_sha256="0"*64,output_sha256="0"*64,
                             state=["activation","kv","router","indexer","experts","cache"]))
    Path(output).write_text(json.dumps(rows))

class Handler(BaseHTTPRequestHandler):
    def send(self,obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path=="/health":
            self.send({"status":"ok"})
        else:
            self.send({"data":[{"id":"nano-local","meta":{"n_vocab":32}}]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path=="/v1/responses":
            self.send(dict(output=[dict(type="function_call",name="check",arguments=json.dumps({"path":"loop.js"}))]))
            return
        ids = payload["prompt"]
        count = payload["n_predict"]
        if not payload.get("stream"):
            self.send(dict(content=json.dumps(self.server.answer),truncated=False,tokens_evaluated=len(ids),
                           tokens_predicted=1,timings=dict(cache_n=0)))
            return
        control = os.environ.get("NANO_TF_DIR")
        tokens = [i%32 for i in range(count)]
        if control:
            path = Path(control)
            (path/"count").unlink()
            if (path/"request").exists():
                fields = list(map(int,(path/"request").read_text().split()))
                (path/"request").unlink()
                positions = fields[2:2+fields[1]]
                tokens = fields[2+fields[1]:]
                for i in positions:
                    values = [float(j==tokens[i]) for j in range(32)]
                    if self.server.fault=="quality":
                        values[0]+=10
                    (path/f"row-{i}.f32").write_bytes(struct.pack("<32f",*values))
            (path/"samples").write_bytes(b"".join(struct.pack("<qqq",t,1000000*(i+1),1000) for i,t in enumerate(tokens)))
        self.send_response(200)
        self.end_headers()
        def event(obj):
            self.wfile.write(b"data: "+json.dumps(obj).encode()+b"\n\n")
        event({"prompt_progress":{"processed":len(ids)}})
        for i,t in enumerate(tokens,1):
            event(dict(tokens=[t],stop=False,tokens_predicted=i,timings=dict(predicted_ms=i*20)))
        event(dict(tokens=[],stop=True,stop_type="limit",tokens_evaluated=len(ids),tokens_predicted=count,
                   truncated=False,timings=dict(predicted_n=count,cache_n=0,prompt_n=len(ids),
                                                prompt_ms=50,predicted_ms=count*20)))

if __name__=="__main__":
    if not sys.argv[1].isdigit():
        micro(*sys.argv[1:])
    else:
        port,fault = int(sys.argv[1]),sys.argv[2]
        if fault=="oom":
            sys.exit("CUDA error: out of memory")
        if fault=="exit":
            sys.exit(1)
        if fault=="timeout":
            time.sleep(60)
        server = HTTPServer(("127.0.0.1",port),Handler)
        server.fault = fault
        server.answer = json.loads(os.environ.get("NANO_MOCK_ANSWER","null"))
        server.serve_forever()
