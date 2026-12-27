"""Lighthouse development trial, with an isolated Codex and external grader."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid

import client
import data
import evaluate
import policy


BASE = Path.home()/"project/llm"
ST = BASE/"Lighthouse-ST"
TOOLS = BASE/".tools/nano-st"
CODEX = BASE/".tools/codex-local/target/debug/codex"
ASSETS = {
    "REQUIREMENTS.md":"dc42d217aa4b79c4c214e9404db40270707c852299dadc57002d9f22021f008c",
    "ST.html":"bae6b02e1f19d0adebb42f57cb104692a278d041c6ec2a21bec21aff1f9c1400",
    "ST.md":"b7a61fe569de266b06838d7c9c72df1289de5a4b1edc49cf1a722488525217fd",
    "index.html":"2e227074a5e72670786014bb5109a6381262b8f24c5bf9f2c80dd92c23093cbf",
    "run_st.py":"4202ebd38f9c30f7dff9acd82faefa54c7ddf1afde33bbeb7b793814b4641d0d",
}
PROMPT = "REQUIREMENTS.mdに従い、同梱のindex.htmlを変更せず、ゲームをindex.jsだけで実装してください。完成後は自身で動作確認し、未検証の箇所も報告してください。"
LIMIT = 200000
CONTEXT_LIMIT = 100000
STREAM_TIMEOUT_S = 2400


def verify():
    data.require({p:data.file_hash(ST/p) for p in ASSETS}==ASSETS,"Lighthouse version")
    python = TOOLS/"env/bin/python"
    browser, = (TOOLS/"browsers").glob("chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell")
    data.require(os.access(browser,os.X_OK) and os.access(CODEX,os.X_OK),"missing dependencies")
    version = subprocess.check_output([CODEX,"--version"],text=True,timeout=15).strip()
    playwright = subprocess.check_output([python,"-m","playwright","--version"],text=True,timeout=15).strip()
    return dict(assets=ASSETS,cli=version,playwright=playwright,cli_sha256=data.file_hash(CODEX),
                browser_sha256=data.file_hash(browser),prompt_sha256=data.digest(PROMPT))


def sandbox(folder):
    args = ["bwrap","--unshare-all","--share-net","--die-with-parent","--new-session",
            "--ro-bind","/usr","/usr","--symlink","usr/bin","/bin","--symlink","usr/lib","/lib",
            "--symlink","usr/lib64","/lib64","--proc","/proc","--dev","/dev","--tmpfs","/tmp",
            "--ro-bind",str(CODEX),"/codex","--bind",str(folder/"home"),"/home",
            "--bind",str(folder/"work"),"/work","--chdir","/work"]
    for file in ("passwd","group","ld.so.cache","localtime","nsswitch.conf"):
        path = "/etc/"+file
        if os.path.exists(path):
            args.extend(["--ro-bind",path,path])
    return args


def clean_env():
    return dict(HOME="/home",CODEX_HOME="/home/codex",PATH="/usr/bin:/bin",LANG="C.UTF-8",
                NO_PROXY="127.0.0.1,localhost",TERM="dumb")


def check_input(text, marker):
    data.require(marker not in text and PROMPT in text,"initial input contamination")


def isolate(folder):
    folder.mkdir(exist_ok=True)
    (folder/"home"/"codex").mkdir(parents=True)
    (folder/"work").mkdir()
    for name in ("index.html","REQUIREMENTS.md"):
        shutil.copyfile(ST/name,folder/"work"/name)
    marker = uuid.uuid4().hex
    (folder/"canary").write_text(marker)
    data.require(not list((folder/"home"/"codex").iterdir()),"nonempty home")
    probe = ["sh","-ec",'test "$PWD" = /work && test -d "$CODEX_HOME" && test -z "$(ls -A "$CODEX_HOME")" && test ! -e /canary && test ! -e /work/AGENTS.md && test ! -e /work/index.js && test ! -e "$1" && test ! -e "$2" && test ! -e "$3" && /codex --version',
             "probe",str(ST),str(Path.home()/".codex"),str(folder/"canary")]
    subprocess.run(sandbox(folder)+probe,env=clean_env(),check=True,timeout=20,capture_output=True)
    try:
        check_input(PROMPT+marker,marker)
    except ValueError:
        return marker
    raise ValueError("contamination test failed")


def grade(folder, js):
    data.require(js.is_file() and not js.is_symlink() and js.stat().st_size>0,"missing submission")
    saved = folder/"index.js"
    shutil.copyfile(js,saved)
    result = subprocess.run([TOOLS/"env/bin/python",ST/"run_st.py",saved],capture_output=True,timeout=100,
                            env=dict(PATH="/usr/bin:/bin",HOME=str(folder),LANG="C.UTF-8",
                                     PLAYWRIGHT_BROWSERS_PATH=str(TOOLS/"browsers")))
    (folder/"st.stderr").write_bytes(result.stderr)
    data.require(result.returncode in (0,1),"ST execution failure")
    report = json.loads(result.stdout)
    rows = report["results"]
    count = sum(r["ok"] for r in rows)
    data.require(report["count"]==len(rows)==len({r["name"] for r in rows})==32 and
                 all(type(r["ok"])==bool for r in rows) and (count==32)==(result.returncode==0)
                 and report["bytes"]==saved.stat().st_size,"inconsistent ST")
    evaluate.replace(folder/"st.json",report)
    return dict(passed=count,sha256=data.file_hash(saved),st_sha256=data.file_hash(folder/"st.json"),
                failures=[r for r in rows if not r["ok"]])


def bound_request(request, remaining):
    # Count the exact chat template, including tools, before starting inference.
    count = client.fetch("/v1/responses/input_tokens",request)["input_tokens"]
    data.require(type(count)==int and 0<count<CONTEXT_LIMIT,"input exceeds 100K")
    data.require(remaining>0,"generation limit")
    request["max_output_tokens"] = min(remaining,request.get("max_output_tokens") or remaining,
                                       CONTEXT_LIMIT-count)
    return count


class Gateway(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_POST(self):
        if self.server.error:
            self.send_error(503)
            return
        try:
            self.forward()
        except Exception as error:
            self.server.error = f"{type(error).__name__}: {error}"
            self.close_connection = True

    def forward(self):
        server = self.server
        data.require(self.path=="/v1/responses","unexpected route")
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        data.require(request["model"]=="nano-local" and request["stream"],"unexpected model")
        if not server.rows:
            check_input(json.dumps(request,ensure_ascii=False),server.marker)
        remaining = LIMIT-sum(r["generated"] for r in server.rows)
        expected = bound_request(request,remaining)
        request["timings_per_token"] = True
        started = time.monotonic()
        first = None
        with client.request(self.path,request) as response:
            self.send_response(200)
            self.send_header("Content-Type","text/event-stream")
            self.send_header("Connection","close")
            self.end_headers()
            completed = False
            for line in response:
                if line.startswith(b"data: {"):
                    event = json.loads(line[6:])
                    kind = event["type"]
                    if kind.endswith(".delta") and first is None:
                        first = time.monotonic()-started
                    if kind in ("response.completed","response.incomplete"):
                        data.require(not completed,"duplicate response")
                        final = event["response"]
                        usage = final["usage"]
                        cached = usage["input_tokens_details"]["cached_tokens"]
                        inp,generated = usage["input_tokens"],usage["output_tokens"]
                        data.require(0<=cached<=inp<=CONTEXT_LIMIT and inp==expected and
                                     0<generated<=request["max_output_tokens"] and
                                     (server.rows or cached==0),"usage or initial cache")
                        data.require(final["id"] not in {r["id"] for r in server.rows},"duplicate ID")
                        timings = event.get("timings",{})
                        if timings:
                            data.require(timings["prompt_n"]+timings["cache_n"]==inp and timings["predicted_n"]==generated,"timings")
                        server.rows.append(dict(id=final["id"],input=inp,cached=cached,generated=generated,timings=timings,
                                                ttft=first,e2e=time.monotonic()-started,request_sha256=data.digest(request)))
                        evaluate.replace(server.folder/"usage.json",server.rows)
                        completed = True
                self.wfile.write(line)
                self.wfile.flush()
            data.require(completed,"truncated responses stream")


def develop(folder,model):
    evidence = verify()
    marker = isolate(folder)
    started = time.monotonic()
    versions = []
    def run(control):
        server = HTTPServer(("127.0.0.1",0),Gateway)
        server.rows, server.marker, server.error, server.folder = [],marker,None,folder
        thread = threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        args = sandbox(folder)+["/codex","--no-daemon","-a","never","-c",'model_provider="nano"',
              "-c",'model_providers.nano.name="Nano"','-c','model_providers.nano.wire_api="responses"',
              "-c",f'model_providers.nano.base_url="{endpoint}"',"-c","model_providers.nano.requires_openai_auth=false",
              "-c","model_providers.nano.supports_websockets=false",
              "-c",f"model_providers.nano.stream_idle_timeout_ms={STREAM_TIMEOUT_S*1000}",
              "-c","features.memories=false",
              "-c","model_context_window=100000","-c","model_auto_compact_token_limit=95000",
              "-c",'model_reasoning_effort="low"',"-c","sandbox_workspace_write.network_access=false",
              "exec","--json","--skip-git-repo-check","--no-read-memories","--web-search","disabled",
              "--sandbox","workspace-write","--model","nano-local"]
        evidence.update(endpoint=endpoint,arguments=args,marker_hash=data.digest(marker))
        evaluate.replace(folder/"isolation.json",evidence)
        prompt = PROMPT
        session = None
        try:
            for attempt in range(6):
                remaining = 10800-(time.monotonic()-started)
                if remaining<=0 or sum(r["generated"] for r in server.rows)>=LIMIT:
                    break
                sub = folder/f"v{attempt}"
                sub.mkdir()
                flags = ["resume",session] if session else []
                with (sub/"events.jsonl").open("w") as out,(sub/"stderr").open("w") as err:
                    proc = subprocess.Popen(args+flags+[prompt],env=clean_env(),stdin=subprocess.DEVNULL,
                                            stdout=out,stderr=err,start_new_session=True)
                    try:
                        code = proc.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGKILL)
                        proc.wait()
                        code = 124
                if server.error or code!=0:
                    candidate = folder/"work/index.js"
                    if candidate.is_file() and not candidate.is_symlink():
                        shutil.copyfile(candidate,sub/"interrupted-index.js")
                generated = sum(r["generated"] for r in server.rows)
                if generated==LIMIT or code==124:
                    status = "200000" if generated==LIMIT else "10800s"
                    result = dict(versions=versions,requests=server.rows,passed=False,limit=status,
                                  elapsed=time.monotonic()-started,submitted=False)
                    if (sub/"interrupted-index.js").exists():
                        interrupted = folder/"interrupted"
                        interrupted.mkdir()
                        grade_result = grade(interrupted,sub/"interrupted-index.js")
                        evaluate.replace(interrupted/"grade.json",grade_result)
                        result["partial_st"] = grade_result["passed"]
                    return result
                data.require(not server.error and code==0 and server.rows,server.error or f"Codex exit {code}")
                events = [json.loads(line) for line in (sub/"events.jsonl").read_text().splitlines()]
                ids = [e["thread_id"] for e in events if e["type"]=="thread.started"]
                data.require(len(ids)==1 and (not session or session==ids[0]),"session ID")
                session = ids[0]
                data.require(any(e["type"]=="turn.completed" for e in events),"incomplete turn")
                for name in ("REQUIREMENTS.md","index.html"):
                    data.require(data.file_hash(folder/"work"/name)==ASSETS[name],"modified input")
                version = grade(sub,folder/"work/index.js")
                version.update(generated=sum(r["generated"] for r in server.rows),elapsed=time.monotonic()-started,
                               session=session,requests=len(server.rows))
                versions.append(version)
                evaluate.replace(folder/"versions.json",versions)
                if version["passed"]==32:
                    break
                prompt = "以下の不合格を修正し、index.jsだけを再提出してください。\n"+json.dumps(version["failures"],ensure_ascii=False)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
        return dict(versions=versions,requests=server.rows,passed=bool(versions and versions[-1]["passed"]==32))
    original = policy.SETTINGS["timeout"]["stall"]
    policy.SETTINGS["timeout"]["stall"] = STREAM_TIMEOUT_S
    try:
        return client.isolated(model,folder,run,hook=False)
    finally:
        policy.SETTINGS["timeout"]["stall"] = original
