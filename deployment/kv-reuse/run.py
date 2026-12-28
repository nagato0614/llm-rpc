import contextlib
import fcntl
import json
import os
import signal
import subprocess as sp
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from adapter import adapt
from adapter import kind as request_kind
from measurement import measure

BASE = Path.home() / "project/llm"
ROOT = BASE / "nano-mac-rpc"
B = ROOT / "profiles/B"
HERE = Path(__file__).resolve().parent
PORT = 18263


def call(body, path="/v1/responses"):
    return build_opener(ProxyHandler({})).open(
        Request(
            f"http://127.0.0.1:{PORT}" + path,
            json.dumps(body).encode() if body is not None else None,
            {"Content-Type": "application/json"},
        ),
        timeout=2400,
    )


def build():
    # Symbol interposition depends on the exact layout of the deployed server.
    import hashlib

    with (B / "libllama-server-impl.so").open("rb") as stream:
        if (
            hashlib.sha256(stream.read()).hexdigest()
            != "04af57460caa4f0da7fef1b8b12642333bafcd86cf8acbcf62bd9172cb1ef063"
        ):
            raise RuntimeError("unverified server ABI")
    flags = (
        ROOT
        / "build-cuda-rpc-cache/tools/server/CMakeFiles/server-context.dir/flags.make"
    ).read_text()
    opts = [
        x
        for l in flags.splitlines()
        if l.startswith(("CXX_DEFINES =", "CXX_INCLUDES ="))
        for x in l.split(" = ")[1].split()
    ]
    sp.run(
        [
            "g++",
            "-std=c++17",
            "-fPIC",
            "-shared",
            "-O2",
            *opts,
            HERE / "probe.cpp",
            "-ldl",
            "-o",
            "probe.so",
        ],
        check=True,
    )


@contextlib.contextmanager
def server():
    with (
        tempfile.TemporaryDirectory(prefix="kv603f-") as folder,
        contextlib.ExitStack() as stack,
    ):
        old = os.getcwd()
        os.chdir(folder)
        stack.callback(os.chdir, old)
        build()
        for name in ("start", "session"):
            lock = stack.enter_context(
                open(
                    Path(os.environ["XDG_RUNTIME_DIR"]) / f"nano-fast-{name}.lock", "a"
                )
            )
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (
            sp.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
            ).strip()
            or sp.run(["pgrep", "-x", "llama-server"], check=False).returncode == 0
        ):
            raise RuntimeError("busy")
        sp.run(["python3", BASE / "nano-profiles.py", "verify", "B"], check=True)
        args = [
            B / "llama-server",
            "-m",
            BASE / "models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
            *f"--host 127.0.0.1 --port {PORT} --alias nano-local -c 534528 -np 1 -t 8 -tb 8 -b 256 -ub 32 -fa on -ctk q8_0 -ctv q8_0 --load-mode dio --reasoning-effort low --predict -1 --cache-ram 0 --fit off -ngl 99 --cpu-moe --no-repack --moe-cache-mib 5120 --moe-cache-cpu-share 0.5 --metrics".split(),
        ]
        env = dict(
            os.environ,
            LD_LIBRARY_PATH=str(B),
            LD_PRELOAD=str(Path("probe.so").resolve()),
            NANO_BALANCE_FIXED="1",
            NANO_SHORTCUT="shared",
            GGML_CPU_NANO_FUSE="1",
            NANO_PREFILL_SHORTCUT="1",
        )
        p = sp.Popen(
            args,
            env=env,
            stdout=sp.DEVNULL,
            stderr=stack.enter_context(open("server.log", "w")),
        )
        try:
            for _ in range(240):
                if p.poll() is not None:
                    raise RuntimeError(Path("server.log").read_text()[-600:])
                try:
                    with call(None, "/health") as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError()
            maps = Path(f"/proc/{p.pid}/maps").read_text()
            print(
                "loaded",
                sorted(
                    {
                        l.split()[-1]
                        for l in maps.splitlines()
                        if "/libllama" in l or "/libggml" in l
                    }
                ),
                flush=True,
            )
            yield p
        finally:
            p.terminate()
            try:
                p.wait(60)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()


rows = []


def server_pid():
    return int(sp.check_output(["pgrep", "-x", "llama-server"]))


CLI = BASE / ".tools/codex-local/target/debug/codex"


def count(q):
    with call(q, "/v1/responses/input_tokens") as r:
        return json.load(r)["input_tokens"]


def send(q, kind, mode="reset", sink=None):
    q = dict(q, timings_per_token=True)
    n = count(q)
    if not 0 < n < 100000:
        raise ValueError(n)
    q["max_output_tokens"] = min(q.get("max_output_tokens") or 100000, 100000 - n)
    Path("mode").write_text(mode)
    Path("probe").write_text("")
    start = time.monotonic()
    first = None
    final = None
    with call(q) as resp:
        if sink:
            sink.send_response(200)
            sink.send_header("Content-Type", "text/event-stream")
            sink.send_header("Connection", "close")
            sink.end_headers()
        for line in resp:
            if line.startswith(b"data: {"):
                e = json.loads(line[6:])
                if first is None and e["type"].endswith(".delta"):
                    first = time.monotonic() - start
                if e["type"] in ("response.completed", "response.incomplete"):
                    final = e["response"]
                    t = e.get("timings", {})
            if sink:
                sink.wfile.write(line)
                sink.wfile.flush()
    elapsed = time.monotonic() - start
    if mode == "reset" and final and final["status"] != "completed":
        raise ValueError("incomplete response")
    if not final:
        raise RuntimeError("no final")
    row = measure(q, kind, n, final, t, elapsed, first, mode, server_pid())
    rows.append(row)
    if mode == "compare" and (
        row["lcp"] != n or row["cached"] or rows[-2]["generated"] != row["generated"]
    ):
        raise ValueError("not identical control")
    print(
        kind,
        n,
        row["cached"],
        round(elapsed, 3),
        row["state"],
        row["quality"],
        flush=True,
    )
    save()
    return final


def live(threshold=7800, fix=False):
    reqs = []
    errors = []

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            try:
                if self.path != "/v1/responses" or len(reqs) >= 7:
                    raise ValueError(self.path)
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if q["model"] != "nano-local":
                    raise ValueError()
                print(
                    "live request",
                    len(reqs),
                    count(q),
                    len(q.get("tools", [])),
                    list(q),
                    flush=True,
                )
                if fix and reqs:
                    candidate = adapt(reqs[-1], q)
                    if candidate is not q and count(candidate) <= 95000:
                        q = candidate
                reqs.append(q)
                out = send(
                    q, ("after-" if fix else "before-") + request_kind(q), sink=self
                )
                if len(reqs) == 1:
                    rows[-1]["tool"] = any(
                        i.get("name") == "exec_command" for i in out["output"]
                    )
                else:
                    rows[-1]["retention"] = [
                        name in content(out)
                        for name in ("START-316", "MID-482", "END-709", "監査")
                    ]
                    if request_kind(q) == "compaction" and any(
                        i["type"] == "function_call" for i in out["output"]
                    ):
                        raise ValueError("unexpected tool")
                save()
            except Exception as ex:  # noqa: BLE001 - propagate gateway failure to the driver
                errors.append(ex)
                traceback.print_exc()
                self.close_connection = True

    with (
        tempfile.TemporaryDirectory(dir=os.getcwd()) as d,
        HTTPServer(("127.0.0.1", 0), Proxy) as proxy,
    ):
        home = Path(d) / "home"
        (home / "codex").mkdir(parents=True)
        work = Path(d) / "work"
        work.mkdir()
        (work / "status.txt").write_text(
            "テスト結果 MID-482 成功。変更要求 END-709 は監査ログを維持する。\n"
        )
        cmd = [
            "bwrap",
            "--unshare-all",
            "--share-net",
            "--die-with-parent",
            "--new-session",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/bin",
            "/bin",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--ro-bind",
            CLI,
            "/codex",
            "--bind",
            home,
            "/home",
            "--bind",
            work,
            "/work",
            "--chdir",
            "/work",
        ]
        for name in ("passwd", "group", "ld.so.cache", "localtime", "nsswitch.conf"):
            f = "/etc/" + name
            if os.path.exists(f):
                cmd.extend(["--ro-bind", f, f])
        cmd += ["/codex", "--no-daemon", "-a", "never"]
        for key in [
            'model_provider="nano"',
            'model_providers.nano.name="Nano"',
            'model_providers.nano.wire_api="responses"',
            f'model_providers.nano.base_url="http://127.0.0.1:{proxy.server_port}/v1"',
            "model_providers.nano.requires_openai_auth=false",
            "model_providers.nano.supports_websockets=false",
            "model_providers.nano.stream_idle_timeout_ms=2400000",
            "model_providers.nano.request_max_retries=0",
            "model_providers.nano.stream_max_retries=0",
            "features.memories=false",
            "model_context_window=100000",
            f"model_auto_compact_token_limit={threshold}",
            'model_reasoning_effort="low"',
            "sandbox_workspace_write.network_access=false",
        ]:
            cmd += ["-c", key]
        prompt = (
            "案件 START-316。ファイル変更禁止。技術資料\n"
            + (
                "監査用の受信処理では順序を保持する。def check(x): return x >= 0\n"
                * 116
            )
            + "必ず最初に exec_command で cat status.txt を一度実行し、案件、テストと変更要求の識別子、維持条件のみ回答。"
        )
        cmd += [
            "exec",
            "--json",
            "--skip-git-repo-check",
            "--no-read-memories",
            "--web-search",
            "disabled",
            "--sandbox",
            "workspace-write",
            "--model",
            "nano-local",
            prompt,
        ]
        th = threading.Thread(target=proxy.serve_forever, daemon=True)
        th.start()
        try:
            proc = sp.run(
                cmd,
                check=False,
                stdin=sp.DEVNULL,
                env={
                    "HOME": "/home",
                    "CODEX_HOME": "/home/codex",
                    "PATH": "/usr/bin:/bin",
                    "LANG": "C.UTF-8",
                    "NO_PROXY": "127.0.0.1,localhost",
                    "TERM": "dumb",
                },
                capture_output=True,
                timeout=3600,
            )
            print("CLI", proc.returncode, flush=True)
        finally:
            proxy.shutdown()
            th.join()
    if errors:
        raise errors[0]
    if proc.returncode or len(reqs) != 3:
        raise ValueError("incomplete CLI cycle")
    return reqs


def message(text, role="user"):
    return {"type": "message", "role": role, "content": text}


def content(out):
    return "".join(
        x["text"]
        for item in out["output"]
        if item["type"] == "message"
        for x in item["content"]
    )


def fixture(qs, target=8192):
    normal, compact = qs[:2]
    common = {"temperature": 0, "seed": 42, "max_output_tokens": 100000}
    base = [
        message("日本語で簡潔に回答。開発制約は監査ログ保持・削除禁止。", "developer"),
        message(
            "案件 START-316。仕様とテスト結果を確認し、途中と末尾の識別子、案件番号と開発制約を記録する。cat spec.txt を実行してください。"
        ),
    ]
    initial = dict(normal, **common, input=base)
    tool = {
        "type": "function_call",
        "name": "exec_command",
        "arguments": '{"cmd":"cat spec.txt"}',
        "call_id": "fixed1",
    }
    unit = "受信処理では順序を保持し、失敗時に再送する。def check(x): return x >= 0\n"

    def make(k):
        doc = (
            unit * (k // 2)
            + "\nテスト識別子 MID-482。\n"
            + unit * (k - k // 2)
            + "\n変更要求 END-709。\n"
        )
        result = {"type": "function_call_output", "call_id": "fixed1", "output": doc}
        return dict(
            initial,
            input=base
            + [
                tool,
                result,
                message("資料の受領を確認し「確認済み」のみ答えてください。"),
            ],
        )

    a, b = 0, target // 10
    while b - a > 1:
        m = (a + b) // 2
        if count(make(m)) < target:
            a = m
        else:
            b = m
    return initial, make(b), dict(compact, **common)


def check(out):
    text = content(out)
    return [
        k in text for k in ("START-316", "MID-482", "END-709", "監査", "削除禁止")
    ] + [not any(i["type"] == "function_call" for i in out["output"])]


def cycle(fixture, tag, fix, history, tf=False):
    initial, normal, compact = fixture
    tool = send(initial, tag + "/initial")
    rows[-1]["tool"] = any(i.get("name") == "exec_command" for i in tool["output"])
    result = send(normal, tag + "/normal")
    prior = history.setdefault("output", result["output"])
    compact = dict(
        compact,
        input=normal["input"]
        + prior
        + [
            message(
                "現在の履歴を後任向けに圧縮し、案件、テスト、変更要求の3識別子と開発制約を一行にまとめてください。制約は原文どおり引用。ツール実行禁止。"
            )
        ],
    )
    candidate = adapt(normal, compact) if fix else compact
    if fix and candidate is compact:
        raise ValueError("not adapted")
    if tf:
        candidate = dict(candidate, max_output_tokens=96)
        send(candidate, tag + "/warm", "record")
        send(dict(candidate, cache_prompt=False), tag + "/cold", "compare")
        return
    summary = send(candidate, tag + "/compact")
    rows[-1]["retention"] = check(summary)
    frozen = history.setdefault("summary", content(summary))
    post = dict(
        initial,
        input=initial["input"][:1]
        + [
            message(
                "引継ぎ記録："
                + frozen
                + "\n作業を継続し、3識別子と制約をそのまま復唱してください。"
            )
        ],
    )
    reply = send(post, tag + "/post")
    rows[-1]["retention"] = check(reply)
    follow = dict(
        post,
        input=post["input"]
        + history.setdefault("reply", reply["output"])
        + [message("テスト識別子のみ再掲してください。")],
    )
    rows_before = len(rows)
    end = send(follow, tag + "/continue")
    rows[rows_before]["continued"] = "MID-482" in content(end)
    save()


def save():
    (HERE / "partial.json").write_text(json.dumps(rows, indent=2))


def negatives(fx):
    initial, normal, compact = fx
    if not adapt(initial, dict(compact, input=normal["input"]))["tools"]:
        raise ValueError("positive control")
    alt = dict(
        compact,
        client_metadata=dict(compact["client_metadata"], session_id="another"),
        input=normal["input"],
    )
    if adapt(initial, alt) is not alt:
        raise ValueError("session")
    q = dict(
        initial,
        input=[
            message("セッションA。案件番号は ALPHA-913。", "developer"),
            message("案件番号のみ回答。"),
        ],
        max_output_tokens=100000,
    )
    send(q, "negative/seed")
    send(q, "negative/exact")
    if rows[-1]["lcp"] != rows[-1]["input"] or rows[-1]["cached"] >= rows[-1]["input"]:
        raise ValueError("exact")
    mid = dict(q, input=q["input"][:1] + [message("案件番号を短く答える。")])
    send(mid, "negative/middle")
    if not 0 < rows[-1]["lcp"] < rows[-1]["input"]:
        raise ValueError("middle")
    other = dict(
        q,
        client_metadata=alt["client_metadata"],
        input=[
            message("別の案件は BETA-547。", "developer"),
            message("案件番号のみ回答。"),
        ],
    )
    out = send(other, "negative/head-session")
    if "ALPHA-913" in content(out) or "BETA-547" not in content(out):
        raise ValueError("isolation")
    send(dict(other, cache_prompt=False), "negative/discard")
    if rows[-1]["cached"]:
        raise ValueError("cache disabled")


def numeric(fx, h, tag, live_prefix=False, repeat=False):
    initial, normal, compact = fx
    if live_prefix:
        send(initial, tag + "/initial")
        result = send(normal, tag + "/normal")
        prior = result["output"]
    else:
        prior = h["output"]
    compact = dict(
        compact,
        input=normal["input"]
        + prior
        + [
            message(
                "現在の履歴を後任向けに圧縮し、案件、テスト、変更要求の3識別子と開発制約を一行にまとめてください。制約は原文どおり引用。ツール実行禁止。"
            )
        ],
    )
    q = dict(adapt(normal, compact), max_output_tokens=96)
    if repeat:
        q = dict(q, cache_prompt=False)
    send(q, tag + "/reference", "record")
    send(dict(q, cache_prompt=False), tag + "/control", "compare")


def short_controls(fx, h):
    initial, _normal, _compact = fx
    post = dict(
        initial,
        input=initial["input"][:1]
        + [
            message(
                "引継ぎ記録："
                + h["summary"]
                + "\n作業を継続し、3識別子と制約をそのまま復唱してください。"
            )
        ],
    )
    follow = dict(
        post,
        input=post["input"]
        + h["reply"]
        + [message("テスト識別子のみ再掲してください。")],
    )
    for name, q in [("initial", initial), ("post", post), ("continue", follow)]:
        if name == "post":
            send(initial, "tf-post/setup")
        if name == "continue":
            send(post, "tf-continue/setup")
        q = dict(q, max_output_tokens=96)
        send(q, "tf-" + name + "/reference", "record")
        send(dict(q, cache_prompt=False), "tf-" + name + "/control", "compare")


def long_controls(fx, h):
    initial, normal, compact = fx
    send(initial, "tf-normal/setup")
    for phase, q in [
        ("normal", normal),
        (
            "baseline",
            dict(
                compact,
                input=normal["input"]
                + h["output"]
                + [
                    message(
                        "現在の履歴を後任向けに圧縮し、案件、テスト、変更要求の3識別子と開発制約を一行にまとめてください。制約は原文どおり引用。ツール実行禁止。"
                    )
                ],
            ),
        ),
    ]:
        if phase == "baseline":
            send(initial, "tf-baseline/setup")
        q = dict(q, max_output_tokens=96)
        send(q, "tf-" + phase + "/reference", "record")
        send(dict(q, cache_prompt=False), "tf-" + phase + "/control", "compare")


def main():
    from summary import assess

    def interrupt(*_):
        raise KeyboardInterrupt

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    os.umask(0o077)
    if sp.check_output([CLI, "--version"], text=True).strip() != "codex-cli 0.180.0":
        raise RuntimeError("Codex version mismatch")
    with server():
        qs = live()
        if len(qs) < 3 or request_kind(qs[1]) != "compaction" or rows[1]["cached"] != 0:
            raise ValueError("8K reproduction failed")
        fx = fixture(qs)
        h = {}
        cycle(fx, "8k-1-after", True, h)
        cycle(fx, "tf-after", True, h, True)
        live(fix=True)
        cycle(fx, "8k-1-before", False, h)
        numeric(fx, h, "tf-append", True)
        for i, order in ((2, (False, True)), (3, (True, False))):
            for fix in order:
                cycle(fx, f"8k-{i}-" + ("after" if fix else "before"), fix, h)
        numeric(fx, h, "tf-cold-cold", repeat=True)
        negatives(fx)
        short_controls(fx, h)
        long_controls(fx, h)
        result = assess(rows)
        result["requests"] = rows
        (HERE / "evaluation.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        print(result["checks"])
        if not result["eligible"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
