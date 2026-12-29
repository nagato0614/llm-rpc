from pathlib import Path
import os, sys, json, subprocess as sp, hashlib, socket, time, tempfile, contextlib, urllib.request as http, re, threading, signal
from cases import retrieval

W = Path.cwd()
root = W.parent
rpc = root / "nano-mac-rpc"
D = rpc / "long-lw-292233-l2"
base = "cf11ccf42ac683a251039bb1353d98f52855d5b3"


def read(p):
    return json.loads(Path(p).read_text())


def save(p, x):
    p = Path(p)
    tmp = p.with_suffix(".new")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=1))
    tmp.replace(p)


def digest(x):
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def run(*cmd):
    return sp.check_output(cmd, text=True).strip()


def sha(p):
    return run("sha256sum", p).split()[0]


def snapshot():
    return dict(
        server=sp.run(
            ["pgrep", "-x", "llama-server"], capture_output=True, text=True
        ).stdout,
        gpu=run(
            "nvidia-smi",
            "--query-gpu=memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ),
        jobs=run(
            "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"
        ),
    )


def free(s):
    return not s["server"] and not s["jobs"] and int(s["gpu"].split(",")[1]) > 14000


def specs(names):
    cfg = read("profiles.json")
    stable = read(D / "S-1798556169334337658.args.json")
    b = read(D / "B-1798556346749179964.args.json")
    files = {
        line.split()[1]: line.split()[0]
        for line in (D / "hashes").read_text().splitlines()
    }
    assert len(files) == 13
    from verify_files import verify

    stamps = verify(files)

    def profile(*args):
        return run("python3", root / "nano-profiles.py", *args)

    assert (
        profile("draft-args", "FSM1").splitlines()
        == stable["argv"][stable["argv"].index("--spec-type") : -1]
    )
    assert profile("resolve", "stable") == "FSM1"
    assert profile("settings", "FSM1") == f"5120 32 {rpc}/profiles/F 534528 8 dio 0.5"
    for line in profile("features", "FSM1").splitlines():
        k, v = line.removeprefix("--setenv=").split("=", 1)
        assert stable["env"][k] == v
    env = dict(
        os=run("uname", "-srmo"),
        cpu=[
            v
            for v in run("lscpu").splitlines()
            if "MHz" not in v and "BogoMIPS" not in v
        ],
        gpu=run(
            "nvidia-smi",
            "--query-gpu=uuid,name,driver_version,memory.total",
            "--format=csv",
        ),
        launcher=sha("start-codex-nano.sh"),
        baseline=sha(rpc / "linux-baseline.sh"),
        scripts={s: sha(root / s) for s in ["start-nano-fast.sh", "nano-profiles.py"]},
    )
    result = {}
    for name in names:
        c = cfg[name]
        kind = c["kind"]
        argv = stable["argv"][:-1]
        argv[argv.index("--port") + 1] = "PORT"
        argv[argv.index("--cache-disk") + 1] = "CACHE"
        argv[argv.index("-c") + 1] = str(c["ctx"])
        e = dict(stable["env"], NANO_PROMPT_CACHE_DIR="CACHE")
        for k in ["MTP_DIR", "LD_PRELOAD"]:
            e.pop(k, None)
        libs = stable["libs"]
        provenance = dict(files=files, stamps=stamps)
        if kind == "upstream":

            def git(*args):
                return run("git", "-C", "official", *args)

            assert (
                git("remote", "get-url", "origin")
                == "https://github.com/ggml-org/llama.cpp.git"
            )
            flags = Path("build/CMakeCache.txt").read_text()
            assert (
                "CMAKE_BUILD_TYPE:STRING=Release" in flags
                and "GGML_CUDA:BOOL=ON" in flags
            )
            assert git("rev-parse", "HEAD") == base and not git("status", "--porcelain")
            assert not git("merge-base", "--is-ancestor", base, "origin/HEAD")
            folder = W / "build/bin"
            argv = argv[: argv.index("--spec-type")]
            argv.remove("--no-repack")
            argv[0] = str(folder / "llama-server")
            e = {"LD_LIBRARY_PATH": str(folder)}
            libs = {str(p.resolve()): sha(p) for p in folder.glob("*.so*")}
            provenance = dict(
                repo=git("remote", "get-url", "origin"),
                sha=base,
                tip=git("rev-parse", "origin/HEAD"),
                diff=git("diff", "HEAD"),
                build=sha("build/CMakeCache.txt"),
                files={
                    p: h
                    for p, h in files.items()
                    if "/models/" in p and "/mtp-" not in p
                },
            )
        elif kind == "layerwise":
            lib = W / c["library"]
            e.update(LD_LIBRARY_PATH=str(lib) + ":" + str(rpc / "profiles/F"))
            for k in ["NANO_LW", "NANO_LW_GPU", "LW_CHECK", "LW_FACES"]:
                assert b["env"][k] == "1"
                e[k] = "1"
            libs = {
                str(lib / Path(p).name) if "/layer-builds/" in p else p: h
                for p, h in b["libs"].items()
            }
            provenance.update(
                source=sha(lib / "manifest.json"),
                launch=sha(D / "B-1798556346749179964.args.json"),
            )
            for flag in ["-b", "--cache-disk"]:
                assert argv.index(flag) == b["argv"].index(flag)
            assert all(
                a == v
                or a in ["CACHE", "PORT"]
                or (argv[i - 1] == "-b" and v == "8192")
                for i, (a, v) in enumerate(zip(argv, b["argv"]))
            )
        else:
            assert kind == "stable"
        e.update(c.get("env", {}))
        argv.extend(c.get("args", []))
        for p, h in libs.items():
            assert sha(p) == h, p
        result[name] = dict(
            config=c,
            argv=argv,
            env=e,
            libs=libs,
            binary=sha(argv[0]),
            provenance=provenance,
            host=env,
        )
    return result


def request(path, data=None, timeout=60):
    body = None if data is None else json.dumps(data, ensure_ascii=False).encode()
    req = http.Request(url + path, body, {"Content-Type": "application/json"})
    return http.build_opener(http.ProxyHandler({})).open(req, timeout=timeout)


def api(*a):
    with request(*a) as r:
        return json.load(r)


@contextlib.contextmanager
def server(spec, folder):
    global url
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    url = "http://127.0.0.1:" + port
    log = folder / "server.log"
    with tempfile.TemporaryDirectory(dir=W) as tmp, log.open("wb") as f:
        cache = Path(tmp) / "cache"
        cache.mkdir()
        repl = lambda s: {"PORT": port, "CACHE": str(cache)}.get(s, s)
        argv = list(map(repl, spec["argv"]))
        env = dict(
            HOME=os.environ["HOME"],
            PATH="/usr/local/bin:/usr/bin:/bin",
            **{k: repl(v) for k, v in spec["env"].items()},
        )
        assert free(snapshot())
        p = sp.Popen(
            argv, env=env, cwd=tmp, stdout=f, stderr=sp.STDOUT, start_new_session=True
        )
        print("start", folder, p.pid, flush=True)
        try:
            for _ in range(300):
                if p.poll() != None:
                    raise RuntimeError(
                        "startup " + log.read_text(errors="replace")[-600:]
                    )
                try:
                    if api("/health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("startup")
            (slot,) = api("/slots")
            assert slot["n_ctx"] == spec["config"]["ctx"] and bool(
                slot["speculative"]
            ) == (spec["config"]["kind"] != "upstream"), slot.keys()
            proc = Path("/proc") / str(p.pid)
            assert (proc / "cmdline").read_bytes().decode().split("\0") == argv + [""]
            paths = {
                l.split()[-1]
                for l in (proc / "maps").read_text().splitlines()
                if re.search(r"/lib(ggml|llama|mtmd).*\.so", l)
            }
            loaded = {path: sha(path) for path in paths}
            assert all(
                any(Path(k).name.startswith(x) for k in loaded)
                for x in ["libggml-cuda", "libllama.so", "libllama-server-impl"]
            ), loaded
            assert loaded and all(
                spec["libs"].get(k) == v for k, v in loaded.items()
            ), loaded
            if spec["config"]["kind"] != "upstream":
                assert loaded == spec["libs"]
            props = api("/props")
            save(
                folder / "template.json",
                {
                    k: props.get(k)
                    for k in [
                        "chat_template",
                        "chat_template_tool_use",
                        "bos_token",
                        "eos_token",
                    ]
                },
            )
            save(
                folder / "launch.json",
                dict(
                    argv=argv,
                    env=env,
                    loaded=loaded,
                    pid=p.pid,
                    ctx=slot["n_ctx"],
                    speculative=slot["speculative"],
                ),
            )
            yield log
        finally:
            if p.poll() == None:
                p.terminate()
                try:
                    p.wait(12)
                except sp.TimeoutExpired:
                    p.kill()
                    p.wait()


def payload(q):
    body = dict(
        model="nano-local",
        input=q["prompt"],
        stream=True,
        temperature=0,
        seed=42,
        max_output_tokens=q["cap"],
        reasoning={"effort": "low"},
        extra_params=dict(cache_prompt=False, seed=42, temperature=0),
    )
    if q.get("tools"):
        body["tools"] = q["tools"]
    return body


def ids(q):
    body = dict(
        messages=[dict(role="user", content=q["prompt"])], reasoning_effort="low"
    )
    if q.get("tools"):
        body["tools"] = [
            dict(type="function", function={k: v for k, v in t.items() if k != "type"})
            for t in q["tools"]
        ]
    prompt = api("/apply-template", body)["prompt"]
    return api("/tokenize", dict(content=prompt, add_special=True, parse_special=True))[
        "tokens"
    ]


def freeze(bank):
    for block in bank:
        for q in block:
            if q.get("doc"):
                q["prompt"] = retrieval(q, lambda s: len(ids(dict(q, prompt=s))))
                q["doc"].pop("sections")
            q["request"] = payload(q)
            q["ids"] = ids(q)
    return bank


def route(log, n):
    starts = re.findall(r"^LWBEGIN (\d+) (\d+) (\d+)", log, re.M)
    ends = re.findall(r"^LWEND (\d+)", log, re.M)
    req = re.search(r"^LWREQUEST (\d+) (\d+) (\d+) (\d+)", log, re.M)
    if (
        not req
        or any(int(passes) != 40 for _, _, passes in starts)
        or list(map(int, req.groups()[:2])) != [n, 0]
        or [x[0] for x in starts] != ends
        or sum(map(int, ends)) > n
    ):
        return dict(lw=None, normal=None, reason="経路不明")
    lw = sum(map(int, ends))
    return dict(
        lw=lw,
        normal=n - lw,
        reason=(
            "全行LW"
            if lw == n
            else (
                "通常末尾・ubatch境界"
                if lw
                else "ubatch以下" if n <= 32 else "LW条件未成立"
            )
        ),
        spans=starts,
    )


def generate(q, folder, log, kind):
    i = q["id"]
    start_log = log.stat().st_size
    events = []
    start = time.monotonic()
    with request("/v1/responses", q["request"], 600) as response:
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            events.append([time.monotonic() - start, json.loads(line[5:])])
    elapsed = time.monotonic() - start
    save(folder / (i + ".events.json"), events)
    last = events[-1][1]
    r = last["response"]
    t = last["timings"]
    u = r["usage"]
    n = len(q["ids"])
    with log.open("rb") as f:
        f.seek(start_log)
        trace = f.read().decode(errors="replace")
    assert last["type"] in ("response.completed", "response.incomplete")
    row = dict(
        response=r,
        timings=t,
        ttft=events[0][0],
        e2e=elapsed,
        input_hash=digest(q["ids"]),
        truncated="truncated = 1" in trace,
    )
    if kind == "layerwise":
        row.update(route(trace, n))
    save(folder / (i + ".json"), row)
    validate(q, row)
    return row


def validate(q, row):
    t = row["timings"]
    u = row["response"]["usage"]
    assert t["cache_n"] == u["input_tokens_details"]["cached_tokens"] == 0
    assert (
        t["prompt_n"] == len(q["ids"]) == u["input_tokens"]
        and digest(q["ids"]) == row["input_hash"]
        and not row["truncated"]
    ), (t, u, len(q["ids"]))
    assert 0 < t["predicted_n"] == u["output_tokens"] <= q["cap"], (t, u)
    assert min(t["prompt_ms"], row["ttft"], row["e2e"]) > 0 and (
        t["predicted_ms"] > 0 or t["predicted_n"] == 1
    )
    assert row["ttft"] <= row["e2e"]
