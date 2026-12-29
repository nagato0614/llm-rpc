"""Run only named, isolated stable reproducibility trials on the original host."""

import contextlib
import fcntl
import os
import socket
import sys
import tempfile
import time
import urllib.request as http

from analyze import D, Path, W, compare, json, sha, source, sp, summary

PORT = 19674
BASE = json.loads((D / "S-1798556169334337658.args.json").read_text())
PRE = W / "preflight"


def verify():
    assert __debug__ and (W / "offline.json").is_file()
    files = dict(line.split()[::-1] for line in (D / "hashes").read_text().splitlines())
    assert (
        len(files) == 13
        and (D / "hashes").read_bytes() == (D / "prior/hashes").read_bytes()
    )
    assert PRE.read_text().splitlines() == [p + ": OK" for p in files]
    for name, digest in files.items():
        assert Path(name).stat().st_mtime <= PRE.stat().st_mtime
        if name in BASE["libs"]:
            assert BASE["libs"][name] == digest == sha(Path(name))

    def meta(*args):
        return sp.check_output(
            ["python3", W.parent.parent / "nano-profiles.py", *args], text=True
        ).strip()

    assert meta("resolve", "stable") == "FSM1"
    assert meta("settings", "FSM1") == f"5120 32 {W.parent}/profiles/F 534528 8 dio 0.5"
    for line in meta("features", "FSM1").splitlines():
        key, val = line.removeprefix("--setenv=").split("=", 1)
        assert BASE["env"][key] == val
    assert (
        BASE["argv"][-1] == ""
        and BASE["argv"][BASE["argv"].index("--host") + 1] == "127.0.0.1"
    )
    assert (
        sha(D / "observe.cpp")
        == "b633bfd9e3c8a808814ca1cdcf1fe56d17af1560b979a1e6c0c2ebce822f2b1f"
    )
    assert (
        sha(D / "routes.cpp")
        == "ea4d89bf6e1d1dbe031b620bcc4c23d08ae207f39b0552096c48c75a61f3ef9e"
    )


def fetch(endpoint, data=None):
    request = http.Request(
        f"http://127.0.0.1:{PORT}/" + endpoint,
        None if data is None else json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    with http.build_opener(http.ProxyHandler({})).open(request, timeout=600) as r:
        return json.load(r)


@contextlib.contextmanager
def server(group, width, hook):
    assert sp.run(["pgrep", "-x", "llama-server"]).returncode == 1
    free = sp.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    )
    assert int(free) > 14000
    with socket.socket() as sock:
        global PORT
        sock.bind(("127.0.0.1", 0))
        PORT = sock.getsockname()[1]
    with (
        tempfile.TemporaryDirectory(dir=W) as tmp,
        (W / (group + ".log")).open("xb") as log,
    ):
        work = Path(tmp)
        cache = work / "cache"
        cache.mkdir()
        argv = BASE["argv"][:-1]
        for flag, value in (("--port", PORT), ("--cache-disk", cache), ("-b", width)):
            argv[argv.index(flag) + 1] = str(value)
        env = dict(
            BASE["env"],
            NANO_PROMPT_CACHE_DIR=str(cache),
            LD_PRELOAD=str(W / hook),
            MTP_DIR=tmp,
        )
        proc = sp.Popen(
            argv,
            cwd=work,
            env=dict(HOME=os.environ["HOME"], PATH=os.environ["PATH"], **env),
            stdout=log,
            stderr=log,
        )
        print(group, proc.pid, width, hook, flush=True)
        try:
            for _ in range(360):
                assert proc.poll() is None
                try:
                    if fetch("health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(group)
            (slot,) = fetch("slots")
            assert slot["n_ctx"] == 534528 and slot["speculative"]
            base = Path("/proc") / str(proc.pid)
            assert (base / "cmdline").read_bytes().decode().split("\0") == argv + [""]
            mapped = (base / "maps").read_text()
            assert all(
                str(Path(p).resolve()) in mapped for p in [*BASE["libs"], W / hook]
            )
            (W / (group + ".args.json")).write_text(
                json.dumps(
                    {
                        "argv": argv,
                        "env": env,
                        "libs": BASE["libs"],
                        "hook": sha(W / hook),
                    },
                    indent=2,
                )
            )
            yield work
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(60)
                except sp.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def measure(group, work, tag, n, warm=False, prime=False):
    ref, meta = source(n)
    prompt = json.loads(ref.with_suffix(".input").read_text())
    fixed = list(map(int, ref.with_suffix(".ids").read_text().split()))
    k = len(fixed)
    record = {
        "group": group,
        "input_sha256": meta["input_sha256"],
        "fixed_sha256": sha(ref.with_suffix(".ids")),
    }
    if prime:
        alt = json.loads((D / "S-fixed-8192.input").read_text())[1024:1280]
        assert alt != prompt
        r = fetch(
            "completion",
            dict(prompt=alt, n_predict=1, cache_prompt=False, **meta["sampling"]),
        )
        assert not r["timings"]["cache_n"] and not r["truncated"]
        record["prior"] = "S-fixed-8192.input[1024:1280], predict=1"
    for key in ("tokens", "rows", "request"):
        assert not (work / key).exists()
    (work / "length").write_text(str(n))
    (work / "capture").write_text(tag)
    (work / "request").write_text(" ".join(map(str, ["tf", k, *fixed])))
    log = W / (group + ".log")
    start = log.stat().st_size
    r = fetch(
        "completion",
        dict(
            prompt=prompt,
            n_predict=k,
            cache_prompt=warm,
            return_tokens=True,
            **meta["sampling"],
        ),
    )
    (work / "length").unlink()
    (work / "capture").unlink()
    cache = r["timings"]["cache_n"]
    assert (
        not r["truncated"]
        and bool(cache) == warm
        and r["timings"]["prompt_n"] + cache == n
    )
    assert (work / "tokens").read_bytes() == ref.with_suffix(".ids").read_bytes()
    assert (work / "rows").stat().st_size == k * 1048576
    lines = log.read_bytes()[start:].decode(errors="replace").splitlines()
    assert not any(
        x in log.read_text(errors="replace").lower()
        for x in (
            "cuda error",
            "out of memory",
            "ggml_assert",
            "failed to allocate",
            "nan detected",
        )
    )
    record.update(
        cache_n=cache,
        edges=[x for x in lines if x.startswith(("L2EDGE", "L2STATE", "BATCH "))],
        slots=sum(x.startswith("L2SLOT ") for x in lines),
    )
    for path in work.glob(tag + "-*"):
        path.rename(W / path.name)
    (work / "tokens").rename(W / (tag + ".ids"))
    h = sha(work / "rows")
    compare(tag, n, work / "rows")
    metrics, _ = summary(tag, n, "stable", h)
    print(tag, cache, metrics, flush=True)
    record["summary"] = metrics
    tmp = W / (tag + ".part")
    tmp.write_text(json.dumps(record, indent=2))
    tmp.rename(W / (tag + ".result"))
    (work / "rows").unlink()


def run(group, width, tests, hook="routes.so"):
    if all((W / (tag + ".result")).exists() for tag, *_ in tests):
        return
    assert not any((W / (tag + ".result")).exists() for tag, *_ in tests), (
        "partial group, inspect first"
    )
    with server(group, width, hook) as work:
        for args in tests:
            measure(group, work, *args)


if __name__ == "__main__":
    lock = (W / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    verify()
    for group in sys.argv[1:]:
        if group == "repeat":
            run(
                group,
                256,
                [("R1a", 256), ("R2b", 256), ("R2c", 256), ("R6", 256, True)],
                "observe.so",
            )
        elif group == "independent":
            run(
                group,
                256,
                [("R1b", 256), ("R1long", 8192), ("R6long", 8192, True)],
                "observe.so",
            )
        elif group in ("R5b", "R5c", "R7b", "R7c"):
            original = json.loads((W / (group[:2] + ".result")).read_text())
            assert original["summary"]["bit_equal"] < 1
            run(
                group,
                32 if group.startswith("R5") else 256,
                [(group, 256, False, group.startswith("R7"))],
                "observe.so" if group.endswith("b") else "routes.so",
            )
        elif group == "D0":
            run(
                group,
                256,
                [
                    ("D0", 256),
                    ("R2d", 256),
                    ("R2e", 256),
                    ("R6b", 256, True),
                    ("R6c", 256, True),
                ],
            )
        elif group in ("R3", "R4", "R5", "R7"):
            run(
                group,
                {"R3": 128, "R4": 64, "R5": 32}.get(group, 256),
                [(group, 256, False, group == "R7")],
            )
        else:
            raise ValueError(group)
