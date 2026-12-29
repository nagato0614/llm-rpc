"""Private single-session launcher using the same FS settings as mtp_fs."""

import fcntl
import json
import select
import signal
import sys
import time
from pathlib import Path

import mtp_fs as fs
from mtp_fs import client, require

W = Path(__file__).resolve().parents[2]


def hold(d, mode, p, tag):
    root = Path("/proc") / str(p.pid)
    args = (root / "cmdline").read_bytes().decode().split("\0")[:-1]
    (W / (tag + ".maps")).write_text((root / "maps").read_text())
    env = dict(
        x.split("=", 1)
        for x in (root / "environ").read_bytes().decode().split("\0")
        if "=" in x
    )
    (W / (tag + ".args")).write_text(
        json.dumps(
            [
                args,
                {
                    k: v
                    for k, v in env.items()
                    if k.startswith(("GGML", "NANO", "LD_LIBRARY"))
                },
                p.pid,
            ]
        )
    )
    slots = client.fetch("/slots")
    (s,) = slots
    require(
        not s["is_processing"]
        and s["n_ctx"] == 534528
        and bool(s["speculative"]) == bool(d),
        "slot",
    )
    for opt, val in {
        "-c": 534528,
        "-t": 8,
        "-b": 256,
        "-ub": 32,
        "-ctk": "q8_0",
        "-ctv": "q8_0",
        "--moe-cache-mib": 5120,
        "--predict": 128000,
        "--host": "127.0.0.1",
    }.items():
        require(args[args.index(opt) + 1] == str(val), opt)
    require(
        "MXFP4.gguf" in args[args.index("-m") + 1] and "LD_PRELOAD" not in env,
        "runtime",
    )
    if d:
        require(
            args[args.index("--spec-draft-n-max") + 1] == str(d)
            and "draft-mtp" in args,
            "depth",
        )
    else:
        require("--spec-type" not in args, "unexpected draft")
    require(
        {x.name for x in Path(args[args.index("--cache-disk") + 1]).iterdir()}
        <= {".lock"},
        "nonempty cache",
    )
    (W / (tag + ".actual")).write_text(
        json.dumps(
            {
                "pid": p.pid,
                "args": args,
                "features": {
                    k: v
                    for k, v in env.items()
                    if k.startswith(("GGML", "NANO", "LD_LIBRARY"))
                },
                "slots": slots,
            }
        )
    )
    import threading

    from read_resource import sample

    threading.Thread(
        target=sample, args=(p, W / (tag + ".resources")), daemon=True
    ).start()
    if d:
        from positions import watch

        threading.Thread(target=watch, args=(tag,), daemon=True).start()
    print(tag, p.pid, flush=True)
    print("NANO_READY", flush=True)
    while p.poll() is None:
        if select.select([sys.stdin], [], [], 2)[0] and not sys.stdin.buffer.read(1):
            return
    raise RuntimeError("server exited")


def cfg(*a, **kw):
    c = old(*a, **kw)
    require(
        not any(Path(c["args"][c["args"].index("--cache-disk") + 1]).iterdir()),
        "cache not empty before launch",
    )
    if "--slot-save-path" not in c["args"]:
        c["args"] += ["--slot-save-path", str(c["slots"])]
    c["args"][c["args"].index("--predict") + 1] = "128000"
    return c


old = fs.f.config
if __name__ == "__main__":
    import re

    require(
        re.fullmatch("long-[a-z0-9-]+", W.name), "private evaluation directory required"
    )
    fs.W = W
    depth = {"stable": 0, "mtp1": 1, "mtp2": 2}[sys.argv[1]]
    tag = f"read-{depth}-{time.time_ns()}"
    fs.f.config = cfg
    fs.execute = hold
    lock = (W / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGHUP, lambda *a: sys.exit(1))
    fs.launch(depth, "smoke", "split", tag)
    (W / "server.log").rename(W / (tag + ".log"))
