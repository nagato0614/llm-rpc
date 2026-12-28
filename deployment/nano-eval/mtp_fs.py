"""Run on the Linux FS host from an isolated source copy."""

import threading
import json, os, subprocess, sys, time, tempfile, socket
from pathlib import Path
import shortcut_cd as cd
from shortcut_cd import F, ROOT, client, policy, data, f, require

W = ROOT / "mtp-fs-test"
SHA = "62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e"
PORT = 19371
policy.SETTINGS["port"] = PORT


def launch(depth, mode, placement, tag):
    require(data.file_hash(W / "draft.gguf") == SHA, "draft hash")
    state = subprocess.check_output(
        ["systemctl", "--user", "show", "nano-fast.service", "-p", "ActiveState", "--value"], text=True
    )
    require(state.strip() == "inactive", "stable service is not inactive")
    for name, h in cd.OLD["environment"]["hashes"].items():
        if not name.endswith(".cpp"):
            require(data.file_hash(F / name) == h, name)
    require((F / "table").read_text().split() == ["768", "4096", "11111" + "0" * 27], "mask")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))
    require(
        not subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
        ).strip(),
        "GPU occupied",
    )
    with tempfile.TemporaryDirectory(dir=W) as tmp:
        cfg = f.config(Path(tmp), F, "C", F, str(F), False)
        env = dict(
            PATH=os.environ["PATH"],
            HOME=str(Path.home()),
            LD_LIBRARY_PATH=str(F),
            NANO_PREFILL_SHORTCUT="1",
            **cfg["features"],
        )
        if not mode.startswith(("speed", "smoke")):
            env.update(LD_PRELOAD=str(W / "hook.so"), MTP_DIR=str(W))
        if mode == "trace":
            env.update(
                LD_PRELOAD=str(W / "capture.so"),
                NANO_FID_PROFILE="1",
                NANO_MOE_HOST_PROFILE="1",
                NANO_BALANCE_TIMING="1",
            )
        args = [
            str(F / "llama-server"),
            *cfg["args"],
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "-np",
            "1",
            "-c",
            "534528",
        ]
        if depth:
            args += [
                "--spec-type",
                "draft-mtp",
                "-md",
                str(W / "draft.gguf"),
                "--spec-draft-n-max",
                str(depth),
                "-ctkd",
                "q8_0",
                "-ctvd",
                "q8_0",
                "-ngld",
                "0" if placement == "cpu" else "99",
                "-td",
                "8",
            ]
            if placement == "split":
                args += ["-cmoed", "-otd", "token_embd.*=CPU"]
        with (W / "server.log").open("w") as log:
            proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
            from mtp_measure import monitor

            stop = threading.Event()
            monitor_thread = threading.Thread(
                target=monitor, args=(proc, stop, W / f"{tag}.mem"), daemon=True
            )
            monitor_thread.start()
            try:
                for _ in range(240):
                    require(proc.poll() is None, "server exited")
                    try:
                        if client.fetch("/health")["status"] == "ok":
                            break
                    except OSError:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError("startup")
                maps = Path(f"/proc/{proc.pid}/maps").read_text()
                for lib in F.glob("*.so*"):
                    require(str(lib.resolve()) in maps, lib.name)
                execute(depth, mode, proc, tag)
            finally:
                stop.set()
                monitor_thread.join(2)
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()


def diagnostic(ids, k, kind, name, fixed=()):
    for key in ("tokens", "rows", "request"):
        (W / key).unlink(missing_ok=True)
    (W / "request").write_text(" ".join(map(str, [kind, k, *fixed])))
    r = client.fetch(
        "/completion",
        dict(prompt=ids, n_predict=k, cache_prompt=False, return_tokens=True, **client.SAMPLING),
    )
    tokens = list(map(int, (W / "tokens").read_text().split()))
    print(name, r["timings"], len(tokens), flush=True)
    require(len(tokens) == k and not r["truncated"] and not r["timings"]["cache_n"], "counts")
    require(not fixed or tokens == fixed[:k], "forced tokens")
    (W / "tokens").rename(W / (name + ".ids"))
    if kind == "tf":
        require((W / "rows").stat().st_size == k * 1048576, "rows")
        (W / "rows").rename(W / (name + ".bin"))


def execute(depth, mode, proc, tag):
    from mtp_measure import speed, cd_input

    ids = cd_input(8192 if mode == "trace" and depth == 2 else 512, "fixed")
    if mode.startswith("speed"):
        kind = "mixed" if mode == "speedmixed" else "fixed"
        n = 8192 if kind == "mixed" else int(mode[5:])
        ids = cd_input(n, kind)
    print(
        client.fetch(
            "/completion", dict(prompt=ids[32:96], n_predict=8, cache_prompt=False, **client.SAMPLING)
        )["timings"],
        flush=True,
    )
    if mode.startswith("speed"):
        row = speed(proc, depth, n, kind)
        row["tag"] = tag
        print(json.dumps(row), flush=True)
        with (W / "speed.jsonl").open("a") as out:
            print(json.dumps(row), file=out)
    if mode == "oracle":
        known = list(map(int, (W / "known.ids").read_text().split()))
        for size in (1, 2, 3, 4):
            diagnostic(ids, 97, "oracle" + str(size), "width" + str(size), known)
        diagnostic(ids, 128, "diag", "natural")
    if mode == "trace":
        diagnostic(ids, 96, "trace", "capture" + str(depth))
        (W / "trace").replace(W / f"trace{depth}")
    if mode == "tf":
        fixed = list(map(int, (W / "reference.ids").read_text().split()))
        diagnostic(cd_input(8192, "fixed"), 256, "tf", "tf" + str(depth), fixed)
        from mtp_measure import quality, functional

        data.write(W / f"quality{depth}.json", quality(depth))
        if depth:
            functional(depth)
    if mode == "reference":
        diagnostic(ids, 160, "collect", "known")
        diagnostic(f.fixture(8192), 256, "tf", "reference")


if __name__ == "__main__":
    import fcntl

    with (W / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        depth = int(sys.argv[1])
        mode, placement = sys.argv[2:]
        require(depth in range(4) and placement in ("cpu", "gpu", "split"), "configuration")
        require(
            mode
            in (
                "reference",
                "tf",
                "oracle",
                "trace",
                "smoke",
                "speed512",
                "speed2048",
                "speed8192",
                "speedmixed",
            ),
            "mode",
        )
        require(
            (mode != "oracle" or depth == 3) and (mode != "reference" or depth == 0), "diagnostic depth"
        )
        require(depth or mode in ("reference", "tf", "smoke"), "missing draft depth")
        tag = f"{mode}-{depth}"
        if mode == "speed8192":
            tag += f"-{len(list(W.glob(tag+'-*.log')))}"
        require(not (W / f"{tag}.log").exists(), "trial already completed")
        launch(depth, mode, placement, tag)
        (W / "server.log").replace(W / f"{tag}.log")
