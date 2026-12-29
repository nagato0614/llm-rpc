"""Run from the private Linux release copy only."""

import fcntl
import json
import sys
import threading

import mtp_fs as fs
import pp250 as p

W = p.W
p.port = p.policy.SETTINGS["port"] = 19426
p.require(W.parent == p.ROOT and W.name.startswith("long-lw-"), "private run")
cmd = sys.argv[1]
lock = (W / "campaign.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
p.done = threading.Event()
worker = threading.Thread(target=p.progress, daemon=True)


def reference():
    dest = W / "reference.json"
    if (W / "environment.json").exists():
        p.verify_environment()
    else:
        p.fingerprint()
    deps = [W / "hashes", W / "environment.json"] + [
        p.HERE / x
        for x in (
            "lw.py",
            "pp250.py",
            "mtp_hook.cpp",
            "mtp_quality.cpp",
            "mtp_fs.py",
            "client.py",
            "fiddler.py",
            "data.py",
            "mtp_measure.py",
        )
    ]
    files = [W / f"tf-S-{n}.{ext}" for n in (256, 8192) for ext in ("ids", "bin")]

    def key():
        return p.data.digest([p.data.file_hash(x) for x in deps + files])

    if dest.exists():
        p.require(key() == json.loads(dest.read_text())["key"], "reference changed")
        return
    p.require(not any(x.exists() for x in files), "incomplete reference, use new run")
    p.quality("S")
    p.save(dest, {"key": key()})


def cold(n, variant, width):
    import inspect

    p.verify_environment()
    p.state.update(n=n)
    allowed = (32, 128, 256, 512, 1024, 2048, 4096, 8192)
    p.require(n in allowed and variant in ("S", "L"), "screen")
    lib = p.F if variant == "S" else (W / "candidate").resolve()
    env = {}
    if variant == "S":
        p.require(n not in (512, 2048, 8192), "saved S available")
    else:
        trial("fid1", width, False, check_only=True)
        report = json.loads((W / "fid1.json").read_text())
        p.require(n > 32 and report["rows"].get("8192", {}).get("passed"), "LW gate")
        env["NANO_LW"] = "1"
    tag = f"cold-{n}-{variant}-{width}"
    dest = W / (tag + ".json")
    key = p.data.digest(
        [
            p.data.file_hash(x)
            for x in [
                W / "hashes",
                W / "environment.json",
                lib / "libllama.so.1",
                lib / "libllama-server-impl.so",
                *[
                    p.HERE / x
                    for x in (
                        "client.py",
                        "mtp_measure.py",
                        "pp250.py",
                        "fiddler.py",
                        "data.py",
                    )
                ],
            ]
        ]
        + [env, tag, p.data.SAMPLING, inspect.getsource(cold)]
    )
    if dest.exists():
        row = json.loads(dest.read_text())
        p.require(row["key"] == key, "stale result")
        return row
    with p.server(tag, lib, env) as proc:
        base = p.m.f.fixture(512)
        ids = p.m.f.fixture(n) if n != 32 else base[:32]
        p.require(len(ids) == n, "tokens")
        if n in (512, 2048, 8192):
            p.require(ids == p.inputs(n, "fixed"), "fixture changed")
        warm = ids[32:96] if n >= 128 else base[32:96]
        p.client.fetch(
            "/completion",
            dict(prompt=warm, n_predict=8, cache_prompt=False, **p.data.SAMPLING),
        )
        scope = dict(vars(p.m), cd_input=lambda *_: ids)
        source = p.layer_build.replace(
            inspect.getsource(p.m.speed),
            "256 if n == 512 else 512",
            "512 if n in (2048,8192) else 256",
        )
        exec(source, scope)  # noqa: S102 - local evaluation helper only
        p.state.update(n=n, stage=tag + " speed")
        row = scope["speed"](proc, 1, n, "fixed")
        p.require(row["timings"]["draft_n"] <= row["cycles"], "depth")
        row.update(tag=tag, key=key, variant=variant, warm=p.data.token_hash(warm))
        p.save(dest, row)
        print(tag, row["prefill"], row["decode"], row["ttft"], flush=True)
        return row


def summarize(directory, here):
    import collections
    import csv

    def read(x):
        return json.loads(x.read_text())

    old = read(here / "PP250.json")
    env = read(directory / "environment.json")
    if old["environment"]["files"] != env["files"]:
        raise ValueError("saved S dependencies changed")
    if not all(
        x.split()[0] in old["sha256"].values()
        for x in (directory / "hashes").read_text().splitlines()
    ):
        raise ValueError("model or profile mismatch")
    rows = [r for r in old["runs"] if r["variant"] == "S"]
    rows += [
        r
        for r in read(here / "MTP-FS.json")["runs"]
        if r["depth"] == 1 and r["kind"] == "fixed" and r["n"] in (2048, 8192)
    ]
    for r in rows:
        r["origin"] = "PP250" if r["n"] == 512 else "MTP-FS"
    for n in (32, 128, 256, 1024, 4096):
        path = directory / f"cold-{n}-S-256.json"
        if path.exists():
            row = read(path)
            row["origin"] = "new"
            rows.append(row)
    rows.sort(key=lambda r: r["n"])
    with (directory / "LW-speed.csv").open("w") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(
            [
                "origin",
                "tag",
                "route",
                "N",
                "W",
                "reuse",
                "k",
                "pp_tps",
                "pp_ms_token",
                "pp_s",
                "decode_tps",
                "decode_ms_token",
                "decode_s",
                "ttft_s",
                "e2e_s",
                "accept",
                "confirmed_cycle",
                "cpu_pct",
                "gpu_pct",
                "rss_MiB",
                "vram_MiB",
                "swap_MiB",
                "RX_MiB_token",
                "TX_MiB_token",
            ]
        )
        for r in rows:
            t, pp = r["timings"], r["pp"]
            if (
                t["cache_n"]
                or t["prompt_n"] != r["n"]
                or t["predicted_n"] != r["k"]
                or r["depth"] != 1
                or not t["draft_n"]
            ):
                raise ValueError("invalid S")
            w.writerow(
                [
                    r["origin"],
                    r.get("tag", ""),
                    "S",
                    r["n"],
                    "",
                    0,
                    r["k"],
                    r["prefill"],
                    t["prompt_per_token_ms"],
                    t["prompt_ms"] / 1000,
                    r["decode"],
                    t["predicted_per_token_ms"],
                    t["predicted_ms"] / 1000,
                    r["ttft"],
                    r["e2e"],
                    r["rate"],
                    r["mean"],
                    pp["cpu_pct"],
                    pp["gpu_pct"],
                    pp["rss_peak_mib"],
                    pp["vram_peak_mib"],
                    r["swap_mib"][1],
                    pp["rx"]["mib_token"],
                    pp["tx"]["mib_token"],
                ]
            )
    data = read(directory / "diagnostics.json")
    groups = {}
    with (directory / "LW-layers.csv").open("w") as file:
        w = csv.writer(file, lineterminator="\n")
        w.writerow(
            [
                "mode",
                "N",
                "begin",
                "end",
                "passes",
                "layer",
                "ubatches",
                "tokens",
                "hits",
                "fills",
                "cpu",
                "bytes",
                "hit_fraction",
                "MiB_per_token",
            ]
        )
        for key in ["tapS", "tapG", "tapF"]:
            lines = (
                (directory / (key + ".log"))
                .read_text()
                .split("LWREQUEST ")[1]
                .splitlines()
            )
            by_layer = collections.defaultdict(list)
            for line in lines:
                if line.startswith("LWEX "):
                    il, *row = map(int, line.split()[1:])
                    if il < 40 and len(by_layer[il]) < 7:
                        by_layer[il].append(row)
            if len(by_layer) != 28:
                raise ValueError("layer count")
            for il, records in sorted(by_layer.items()):
                n, h, g, c, b = map(sum, zip(*records))
                if n != 220 or len(records) != 7 or b != g * 3342336:
                    raise ValueError("layer data")
                w.writerow(
                    [
                        key,
                        256,
                        0,
                        220,
                        40 if key != "tapS" else 1,
                        il,
                        7,
                        n,
                        h,
                        g,
                        c,
                        b,
                        h / (h + g + c),
                        b / 2**20 / n,
                    ]
                )
            ids = [x.split()[1:] for x in lines if x.startswith("LWIDS ")][:7]
            taps = {}
            for line in lines:
                if line.startswith("LWTAP "):
                    _, il, part, pos, _size, digest = line.split()
                    if int(pos) < 220:
                        taps[f"{pos}-{il}-{part}"] = digest
            if len(taps) != 49:
                raise ValueError("taps")
            groups[key] = {"ids_placement_cpu": ids, "taps": taps}
    for k, v in data.items():
        v.pop("placement")
        v.pop("taps")
        v["hashes"] = {
            name.split("/")[-1]: h
            for name, h in read(directory / (k + ".args.json"))["libs"].items()
        }
        lines = (directory / (k + ".log")).read_text().splitlines()
        v["remove_failed"] = sum(
            x.startswith("MTPTRACE remove ") and x.endswith(" 0") for x in lines
        )
        v["remove_count"] = sum(x.startswith("MTPTRACE remove ") for x in lines)
    (directory / "LW.json").write_text(
        json.dumps({"quality": data, "diagnostic": groups, "speed": rows}, indent=2)
        + "\n"
    )


def aggregate(tags):
    import collections
    import csv

    rows = {}
    with (W / "transfers.csv").open("w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "tag",
                "N",
                "offset",
                "W",
                "passes",
                "layer",
                "ubatches",
                "tokens",
                "hits",
                "fills",
                "cpu",
                "bytes",
            ]
        )
        for tag in tags:
            result = json.loads((W / (tag + ".json")).read_text())
            log = (W / (tag + ".log")).read_text().splitlines()
            rows[tag] = result
            group = None
            for line in log:
                if line.startswith("LWREQUEST "):
                    n = int(line.split()[1])
                if line.startswith("LWBEGIN "):
                    width, offset, passes = map(int, line.split()[1:])
                    group = collections.defaultdict(lambda: [0] * 6)
                if group is not None and line.startswith("LWEX "):
                    layer, *v = map(int, line.split()[1:])
                    group[layer] = [a + b for a, b in zip(group[layer], [1] + v)]
                if line.startswith("LWEND "):
                    p.require(width == int(line.split()[1]), "partial pass")
                    for il, v in sorted(group.items()):
                        writer.writerow([tag, n, offset, width, passes, il, *v])
                    group = None
            p.require(group is None, "missing LWEND")
            rows[tag]["requests"] = [
                x for x in log if x.startswith(("LWREQUEST ", "LWBEGIN ", "LWEND "))
            ]
            rows[tag]["placement"] = [x for x in log if x.startswith("LWIDS ")]
            rows[tag]["taps"] = [x for x in log if x.startswith("LWTAP ")]
    p.save(W / "diagnostics.json", rows)


def trial(tag, width, gpu, check_only=False):
    import contextlib
    import inspect

    p.verify_environment()
    fs.W = W
    lib = (W / "candidate").resolve()
    source = inspect.getsource(p.server)
    source = p.layer_build.replace(
        source,
        'source.replace("--port 8080", f"--port {port}")',
        f'source.replace("--port 8080", f"--port {{port}}").replace("-b 256 ", "-b {width} ")',
    )
    scope = dict(vars(p), contextmanager=contextlib.contextmanager)
    exec(source, scope)  # noqa: S102 - local evaluation helper only
    env = {
        "NANO_LW": "1",
        "NANO_LW_TRACE": "1",
        "LD_PRELOAD": str(W / "tf.so"),
        "MTP_DIR": str(W),
    }
    if gpu:
        env["NANO_LW_GPU"] = "1"
    if tag.startswith("tap"):
        env["NANO_LW_TAP"] = "1"
    if tag.startswith("tapS"):
        env.pop("NANO_LW")
    deps = p.data.digest(
        [
            p.data.file_hash(p.HERE / x)
            for x in (
                "lw.py",
                "pp250.py",
                "mtp_fs.py",
                "fiddler.py",
                "client.py",
                "data.py",
            )
        ]
        + [
            p.data.file_hash(lib / x)
            for x in ("libllama.so.1", "libllama-server-impl.so")
        ]
        + [
            p.data.file_hash(W / x)
            for x in (
                "tf.so",
                "hashes",
                "compare",
                "tf-S-256.bin",
                "tf-S-8192.bin",
                "tf-S-256.ids",
                "tf-S-8192.ids",
            )
        ]
        + [env, width, p.data.SAMPLING]
    )
    dest = W / (tag + ".json")
    result = {"key": deps, "width": width, "gpu": gpu, "rows": {}}
    if dest.exists():
        result = json.loads(dest.read_text())
        p.require(result["key"] == deps, "stale")
        if result.get("complete"):
            print(result)
            return
    p.require(not check_only, "no valid LW result")
    with scope["server"](tag, lib, env):
        args = json.loads((W / (tag + ".args.json")).read_text())
        for x in ("libllama.so.1", "libllama-server-impl.so"):
            p.require(str(lib / x) in args["libs"], "wrong library")
        for n, k in [(256, 128), (8192, 256)]:
            name = tag + "-" + str(n)
            ref = "tf-S-" + str(n)
            ids = p.inputs(n, "fixed")
            fixed = list(map(int, (W / (ref + ".ids")).read_text().split()))
            p.state.update(stage=tag, n=n, k=k)
            fs.diagnostic(ids, k, "tf", name, fixed)
            log = (W / (tag + ".log")).read_text()
            if not tag.startswith("tapS"):
                p.require(f"LWREQUEST {n} 0 1" in log and "LWEND " in log, "inactive")
            else:
                p.require("LWBEGIN " not in log, "active")
            row = p.compare(ref, name, k)
            print(row, flush=True)
            result["rows"][str(n)] = row
            result["complete"] = not row["passed"] or n == 8192 or tag.startswith("tap")
            p.save(dest, result)
            if result["complete"]:
                break


def server_build(d):
    import shlex
    import shutil

    base = p.fiddler_build.SRC
    tree = base.parent / "fork-bound-build"
    folder = tree / "tools/server"
    patch = p.HERE / "lw-server.patch"
    src = base / "tools/server/server-context.cpp"
    entry = next(
        e
        for e in json.loads((tree / "compile_commands.json").read_text())
        if e["file"] == str(src)
    )
    out = d / "server-context.cpp"
    shutil.copyfile(src, out)
    p.sp.run(["git", "apply", patch], cwd=d, check=True)
    cc = shlex.split(entry["command"])
    obj = d / "server-context.o"
    cc[cc.index(str(src))] = str(out)
    cc[cc.index("-o") + 1] = str(obj)
    p.sp.run(cc + ["-I" + str(src.parent)], cwd=entry["directory"], check=True)
    link = shlex.split(
        (folder / "CMakeFiles/llama-server-impl.dir/link.txt").read_text()
    )
    link.insert(link.index("libserver-context.a"), str(obj))
    link[link.index("-o") + 1] = str(d / "libllama-server-impl.so")
    p.sp.run(link, cwd=folder, check=True)


def build():
    import shutil
    import types

    here = p.HERE
    original = p.fiddler_build.SRC / "src"
    names = [
        "llama-context.cpp",
        "llama-kv-cache.cpp",
        "llama-memory-hybrid.cpp",
        "llama-memory-recurrent.cpp",
        "llama-memory-hybrid-idx.cpp",
    ]
    headers = list(original.glob("*.h"))

    def apply(d):
        p.fiddler_build.inject(d)
        for f in headers + [original / x for x in names[1:]]:
            if not (d / f.name).exists():
                shutil.copyfile(f, d / f.name)
        p.sp.run(
            ["git", "apply", "--whitespace=error", here / "lw.patch"], cwd=d, check=True
        )

    source = (here / "layer_build.py").read_text()
    source = p.layer_build.replace(
        source, '(("llama-context.cpp",) if replay else ())', repr(tuple(names))
    )
    builder = types.ModuleType("private_lw")
    builder.__file__ = str(here / "layer_build.py")
    exec(source, builder.__dict__)  # noqa: S102 - local release builder only
    tree = original.parent.parent / "fork-bound-build"
    server = tree / "tools/server"
    deps = [
        original.parent / "tools/server/server-context.cpp",
        server / "libserver-context.a",
        server / "CMakeFiles/llama-server-impl.dir/link.txt",
        here / "layer_build.py",
    ] + [
        here / x
        for x in (
            "lw.patch",
            "lw-server.patch",
            "lw.h",
            "fiddler.h",
            "fiddler_build.py",
            "lw.py",
        )
    ]
    d = builder.build(
        W,
        p.ROOT,
        "B",
        300,
        prefill=True,
        replay=False,
        variant=apply,
        inputs_extra=deps + headers + [original / x for x in names[1:]],
    )
    impl = d / "libllama-server-impl.so"
    stamp = d / "server.json"
    if not stamp.exists():
        server_build(d)
        p.save(stamp, {"sha256": p.data.file_hash(impl)})
    p.require(
        p.data.file_hash(impl) == json.loads(stamp.read_text())["sha256"],
        "server binary changed",
    )
    link = W / "candidate"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(d)
    print(d)


worker.start()
try:
    p.state.update(stage=cmd)
    p.publish()
    if cmd == "build":
        p.free()
        build()
    elif cmd == "reference":
        reference()
    elif cmd == "cold":
        for n in sys.argv[3:]:
            cold(int(n), sys.argv[2], 256)
    elif cmd == "aggregate":
        aggregate(sys.argv[2:])
        summarize(W, p.HERE)
    elif cmd == "trial":
        reference()
        p.require(
            sys.argv[4] in ("gpu", "fid")
            and sys.argv[2].isalnum()
            and int(sys.argv[3]) in (256, 512, 1024, 2048, 4096, 8192),
            "trial",
        )
        trial(sys.argv[2], int(sys.argv[3]), sys.argv[4] == "gpu")
    else:
        raise ValueError(cmd)
    p.state.update(stage=cmd + " complete")
except BaseException:
    p.state.update(stage=cmd + " failed")
    raise
finally:
    p.done.set()
    worker.join()
    p.publish()
