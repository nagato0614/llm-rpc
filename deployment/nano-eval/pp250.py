"""Private FSM1 prefill experiment. Run inside a dedicated Linux source copy."""

import json
import os
import shutil
import socket
import subprocess as sp
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import fiddler_build
import layer_build
import mtp_measure as m
import policy
from shortcut_cd import HERE, ROOT, F, client, data, require

W = HERE.parents[1]
P = ROOT.parent
m.W = W
port = policy.SETTINGS["port"] = 19371
start = time.time()
state = dict(stage="preflight")


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def publish():
    state["done"] = sum(".args." not in p.name for p in W.glob("cold-*.json"))
    state["available_mib"] = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) // 1024
    d = dict(
        state,
        elapsed=round(time.time() - start),
        time=time.time(),
        gpu=out("nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"),
        swap=m.swap(),
    )
    save(W / "progress.json", d)
    (W / "progress.md").write_text("# FSM1\n\n" + str(d))
    with (W / "timeline.jsonl").open("a") as h:
        print(json.dumps(d), file=h)


def progress():
    while not done.wait(5):
        publish()


def out(*args):
    return sp.check_output(args, text=True).strip()


def meta(*args):
    return out("python3", P / "nano-profiles.py", *args)


def free():
    while True:
        if (
            not out("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader")
            and not out("ss", "-H", "-ltn", "sport = :8080")
            and int(out("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits")) >= 14220
            and int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) > 51000000
        ):
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("127.0.0.1", port))
            return
        state.update(stage="busy")
        time.sleep(10)


@contextmanager
def server(tag, libs=F, extra=None):
    free()
    require(meta("resolve", "stable") == "FSM1", "stable")
    meta("verify", "FSM1")
    cache, ub, runtime, ctx, threads, load, share = meta("settings", "FSM1").split()
    require(
        Path(runtime) == F
        and (cache, ub, ctx, threads, load, share) == ("5120", "32", "534528", "8", "dio", "0.5"),
        "settings",
    )
    env = dict(x.removeprefix("--setenv=").split("=", 1) for x in meta("features", "FSM1").splitlines())
    source = (ROOT / "linux-baseline.sh").read_text()
    require(source.count("--port 8080") == 1, "port")
    state.update(stage=tag)
    with tempfile.TemporaryDirectory(dir=W) as tmp, (W / (tag + ".log")).open("w") as log:
        env.update(
            NANO_PROFILE_KEY="FSM1",
            NANO_PREDICT="128000",
            NANO_CTX=ctx,
            NANO_THREADS=threads,
            NANO_UBATCH=ub,
            NANO_LOAD_MODE=load,
            NANO_MOE_CACHE_MIB=cache,
            NANO_MOE_CPU_SHARE=share,
            NANO_PROMPT_CACHE_DIR=tmp,
            LD_LIBRARY_PATH=f"{libs}:{F}",
            NANO_SERVER_BIN=str(F / "llama-server"),
        )
        if libs.name in ("g2", "g4", "g2r3", "g4r3"):
            env.update(PP_GROUP=libs.name[1])
        env.update(extra or {})
        proc = sp.Popen(
            ["bash", "-c", source.replace("--port 8080", f"--port {port}")],
            env=dict(os.environ, **env),
            stdout=log,
            stderr=log,
        )
        try:
            for _ in range(360):
                require(proc.poll() is None, "server exit")
                try:
                    if client.fetch("/health")["status"] == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(tag)
            (slot,) = client.fetch("/slots")
            require(slot["n_ctx"] == 534528 and slot["speculative"], "slot")
            base = Path("/proc") / str(proc.pid)
            argv = (base / "cmdline").read_bytes().decode().split("\0")
            require(argv[argv.index("--spec-draft-n-max") + 1] == "1", "draft")
            maps = sorted(
                {
                    x.split()[-1]
                    for x in (base / "maps").read_text().splitlines()
                    if "/libggml" in x or "/libllama" in x or "/libmtmd" in x
                }
            )
            save(
                W / (tag + ".args.json"),
                dict(argv=argv, env=env, libs={x: data.file_hash(Path(x)) for x in maps}),
            )
            yield proc
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(30)
                except sp.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def smoke():
    with server("verify"):
        ids = m.cd_input(512, "fixed")
        v = client.fetch(
            "/completion", dict(prompt=ids[32:96], n_predict=64, cache_prompt=False, **data.SAMPLING)
        )
        t = v["timings"]
        c = m.counters()
        print(t, c)
        require(
            0 < t["draft_n_accepted"] < t["draft_n"] <= c["llamacpp:spec_decode_num_drafts_total"], "proposal"
        )
        save(W / "verified.json", dict(t=t, c=c))


def trace_patch(d):
    fiddler_build.inject(d)
    path = d / "llama-moe-cache.cpp"
    path.write_text(
        layer_build.replace(
            path.read_text(),
            "        if (fid.diagnostic) {",
            r"""
        if (fid.diagnostic && n_tokens > 2) {
            size_t w_bytes = 0;
            for (auto w : l.experts) w_bytes += w->nb[2];
            fprintf(stderr,"PPSET %d %lld %lld %zu %zu", il, (long long) position,
                    (long long) n_tokens, w_bytes, n_hit);
            for (auto f : cpu) fprintf(stderr," c%d:%d", f.expert, fid.counts[f.expert]);
            for (auto f : fills) fprintf(stderr," f%d:%d", f.expert, fid.counts[f.expert]);
            fprintf(stderr,"\n");
        }
        if (fid.diagnostic) {""",
        )
    )


def diagnostic():
    free()
    state.update(stage="trace build")
    d = layer_build.build(
        W,
        ROOT,
        "B",
        300,
        prefill=True,
        replay=False,
        variant=trace_patch,
        inputs_extra=[HERE / "fiddler.h", HERE / "fiddler_build.py", Path(__file__)],
    )
    print(d)
    require(len((W / "hashes").read_text().splitlines()) == 13, "run env first")
    if not (W / "verified.json").exists():
        smoke()
    with server("trace", d, dict(NANO_FID_PROFILE="1", NANO_MOE_HOST_PROFILE="1", NANO_BALANCE_TIMING="1")):
        ids = m.cd_input(512, "fixed")
        client.fetch("/completion", dict(prompt=ids[32:96], n_predict=8, cache_prompt=False, **data.SAMPLING))
        offset = (W / "trace.log").stat().st_size
        v = client.fetch("/completion", dict(prompt=ids, n_predict=64, cache_prompt=False, **data.SAMPLING))
        save(W / "trace.json", dict(offset=offset, t=v["timings"]))
        print(v["timings"])


def cpu():
    free()
    orig = ROOT / "logs/moe-screen-dec27/overlap-libs"
    src = P / "llama.cpp/ggml"
    cc = [
        "gcc",
        "-O3",
        "-march=native",
        "-I" + str(src / "include"),
        "-I" + str(src / "src"),
        "-I" + str(src / "src/ggml-cpu"),
    ]
    sp.run(
        [
            *cc,
            HERE / "pp_unit.c",
            "-L" + str(F),
            "-l:libggml-cpu.so.1",
            "-l:libggml-base.so.1",
            "-lm",
            "-o",
            W / "unit",
        ],
        check=True,
    )
    with (W / "unit.csv").open("w") as file:
        sp.run([W / "unit"], env=dict(os.environ, LD_LIBRARY_PATH=str(F)), stdout=file, check=True)
    for r in (2, 3):
        d = W / f"r{r}"
        d.mkdir(exist_ok=True)
        shutil.copy(HERE / "pp_multi.h", d)
        s = (orig / "ggml-cpu.c").read_text()
        key = "                const int64_t _i12 = ir1;"
        s = layer_build.replace(s, key, (HERE / "pp_dispatch.inc").read_text() + key)
        key = "struct mmid_row_mapping {"
        s = layer_build.replace(s, key, f'#define PP_WIDTH {r}\n#include "pp_multi.h"\n' + key)
        (d / "ggml-cpu.c").write_text(s)
        (d / "libggml-cpu.so.1").unlink(missing_ok=True)
        sp.run(["python3", orig / "build.py"], cwd=d, check=True)
        print(r, data.file_hash(d / "libggml-cpu.so.1"))


def measure(tag, variant, n, kind="fixed"):
    require(n in (512, 2048, 8192, 32768, 100000), "unsupported length")
    require(
        variant in ("S", "r2", "r3", "g2", "g4", "g2r3", "g4r3") and kind in ("fixed", "mixed", "held"),
        "variant",
    )
    dest = W / (tag + ".json")
    libs = F if variant == "S" else W / variant
    deps = [data.file_hash(libs / "libllama.so.1"), variant] if variant.startswith("g") else []
    key = data.digest(
        [
            *deps,
            (W / "hashes").read_text(),
            data.file_hash(libs / "libggml-cpu.so.1"),
            n,
            kind,
            data.SAMPLING,
            meta("features", "FSM1"),
            meta("settings", "FSM1"),
            *[
                data.file_hash(p)
                for p in (
                    ROOT / "linux-baseline.sh",
                    P / "nano-profiles.py",
                    HERE / "mtp_measure.py",
                    HERE / "fiddler.py",
                    HERE / "client.py",
                    HERE / "shortcut_cd.py",
                )
            ],
        ]
    )
    if dest.exists():
        row = json.loads(dest.read_text())
        require(row["key"] == key, "dependency mismatch")
        return row
    require((W / "verified.json").exists(), "MTP-1 unverified")
    with server(tag, libs) as p:
        args = json.loads((W / (tag + ".args.json")).read_text())
        require(str(libs / "libggml-cpu.so.1") in args["libs"], "wrong CPU")
        ids = m.cd_input(n, kind)
        client.fetch("/completion", dict(prompt=ids[32:96], n_predict=8, cache_prompt=False, **data.SAMPLING))
        state.update(stage=tag + " speed", n=n)
        row = m.speed(p, 1, n, kind)
        require(not row["stopped"] and row["timings"]["draft_n"] <= row["cycles"], "speed failed")
        if variant.startswith("g"):
            row["groups"] = (W / (tag + ".log")).read_text().count("PPGROUP ")
            require(row["groups"] > 0, "group inactive")
        row.update(key=key, variant=variant, tag=tag)
        save(dest, row)
        print(tag, row["prefill"], row["decode"], row["ttft"], row["pp"])
        return row


def screen(n, count, variants):
    for i in range(count):
        for v in variants if i % 2 == 0 else variants[::-1]:
            measure(f"cold-{n}-{i}-{v}", v, n)
            state.update(completed=len(list(W.glob("cold-*[S23].json"))))


def reuse(tag="trace", info="trace"):
    from collections import Counter, defaultdict

    rows = defaultdict(list)
    offset = json.loads((W / (info + ".json")).read_text())["offset"]
    for line in (W / (tag + ".log")).read_bytes()[offset:].decode(errors="replace").splitlines():
        if not line.startswith("PPSET "):
            continue
        _, il, pos, n, w, h, *pairs = line.split()
        sets = {"c": {}, "f": {}}
        for pair in pairs:
            e, c = map(int, pair[1:].split(":"))
            require(e not in sets[pair[0]], "duplicate")
            sets[pair[0]][e] = c
        rows[int(il)].append(dict(pos=int(pos), n=int(n), w=int(w), hits=int(h), **sets))
    require(rows and all(sum(r["n"] for r in a) == 508 for a in rows.values()), "trace length")

    def group(a, g):
        u = all_c = fills = read = merged = hits = repeat = 0
        hist = Counter()
        for i in range(0, len(a), g):
            cpu = Counter()
            fi = set()
            for r in a[i : i + g]:
                cpu.update(r["c"])
                fi.update(r["f"])
                hits += r["hits"]
                all_c += len(r["c"])
                fills += len(r["f"])
                read += r["w"] * (len(r["c"]) + len(r["f"]))
                merged += r["w"] * len(r["f"])
                repeat += len(r["f"])
            require(len({r["w"] for r in a[i : i + g]}) == 1, "weight size")
            repeat -= len(fi)
            merged += a[i]["w"] * len(cpu)
            u += len(cpu)
            hist.update(cpu.values())
        return dict(
            cpu=all_c,
            union=u,
            fills=fills,
            repeated=repeat,
            bytes=read,
            merged=merged,
            hits=hits,
            hist=dict(hist),
            **{f"r{r}": sum(k * ((n + r - 1) // r) for n, k in hist.items()) for r in (1, 2, 3)},
        )

    report = {}
    for g in (1, 2, 4, 8):
        layers = {il: group(a, g) for il, a in rows.items()}
        total = Counter()
        hist = Counter()
        for d in layers.values():
            hist.update(d["hist"])
            total.update({k: v for k, v in d.items() if k != "hist"})
        for d in [*layers.values(), total]:
            d["rho"] = 1 - d["union"] / d["cpu"] if d["cpu"] else None
        total["hist"] = dict(hist)
        report[g] = dict(total=total, layers=layers)
        print(g, total)
    save(W / "reuse.json", report)
    save(W / "sets.json", rows)


def analyze_activity(root):
    import cd_analysis as ca

    cpu, gpu, _, kernels, copies = ca.read(root / "traceD")
    fid = [list(map(int, x.split()[1:])) for x in (root / "hostD").read_text().splitlines()]
    find = lambda word: [i for i, x in enumerate(kernels) if word in x[2]]
    join = find("moe_weighted_reduction")
    route = find("topk_moe_cuda")
    mm = find("mm_ids_helper")
    require(len(join) == len(cpu) == len(route) and len(gpu) == len(fid) == 448 and len(mm) == 896, "count")
    rows = []
    for j, (a, b, il, _) in enumerate(cpu):
        if il == 40 or len(rows) == 448:
            continue
        i = len(rows)
        start, submitted, layer, early = gpu[i]
        lo, hi = mm[2 * i], mm[2 * i + 1] + 2
        require(
            layer == il and early and start <= submitted <= a and route[j] < lo < hi == join[j] - 2, "order"
        )
        end = kernels[hi][1]
        reduction = kernels[join[j]][0]
        left = kernels[join[j - 1]][1] if j else kernels[0][0]
        require(left <= kernels[route[j]][0] < a < b <= reduction and end <= reduction, "time")
        dma = [x for x in copies if left <= x[0] < reduction]
        n, hits, weighted, c, p, f, ev, size, req, ns, *hist = fid[i]
        require(sum(x[2] for x in dma) == size, "weight DMA")
        expert = [x[:2] for x in kernels[lo : hi + 1]]
        times = dict(
            cpu=b - a,
            gpu_expert=ca.length(expert),
            dma=ca.length([x[:2] for x in dma]),
            wait_cpu=max(0, b - end),
            wait_gpu=max(0, end - b),
            join_gap=reduction - max(b, end),
            overlap=ca.overlap([(a, b)], expert),
            decision=ns,
        )
        rows.append(
            dict(
                layer=il,
                ubatch=i // 28,
                n=n,
                hits=hits,
                cpu=c,
                fills=f,
                bytes=size,
                us={k: t / 1000 for k, t in times.items()},
            )
        )
    require(len(rows) == 448 and sum(x["n"] for x in rows) == 508 * 28, "host coverage")
    return dict(total_ms={k: sum(x["us"][k] for x in rows) / 1000 for k in rows[0]["us"]}, rows=rows)


def cupti():
    import cd_trace

    free()
    # MTP can sample beyond the requested output count. Stop activity at the first sample.
    sampler = (HERE / "sampler.cpp").read_text()
    sampler = (
        sampler[: sampler.index("    using clock =")]
        + """
    const auto token = nano_forced_sample(sampler,ctx,idx,grammar_first);
    finish_trace();
    return token;
}
"""
    )
    (W / "sampler.inc").write_text(sampler)
    cfg = dict(features={"NANO_TF_DIR": str(W)})
    cd_trace.setup(cfg, W, "trace")
    cfg["features"]["LD_PRELOAD"] = cfg["hook"]
    (W / "arm").unlink(missing_ok=True)
    with server("activity2", F, cfg["features"]):
        ids = m.cd_input(512, "fixed")
        client.fetch("/completion", dict(prompt=ids[32:96], n_predict=8, cache_prompt=False, **data.SAMPLING))
        log = W / "activity2.log"
        offset = log.stat().st_size
        (W / "arm").touch()
        v = client.fetch("/completion", dict(prompt=ids, n_predict=8, cache_prompt=False, **data.SAMPLING))
        print(v["timings"])
    (W / "trace").replace(W / "traceD")
    (W / "hostD").write_text(
        "\n".join(
            x
            for x in log.read_bytes()[offset:].decode(errors="replace").splitlines()
            if x.startswith("FID ") and int(x.split()[1]) > 2
        )
    )
    result = analyze_activity(W)
    save(W / "activity.json", result)
    print(result["total_ms"])
    (W / "traceD").unlink()


def hook():
    src = fiddler_build.SRC
    sp.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            *["-I" + str(src / x) for x in ("include", "common", "ggml/include")],
            HERE / "mtp_hook.cpp",
            "-ldl",
            "-o",
            W / "tf.so",
        ],
        check=True,
    )
    code = (HERE / "mtp_quality.cpp").read_text().replace("i < 256", 'i < atoi(getenv("PP_ROWS"))')
    code = code.replace("int    above = 0;", "double mx=0; int above=0;").replace(
        "above +=", "mx=max(mx,abs(double(a[j])-b[j])); above +="
    )
    code = code.replace("%d %d\\n", "%d %d %g\\n").replace("above < 5);", "above < 5,mx);")
    (W / "compare.cpp").write_text(code)
    sp.run(["g++", "-O3", "-std=c++17", W / "compare.cpp", "-o", W / "compare"], check=True)


def compare(ref, test, k):
    import math
    import statistics as st

    env = dict(os.environ, PP_ROWS=str(k))
    a = sp.check_output(
        [W / "compare", W / (ref + ".bin"), W / (test + ".bin"), W / (ref + ".ids")], env=env, text=True
    )
    kl, d, t, five, mx = zip(*(map(float, x.split()) for x in a.splitlines()))
    require(len(d) == k, "positions")
    mean = st.mean
    return dict(
        kl=mean(kl),
        p99=client.percentile(kl, 0.99),
        nll=mean(d),
        ppl_ratio=math.exp(mean(d)),
        top1=mean(t),
        top5=mean(five),
        max_logits=max(mx),
        max_kl=max(kl),
        passed=mean(kl) <= 0.001
        and client.percentile(kl, 0.99) <= 0.01
        and mean(t) >= 0.99
        and abs(mean(d)) <= 0.01,
    )


def quality(v):
    import mtp_fs as fs

    fs.W = W
    hook()
    report = {}
    with server(
        "tf-" + v, F if v in ("S", "repeat") else W / v, dict(LD_PRELOAD=str(W / "tf.so"), MTP_DIR=str(W))
    ):
        for n, k in ((256, 128), (8192, 256)):
            ids = m.cd_input(n, "fixed")
            name = f"tf-{v}-{n}"
            ref = f"tf-S-{n}"
            fixed = [] if v == "S" else list(map(int, (W / (ref + ".ids")).read_text().split()))
            state.update(stage="tf-" + v, n=n, k=k)
            fs.diagnostic(ids, k, "tf", name, fixed)
            if v.startswith("g"):
                require("PPGROUP " in (W / ("tf-" + v + ".log")).read_text(), "group missing")
            if v != "S":
                result = compare(ref, name, k)
                report[n] = result
                save(W / ("quality-" + v + ".json"), report)
                print(result)
                restoration(v)
                require(result["passed"], "TF failed")
                (W / (name + ".bin")).unlink()


def lease():
    import select
    import signal

    require(sys.argv[1] == "stable", "only stable")
    variant = (W / "lease-variant").read_text().strip()
    require(variant in ("S", "r2", "r3", "g2", "g4", "g2r3", "g4r3"), "variant")
    signal.signal(signal.SIGHUP, lambda *a: sys.exit(1))
    with server("launcher-" + variant, F if variant == "S" else W / variant) as proc:
        print("NANO_READY", flush=True)
        while proc.poll() is None:
            if select.select([sys.stdin], [], [], 2)[0] and not sys.stdin.buffer.read(1):
                return
        raise RuntimeError("unexpected exit")


def select_lease(v):
    require(W.parent == ROOT and W.name.startswith("long-pp-"), "not a private run")
    require(v in ("S", "r2", "r3", "g2", "g4", "g2r3", "g4r3"), "variant")
    (W / "lease-variant").write_text(v)
    lease_file = HERE / "read_lease.py"
    old = HERE / "read_lease.orig"
    if not old.exists():
        lease_file.rename(old)
    lease_file.write_text("from pp250 import lease\nlease()\n")


def replay():
    free()
    orig = ROOT / "logs/moe-screen-dec27/overlap-libs"
    d = W / "replay"
    d.mkdir(exist_ok=True)
    for h in ("pp_multi.h", "pp_replay.h"):
        shutil.copy(HERE / h, d)
    s = (orig / "ggml-cpu.c").read_text()
    key = "static void ggml_compute_forward_mul_mat_id_one_chunk("
    s = layer_build.replace(s, key, '#include "pp_replay.h"\n' + key)
    key = "    ggml_compute_forward_mul_mat_id_scale(params, dst);"
    s = layer_build.replace(s, key, "    pp_replay(params,dst,matrix_rows,matrix_row_counts);\n" + key)
    (d / "ggml-cpu.c").write_text(s)
    (d / "libggml-cpu.so.1").unlink(missing_ok=True)
    sp.run(["python3", orig / "build.py"], cwd=d, check=True)
    trace_dir = layer_build.build(
        W,
        ROOT,
        "B",
        300,
        prefill=True,
        replay=False,
        variant=trace_patch,
        inputs_extra=[HERE / "fiddler.h", HERE / "fiddler_build.py", Path(__file__)],
    )
    shutil.copy(trace_dir / "libllama.so.1", d)
    (W / "replay-arm").unlink(missing_ok=True)
    with server(
        "replay", d, dict(PP_ARM=str(W / "replay-arm"), NANO_FID_PROFILE="1", NANO_MOE_HOST_PROFILE="1")
    ):
        ids = m.cd_input(512, "fixed")
        client.fetch("/completion", dict(prompt=ids[32:96], n_predict=8, cache_prompt=False, **data.SAMPLING))
        offset = (W / "replay.log").stat().st_size
        (W / "replay-arm").touch()
        v = client.fetch("/completion", dict(prompt=ids, n_predict=16, cache_prompt=False, **data.SAMPLING))
        require(v["timings"]["prompt_n"] == 512 and not v["timings"]["cache_n"], "trace")
        save(W / "replay-input.json", dict(offset=offset, t=v["timings"]))
        reuse("replay", "replay-input")
        print(v["timings"])
    rows = [
        list(map(int, x.split()[1:]))
        for x in (W / "replay.log").read_text().splitlines()
        if x.startswith("PPREPLAY ")
    ]
    require(len(rows) == 216, "missing replay")
    save(W / "replay.json", rows)


def summarize(rows):
    import statistics as st

    out = {}
    for key, tokens in (("prefill", sum(x["n"] for x in rows)), ("decode", sum(x["k"] - 1 for x in rows))):
        values = [x[key] for x in rows]
        seconds = sum(x["timings"]["prompt_ms" if key == "prefill" else "predicted_ms"] for x in rows) / 1000
        out[key] = dict(
            median=st.median(values),
            rate=tokens / seconds,
            seconds=seconds,
            ms=1000 * seconds / tokens,
            minimum=min(values),
            maximum=max(values),
        )
    for key in ("e2e", "ttft", "rate", "mean"):
        out[key] = st.median(x[key] for x in rows)
    out["estimate_s"] = [
        p / out["prefill"]["rate"] + d / out["decode"]["rate"]
        for p, d in ((30000, 100000), (100000, 100000), (100000, 10000))
    ]
    return out


def judge(ref, test):
    import statistics as st

    require(len(ref) == len(test) and len(ref) > 0, "pairs")
    for a, b in zip(ref, test):
        require((a["input_sha256"], a["k"]) == (b["input_sha256"], b["k"]), "pair mismatch")
    verdict = dict(S=summarize(ref), candidate=summarize(test))
    for key in ("prefill", "decode"):
        differences = [b[key] - a[key] for a, b in zip(ref, test)]
        median = st.median(differences)
        mad = st.median(abs(x - median) for x in differences)
        verdict[key] = dict(
            differences=differences, median=median, mad=mad, wins=sum(x > 0 for x in differences)
        )
    pp = verdict["prefill"]
    tg = verdict["decode"]
    verdict["passed"] = (
        pp["median"] > pp["mad"]
        and pp["wins"] > len(ref) / 2
        and verdict["candidate"]["prefill"]["median"] > verdict["S"]["prefill"]["median"]
        and not (tg["median"] < -tg["mad"] and tg["wins"] == 0 and len(ref) > 1)
    )
    return verdict


def paired(n, v, count, kind="fixed"):
    ref = []
    test = []
    for i in range(count):
        for name in ["S", v] if i % 2 == 0 else [v, "S"]:
            prefix = "cold" if n < 8192 else kind + "-" + v
            row = measure(f"{prefix}-{n}-{i}-{name}", name, n, kind)
            (ref if name == "S" else test).append(row)
    decision = judge(ref, test)
    save(W / f"gate-{n}-{v}-{kind}.json", decision)
    return decision["passed"]


def aggregate():
    import collections
    import csv

    by = collections.defaultdict(list)
    fields = [
        "tag",
        "variant",
        "kind",
        "n",
        "k",
        "prefill",
        "decode",
        "ttft",
        "e2e",
        "cycles",
        "accepted",
        "rejected",
        "rate",
        "mean",
        "input_sha256",
    ]
    with (W / "runs.csv").open("w") as h:
        writer = csv.DictWriter(h, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for p in sorted(W.glob("*.json")):
            if not p.name.startswith(("cold-", "mixed-", "fixed-", "held-")) or ".args." in p.name:
                continue
            row = json.loads(p.read_text())
            if "timings" not in row:
                continue
            writer.writerow(row)
            by[f"{row['kind']}-{row['n']}-{row['variant']}"].append(row)
    save(W / "summary.json", {k: summarize(a) for k, a in by.items()})


def fingerprint():
    free()
    files = sorted(F.iterdir()) + [
        ROOT / "linux-baseline.sh",
        P / "start-nano-fast.sh",
        P / "nano-profiles.py",
        P / "nano-profiles.json",
        ROOT / "logs/moe-screen-dec27/overlap-libs/ggml-cpu.c",
        ROOT / "logs/moe-screen-dec27/overlap-libs/build.py",
    ]
    env = dict(os.environ, LD_LIBRARY_PATH=str(F))
    version = sp.check_output([F / "llama-server", "--version"], env=env, stderr=sp.STDOUT, text=True)
    models = sorted((P / "models").glob("*Nano*.gguf"))
    hashes = W / "hashes"
    if not hashes.exists():
        hashes.write_text(out("sha256sum", *models, *sorted(F.iterdir())) + "\n")
    require(len(hashes.read_text().splitlines()) == 13, "hashes")
    if (W / "environment.json").exists():
        verify_environment()
    save(
        W / "environment.json",
        dict(
            files={str(x): data.file_hash(x) for x in files},
            version=version,
            model_stat={x.name: [x.stat().st_size, x.stat().st_mtime_ns] for x in models},
            features=meta("features", "FSM1"),
            settings=meta("settings", "FSM1"),
            gpu=out("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"),
            cpu=out("lscpu").splitlines()[:20],
        ),
    )


def functional(v):
    with server("functional2-" + v, F if v == "S" else W / v):
        ids = m.cd_input(2048, "fixed")

        def request(prompt, k, cache):
            begin = time.monotonic()
            first = None
            tokens = []
            payload = dict(
                prompt=prompt,
                n_predict=k,
                id_slot=0,
                cache_prompt=cache,
                stream=True,
                return_tokens=True,
                timings_per_token=True,
                **data.SAMPLING,
            )
            with client.request("/completion", payload) as res:
                for now, e in client.events(res):
                    if e.get("tokens"):
                        first = first or now
                        tokens.extend(e["tokens"])
            t = e["timings"]
            print(
                "request",
                len(prompt),
                cache,
                len(tokens),
                e.get("tokens_predicted"),
                e.get("tokens_evaluated"),
                t,
                flush=True,
            )
            require(
                t["predicted_n"] == k and not e["truncated"] and t["prompt_n"] + t["cache_n"] == len(prompt),
                "warm counts",
            )
            return dict(
                ttft=first - begin, e2e=now - begin, t=t, sse_ids=len(tokens), hash=data.token_hash(tokens)
            )

        history = request(ids[:1536], 1, False)
        warm = request(ids, 128, True)
        cold = request(ids, 128, False)
        save(W / f"warm-{v}.json", dict(history=history, warm=warm, cold=cold))
        require(warm["t"]["cache_n"] > 0 and not cold["t"]["cache_n"], "reuse")
        results = m.functional(v)
        require(
            results["arithmetic"]["passed"]
            and results["code"]["passed"]
            and results["responses_tool"]
            and results["retrieval"]["passed"]
            and any(x in (results["image"] or "").lower() for x in ("moon", "lunar", "apollo")),
            "function",
        )


def inputs(n, kind):
    if n == 256 and kind == "fixed":
        ids = m.f.fixture(n)
        path = W / "fixture256.json"
        if not path.exists():
            save(path, ids)
        require(ids == json.loads(path.read_text()), "256 ID mismatch")
        return ids
    if n <= 8192 and kind in ("fixed", "mixed"):
        return original_input(n, kind)
    require(n in (8192, 32768, 100000), "length")
    files = [
        HERE / "client.py",
        HERE / "EVALUATION.md",
        HERE / "mtp_measure.py",
        HERE.parents[1] / "src/llama-graph.cpp",
        HERE.parents[1] / "src/llama-context.cpp",
    ]
    text = "".join(p.read_text() for p in files)
    if kind == "held":
        text = "".join(
            '{"tool":"check","exit":0,"file":"module-%d.py"}\n' % i + text[i : i + 370]
            for i in range(0, min(len(text), 50000), 370)
        )

    def enc(s, bos=False):
        return client.fetch("/tokenize", dict(content=s, add_special=bos, parse_special=False))["tokens"]

    tail = enc("\nDescribe the test assumptions and identify one edge case.")
    ids = enc(text[: n * 5], True)[: n - len(tail)] + tail
    require(len(ids) == n, "document length")
    return ids


original_input = m.cd_input
m.cd_input = inputs


def stages():
    choices = ["r3", "r2"]
    for n in (512, 2048):
        screen(n, 2, ["S", *choices])

        def verdict(v, k):
            load = lambda i, x: json.loads((W / f"cold-{n}-{i}-{x}.json").read_text())
            return judge([load(i, "S") for i in range(k)], [load(i, v) for i in range(k)])

        pending = []
        decisions = {}
        for v in choices:
            d = verdict(v, 2)
            if d["prefill"]["wins"] == 1 or (d["prefill"]["wins"] == 2 and not d["passed"]):
                pending.append(v)
            else:
                decisions[v] = d
        if pending:
            screen(n, 3, ["S", *pending])
            for v in pending:
                decisions[v] = verdict(v, 3)
        save(W / f"decision-{n}.json", decisions)
        aggregate()
        choices = [v for v in choices if decisions[v]["passed"]]
        print(n, "survive", choices, flush=True)
        if not choices:
            save(W / "shortlist.json", [])
            return
    save(W / "shortlist.json", choices)


def check(v):
    from collections import defaultdict

    free()
    d = W / ("observe-" + v)
    d.mkdir(exist_ok=True)
    cfg = dict(NANO_TF_DIR=str(d), NANO_FID_PROFILE="1", LD_PRELOAD=str(d / "observe.so"))
    shutil.copy(HERE / "pp_state.inc", d / "sampler.inc")
    source = (HERE / "cd_check.cpp").read_text()
    start = source.index("    auto h=fingerprint")
    end = source.index("    fflush(fp);")
    source = (
        source[:start]
        + r"""
    int width=output ? buf.size() : t->ne[0];
    for (int i=0;i<(int)buf.size();i+=width) {
        auto h=fingerprint(buf.data()+i,width*4);
        if (!output) {
            GGML_ASSERT(t->type==GGML_TYPE_I32);
            std::sort(buf.begin()+i,buf.begin()+i+width);
        } else {
            GGML_ASSERT(t->type==GGML_TYPE_F32);
            for (int value:buf) {
                float f;
                memcpy(&f,&value,4);
                GGML_ASSERT(std::isfinite(f));
            }
        }
        fprintf(fp,"%s %d %lx %lx\n",t->name,width,h,fingerprint(buf.data()+i,width*4));
    }
"""
        + source[end:]
    )
    (d / "observe.cpp").write_text(source)
    src = fiddler_build.SRC
    sp.run(
        [
            "g++",
            "-O2",
            "-shared",
            "-std=c++17",
            "-fPIC",
            "-I" + str(HERE),
            "-I" + str(src / "include"),
            "-I" + str(src / "ggml/include"),
            d / "observe.cpp",
            "-ldl",
            "-o",
            d / "observe.so",
        ],
        check=True,
    )
    with server("observe-" + v, F if v == "S" else W / v, cfg):
        ids = m.cd_input(256, "fixed")
        (d / "arm").touch()
        response = client.fetch(
            "/completion", dict(prompt=ids, n_predict=4, cache_prompt=False, **data.SAMPLING)
        )
        require(response["timings"]["prompt_n"] == 256, "observe")

    def values(folder):
        result = defaultdict(list)
        for line in (folder / "check").read_text().splitlines():
            name, width, h, s = line.rsplit(None, 3)
            if " " in name or name == "ffn_moe_topk-40":
                continue
            result[name].append((width, h, s))
        return result

    ref = W / "observe-S"
    a, b = values(ref), values(d)
    require(a and a.keys() == b.keys(), "taps")
    layers = {}
    for name, x in a.items():
        y = b[name]
        require(len(x) == len(y), "length " + name)
        changed = [i for i, (u, w) in enumerate(zip(x, y)) if u != w]
        layers[name] = dict(
            n=len(x),
            first=min(changed, default=None),
            changed=len(changed),
            order_only=sum(x[i][0] == y[i][0] and x[i][2] == y[i][2] for i in changed),
        )
    report = dict(
        layers=layers,
        state=(d / "state").read_text(),
        state_match=(d / "state").read_text() == (ref / "state").read_text(),
    )
    save(W / f"observe-{v}.json", report)
    print(v, report["state_match"], sum(x["changed"] for x in layers.values()))


def window_patch(d):
    fiddler_build.inject(d)
    sub = layer_build.replace
    model = d / "nemochonk.cpp"
    key = "    for (int il = 0; il < n_layer; ++il) {"
    model.write_text(
        '#include "pp_window.h"\n' + sub(model.read_text(), key, '    #include "pp_window.inc"\n' + key)
    )
    context = d / "llama-context.cpp"
    s = context.read_text().replace('#include "llama-moe-cache.h"', "")
    key = "        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);"
    s = sub(
        s,
        key,
        r"""
        unsigned width = 1;
        const char * pp = getenv("PP_GROUP");
        if (pp && ubatch.pos && ubatch.pos[0]>0 && ubatch.n_tokens==32 && ubatch.token && ubatch.n_seqs_unq==1 &&
            !ubatch.has_embd() && !n_outputs && cparams.ctx_type==LLAMA_CONTEXT_TYPE_DEFAULT &&
            n_outputs_all<=1 && !has_samplers && !cparams.embeddings && !layer_inp_dev) {
            unsigned count = atoi(pp);
            GGML_ASSERT(count==2 || count==4);
            if (n_tokens_prev+32*count<n_tokens_all && ubatch.pos[0]%256+32*count<=256) {
                width=count;
                fprintf(stderr,"PPGROUP %u %u %d %d\n",width,(unsigned)n_tokens_prev,write_h_nextn,cparams.embeddings_nextn);
            }
        }
        pp_window::group = width;
        pp_window::owners.clear();
        pp_window::hidden.clear();
"""
        + key
        + """
        pp_window::group = 1;
""",
    )
    s = sub(
        s,
        "if (!graph_reuse_disable && gf_res_prev_active",
        "if (pp_window::group==1 && !graph_reuse_disable && gf_res_prev_active",
    )
    key = "        res->set_inputs(&ubatch);\n\n        //LLAMA_LOG_INFO("
    s = sub(
        s,
        key,
        """        if (pp_window::group==1) {
            res->set_inputs(&ubatch);
        } else {
            gf_res_prev_active = nullptr;
            pp_window::mark(res->inputs.size(),pp_window::group-1);
            for (unsigned b=0;b<pp_window::group;++b) {
                if (b) GGML_ASSERT(mctx->next() && mctx->apply());
                const auto & u=mctx->get_ubatch();
                GGML_ASSERT(u.n_tokens==32 && u.token && u.pos[0]==ubatch.pos[0]+(int)b*32);
                for (size_t i=0;i<res->inputs.size();++i) {
                    if (pp_window::owners[i]==b) res->inputs[i]->set_input(&u);
                }
            }
        }

        //LLAMA_LOG_INFO(""",
    )
    s = sub(s, "        n_tokens_prev  += ubatch.n_tokens;", "        n_tokens_prev  += ubatch.n_tokens*width;")
    key = "                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));"
    s = sub(
        s,
        key,
        """                for (auto * saved : pp_window::hidden) {
                    auto backend_saved = ggml_backend_sched_get_tensor_backend(sched.get(), saved);
                    ggml_backend_tensor_get_async(backend_saved,saved,embd_nextn_out,0,n_rows*n_embd*sizeof(float));
                    embd_nextn_out += n_rows*n_embd;
                }
"""
        + key,
    )
    key = "            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());"
    s = sub(
        s,
        key,
        key
        + """
            for (unsigned b=1;b<width;++b) {
                for (auto index : batch_idxs) embd_batch_idxs.push_back(index+b*32);
            }""",
    )
    s = sub(
        s,
        "uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());",
        "uint32_t res = 4*std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());",
    )
    context.write_text('#include "pp_window.h"\n' + s)
    cache = d / "llama-moe-cache.cpp"
    s = cache.read_text()
    s = sub(s, "n_tokens > max_batch ||", "n_tokens > 128 ||")
    s = sub(s, "if (offloads(n_tokens)) {", "if (n_tokens<=32 && offloads(n_tokens)) {")
    key = "        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));"
    s = sub(
        s,
        key,
        """        auto * host = build(cur, selected_experts, lookup.cpu_ids, false, user_data);
        if (lookup.cpu_ids->ne[1]>32) {
            auto * t=host;
            int marked=0;
            while (t && t!=cur) {
                if (t->op==GGML_OP_MUL_MAT_ID) {
                    ggml_backend_sched_set_tensor_backend(g.sched,t,g.backend_cpu);
                    marked++;
                    t=t->src[1];
                    if (marked==2) break;
                } else {
                    t=t->src[0];
                }
            }
            GGML_ASSERT(marked==2);
        }
        experts = ggml_add(g.ctx0, experts, host);""",
    )
    cache.write_text(s)
    s = (
        (HERE / "fiddler.h")
        .read_text()
        .replace("bool,33", "bool,129")
        .replace("++counts[e] <= 32", "++counts[e] <= 128")
    )
    s = s.replace("array<int,33>", "array<int,129>")
    (d / "fiddler.h").write_text(s)


def build_window():
    free()
    import types

    code = (HERE / "layer_build.py").read_text()
    code = layer_build.replace(code, '(("llama-context.cpp",) if replay else ())', '("llama-context.cpp",)')
    mod = types.ModuleType("pp_builder")
    mod.__file__ = str(HERE / "layer_build.py")
    exec(compile(code, mod.__file__, "exec"), mod.__dict__)
    d = mod.build(
        W,
        ROOT,
        "B",
        300,
        prefill=True,
        replay=False,
        variant=window_patch,
        inputs_extra=[
            HERE / x for x in ("pp_window.h", "pp_window.inc", "fiddler.h", "fiddler_build.py", "pp250.py")
        ],
    )
    print(d)
    for v in ("g2", "g4", "g2r3", "g4r3"):
        dest = W / v
        dest.mkdir(exist_ok=True)
        shutil.copy(d / "libllama.so.1", dest)
        shutil.copy((W / "r3" if v.endswith("r3") else F) / "libggml-cpu.so.1", dest)


def restoration(v):
    import mmap

    log = (W / ("tf-" + v + ".log")).read_text()
    entries = log.split("MTPTRACE start ")[1:]
    report = {}
    for n, k, segment in zip((256, 8192), (128, 256), entries):
        name = f"tf-{v}-{n}"
        ref = f"tf-S-{n}"
        a = W / (ref + ".bin")
        b = W / (name + ".bin")
        detail = {"accepted": [], "rejected": []}
        removes = []
        step = None
        for line in segment.splitlines():
            if line.startswith("MTPTRACE draft "):
                _, _, _, _, size, index = line.split()
                require(int(size) <= 1, "depth")
                step = int(index)
            if line.startswith("MTPTRACE remove "):
                removes.append(int(line.split()[-1]))
            if line.startswith("MTPTRACE accept ") and step is not None:
                size, r = map(int, line.split()[-2:])
                if size == 1 and step + r < k:
                    detail["accepted" if r else "rejected"].append(step + r)
                step = None
        d = dict(removes=len(removes), failures=removes.count(0))
        if b.exists() and b.stat().st_size == k * 1048576:
            with a.open("rb") as h1, b.open("rb") as h2:
                with (
                    mmap.mmap(h1.fileno(), 0, access=mmap.ACCESS_READ) as x,
                    mmap.mmap(h2.fileno(), 0, access=mmap.ACCESS_READ) as y,
                ):
                    for label, indices in detail.items():
                        same = 0
                        one = 0
                        for i in indices:
                            s = i * 1048576
                            left = x[s : s + 1048576]
                            right = y[s : s + 1048576]
                            if left == right:
                                one += 1
                                same += 1
                            else:
                                top = lambda buf: max(enumerate(memoryview(buf).cast("f")), key=lambda p: p[1])[
                                    0
                                ]
                                one += top(left) == top(right)
                        d[label] = dict(positions=len(indices), identical=same, top1=one)
        else:
            prior = W / ("restoration-" + v + ".json")
            old = json.loads(prior.read_text()).get(str(n), {}) if prior.exists() else {}
            for label, indices in detail.items():
                d[label] = old.get(label, dict(positions=len(indices)))
        report[n] = d
    save(W / ("restoration-" + v + ".json"), report)
    print(report)


def verify_environment():
    env = json.loads((W / "environment.json").read_text())
    for name, sha in env["files"].items():
        require(data.file_hash(Path(name)) == sha, "dependency changed: " + name)
    for name, info in env["model_stat"].items():
        st = (P / "models" / name).stat()
        require([st.st_size, st.st_mtime_ns] == info, "model changed: " + name)
    require(
        meta("resolve", "stable") == "FSM1"
        and meta("features", "FSM1") == env["features"]
        and meta("settings", "FSM1") == env["settings"],
        "profile changed",
    )


def finals():
    winners = []
    for v in json.loads((W / "shortlist.json").read_text()):
        validate_variant(v)
        q = json.loads((W / f"quality-{v}.json").read_text())
        require(all(q[str(n)]["passed"] for n in (256, 8192)), "TF gate")
        functional(v)
        if not all([paired(8192, v, 5, kind) for kind in ("fixed", "mixed")]):
            continue
        if not paired(8192, v, 3, "held"):
            continue
        if paired(32768, v, 3, "fixed"):
            gate = json.loads((W / f"gate-32768-{v}-fixed.json").read_text())
            winners.append((gate["candidate"]["prefill"]["median"], v))
    if winners:
        paired(100000, max(winners)[1], 3, "fixed")
    aggregate()


def validate_variant(v):
    require(v in ("S", "repeat", "r2", "r3", "g2", "g4", "g2r3", "g4r3"), "invalid profile")


def main(cmd):
    if cmd in ("quality", "functional", "check", "restore", "lease"):
        validate_variant(sys.argv[2])
    if cmd == "paired":
        validate_variant(sys.argv[3])
    if cmd in (
        "smoke",
        "trace",
        "replay",
        "cupti",
        "screen",
        "stages",
        "paired",
        "finals",
        "quality",
        "functional",
        "check",
    ):
        verify_environment()
    if cmd in ("replay", "cupti", "quality", "functional", "check", "lease"):
        require((W / "verified.json").exists(), "run smoke first")
    if cmd == "cpu":
        cpu()
    elif cmd == "finals":
        finals()
    elif cmd == "window":
        build_window()
    elif cmd == "stages":
        stages()
    elif cmd == "smoke":
        smoke()
    elif cmd == "screen":
        screen(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
    elif cmd == "trace":
        diagnostic()
    elif cmd == "reuse":
        reuse()
    elif cmd == "cupti":
        cupti()
    elif cmd == "quality":
        quality(sys.argv[2])
    elif cmd == "lease":
        select_lease(sys.argv[2])
    elif cmd == "replay":
        replay()
    elif cmd == "paired":
        paired(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5])
    elif cmd == "env":
        fingerprint()
    elif cmd == "restore":
        restoration(sys.argv[2])
    elif cmd == "check":
        check(sys.argv[2])
    elif cmd == "summary":
        aggregate()
    elif cmd == "functional":
        functional(sys.argv[2])
    else:
        raise ValueError(cmd)


if __name__ == "__main__":
    cmd = sys.argv[1]
    import fcntl

    require(W.parent == ROOT and W.name.startswith("long-pp-"), "private directory")
    lock = (W / "campaign.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    done = threading.Event()
    worker = threading.Thread(target=progress, daemon=True)
    worker.start()
    try:
        publish()
        main(cmd)
        state.update(stage=cmd + " complete")
    except BaseException:
        state.update(stage=cmd + " failed")
        raise
    finally:
        done.set()
        worker.join()
        publish()
