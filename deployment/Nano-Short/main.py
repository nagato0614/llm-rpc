from profiles import B, C, effective, separate_diagnostic
from policy import INITIAL, REGRESSION, limit, reserve, Reserved
import argparse, fcntl, traceback, shutil, datetime, uuid
from runtime import *
from grade import isolation, judge, grade
from report import render, pairs

runs = W / "runs"


def identity(spec, block):
    return digest(
        [
            spec,
            read("sources.json"),
            sha("runtime.py"),
            [(q["id"], q["request"], q["ids"]) for q in block],
        ]
    )


def complete(folder, key, block):
    try:
        stamp = read(folder / "complete.json")
        if stamp["identity"] != key:
            return False
        chain = []
        for q in block:
            r = read(folder / (q["id"] + ".json"))
            validate(q, r)
            chain.append(digest([chain[-1:] or [], q["id"], r]))
        return stamp["history"] == chain and all(
            sha(folder / f) == v for f, v in stamp["files"].items()
        )
    except (OSError, ValueError, AssertionError, KeyError):
        return False


def seal(folder, key, block):
    chain = []
    for q in block:
        r = read(folder / (q["id"] + ".json"))
        validate(q, r)
        chain.append(digest([chain[-1:] or [], q["id"], r]))
    save(
        folder / "complete.json",
        dict(
            identity=key,
            history=chain,
            files={
                p.name: sha(p)
                for p in folder.iterdir()
                if p.suffix in [".json", ".log"] and p.name != "complete.json"
            },
        ),
    )


def spent(d):
    if not (d / "budget.json").exists():
        return 0
    b = read(d / "budget.json")
    return b["used"] + (max(0, time.time() - b["started"]) if b["started"] else 0)


class Deadline(Exception):
    pass


def timeout(*args):
    raise Deadline("time limit")


@contextlib.contextmanager
def budget(d):
    old = spent(d)
    if old >= limit(d):
        raise Deadline()
    start = time.monotonic()
    save(d / "budget.json", dict(used=old, started=time.time()))
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, limit(d) - old)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        save(d / "budget.json", dict(used=old + time.monotonic() - start, started=None))


def mem():
    m = dict(
        re.findall(
            r"^(SwapFree|SwapTotal):\s+(\d+)", Path("/proc/meminfo").read_text(), re.M
        )
    )
    return (int(m["SwapTotal"]) - int(m["SwapFree"])) / 1024, int(
        re.search(r"oom_kill (\d+)", Path("/proc/vmstat").read_text())[1]
    )


@contextlib.contextmanager
def monitor(folder):
    swap, oom = mem()
    samples = []
    done = threading.Event()
    t = time.monotonic()

    observations = []
    intervals = {}

    def ticks():
        cpu = list(
            map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9])
        )
        return sum(cpu), sum(cpu[3:5])

    def sample():
        last, idle = ticks()
        while not done.is_set():
            v, gpu = map(
                int,
                run(
                    "nvidia-smi",
                    "--query-gpu=memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ).split(","),
            )
            now, rest = ticks()
            ram = dict(
                re.findall(
                    r"^(MemTotal|MemAvailable):\s+(\d+)",
                    Path("/proc/meminfo").read_text(),
                    re.M,
                )
            )
            observations.append(
                dict(
                    t=time.monotonic(),
                    gpu=gpu,
                    cpu=100 * (1 - (rest - idle) / max(1, now - last)),
                    ram=(int(ram["MemTotal"]) - int(ram["MemAvailable"])) / 1024,
                    vram=v,
                    swap=mem()[0],
                    oom=mem()[1],
                )
            )
            last, idle = now, rest
            samples.append([round(time.monotonic() - t, 3), v, mem()[0]])
            done.wait(0.5)

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield intervals
    finally:
        done.set()
        worker.join(3)
        save(folder / "usage.json", dict(samples=observations, intervals=intervals))
        save(folder / "samples.json", samples)
        save(
            folder / "resource.json",
            dict(
                seconds=time.monotonic() - t,
                peak=max([v for _, v, _ in samples] + [0]),
                swap_start=swap,
                swap_delta=max([v - swap for _, _, v in samples] + [0]),
                oom=mem()[1] - oom,
            ),
        )


def tests(bank):
    assert __debug__
    isolation()
    assert list(map(len, bank)) == [16, 16]
    assert len({q["id"] for b in bank for q in b}) == 32
    for b in bank:
        assert [sum(q["id"][0] == k for q in b) for k in "GHMRTJ"] == [3, 3, 3, 2, 3, 2]
        assert sorted(q["target"] for q in b if "target" in q) == [2048, 8192]
        for q in b:
            k = q["id"][0]
            v = q["key"]
            s = {
                "G": v,
                "M": v,
                "J": json.dumps(v),
                "H": q.get("reference"),
                "R": " ".join(v) if k == "R" else "",
            }.get(k, "何名ですか？" if v == "ask" else "15")
            calls = []
            if k == "T" and isinstance(v, list):
                calls = [dict(name=v[0], arguments=json.dumps(v[1]))]
                assert not judge(q, "", calls * 2)
                assert not judge(q, "", [dict(name=v[0], arguments="{}")])
            assert judge(q, s, calls), q["id"]
            assert not judge(q, "invalid", []) and not judge(q, "", [])
            if k == "H":
                assert not judge(q, "def " + v["entry"] + "(*a): raise Exception()", [])
            if k == "J":
                assert not judge(q, s + " explanation", [])
    q = dict(id="G1", key="42", ids=[1], request={"seed": 42}, cap=1)
    row = dict(
        input_hash=digest([1]),
        timings=dict(prompt_n=1, predicted_n=1, cache_n=0, prompt_ms=1, predicted_ms=1),
        response=dict(
            status="incomplete",
            output=[],
            usage=dict(
                input_tokens=1,
                output_tokens=1,
                input_tokens_details=dict(cached_tokens=0),
            ),
        ),
        ttft=0.1,
        e2e=0.2,
        truncated=False,
    )
    assert (
        grade(q, None)["status"] == "missing"
        and grade(q, row)["status"] == "fail"
        and grade(q, row)["capped"]
    )
    assert not judge(dict(id="J", key=dict(x=False)), '{"x":0}', [])
    assert (
        route("LWREQUEST 256 0 1 256\nLWBEGIN 220 0 40\nLWEND 220", 256)["normal"] == 36
    )
    assert route("LWREQUEST 256 0 1 256\nLWBEGIN 220 0 40", 256)["lw"] == None
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        key = identity("a", [q])
        save(d / "G1.json", row)
        assert not complete(d, key, [q])
        seal(d, key, [q])
        assert complete(d, key, [q]) and not complete(d, identity("b", [q]), [q])
        assert grade(q, read(d / "G1.json")) == grade(q, row)
        assert not complete(d, key, [dict(q, ids=[2])])
        with budget(d):
            time.sleep(0.01)
        a = spent(d)
        with budget(d):
            assert spent(d) >= a > 0
        row["timings"]["predicted_n"] = 2
        save(d / "G1.json", row)
        assert not complete(d, key, [q])
    print("self-test PASS", flush=True)


@contextlib.contextmanager
def launch(spec, folder):
    # Only an actual allocation failure before the first request permits downsizing.
    with contextlib.ExitStack() as stack:
        try:
            log = stack.enter_context(server(spec, folder))
        except RuntimeError:
            failed = folder / "server.log"
            if spec["config"]["kind"] != "upstream" or not re.search(
                r"out of memory|failed to allocate|cudaMalloc|cannot allocate",
                failed.read_text(errors="replace"),
                re.I,
            ):
                raise
            failed.rename(folder / "capacity.log")
            spec["config"]["ctx"] = 16384
            spec["argv"][spec["argv"].index("-c") + 1] = "16384"
            save(folder.parent / "plain-capacity.json", spec)
            log = stack.enter_context(server(spec, folder))
        yield log


def execute(args):
    bank = read("bank.json")
    tests(bank)
    sp.run([sys.executable, "-m", "unittest", "test_management"], check=True)
    if args.self_test:
        return
    runs.mkdir(exist_ok=True)
    rid = (
        args.resume
        or args.regrade
        or (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6])
    )
    assert re.fullmatch("[a-zA-Z0-9-]+", rid)
    d = runs / rid
    print("run", rid, flush=True)
    if args.resume or args.regrade:
        meta = read(d / "meta.json")
        names = meta["names"]
    else:
        names = args.baseline.split(",") + [args.candidate]
        assert len(names) == len(set(names)) == 3 and all(
            re.fullmatch("[a-zA-Z0-9-]+", a) for a in names
        )
        if args.candidate == C:
            assert names[:2] == ["plain", "stable"]
            names.insert(2, B)
        d.mkdir()
    frozen = d / "ledger.json"
    if args.regrade:
        assert sha(frozen) == read(d / "freeze.json")["ledger"]
        render(d, read(frozen), names, spent(d), True, read(d / "end.json")["restored"])
        return
    registry = read("references.json") if Path("references.json").exists() else None
    if C in names:
        assert names == ["plain", "stable", B, C] and registry
        assert registry["run"] == "20261230-032838-87d1c8"
        assert registry["protocol"] == sha("runtime.py") and registry["grader"] == sha(
            "grade.py"
        )
        assert digest(bank) == read(runs / registry["run"] / "meta.json")["bank"]
    spec = effective(specs(names))
    if args.resume:
        assert meta["protocol"] == sha("runtime.py")
        assert meta["bank"] == digest(bank)
        if args.replace_diagnostic_l2:
            separate_diagnostic(d, meta, spec, read(frozen), complete, identity)
        assert spec == meta["spec"], "version drift"
    else:
        meta = dict(
            limit=REGRESSION if registry else INITIAL,
            target=900 if registry else 5400,
            reference=registry,
            names=names,
            spec=spec,
            bank=digest(bank),
            sources=read("sources.json"),
            order=[names, names[::-1]],
            grader=sha("grade.py"),
            protocol=sha("runtime.py"),
        )
        save(d / "meta.json", meta)
        for file in [
            "audit.py",
            "wide.py",
            "transfers.py",
            "profiles.json",
            "profiles.py",
            "grade.py",
            "cases.py",
            "runtime.py",
            "main.py",
            "report.py",
            "sources.json",
            "build.sh",
            "relink.py",
            "verify_files.py",
            "policy.py",
            "progress.py",
            "public.py",
        ]:
            shutil.copy2(file, d / file)
        shutil.copy2("build/CMakeCache.txt", d / "CMakeCache.txt")
    if limit(d) == REGRESSION:
        registry = meta["reference"]
        source = runs / registry["run"]
        assert sha(source / "ledger.json") == registry["ledger"]
        if not frozen.exists():
            for f in ["ledger.json", "freeze.json"]:
                shutil.copy2(source / f, d / f)
        assert sha(frozen) == registry["ledger"]
        for name in names[:-1]:
            for h, block in enumerate(read(frozen)):
                key = identity(spec[name], block)
                dest = d / f"{h}-{name}"
                original = source / dest.name
                pinned = registry["blocks"][dest.name]
                if (
                    key != pinned["identity"]
                    or sha(original / "complete.json") != pinned["manifest"]
                    or not complete(original, key, block)
                ):
                    raise RuntimeError("reference mismatch: " + dest.name)
                if not dest.exists():
                    shutil.copytree(original, dest)
                    (dest / "reuse.txt").write_text(str(original))
                assert complete(dest, key, block)
    if not frozen.exists():
        for prev in sorted(runs.glob("*/ledger.json"), reverse=True):
            src = read(prev.parent / "meta.json")
            if (
                src["bank"] == meta["bank"]
                and src["protocol"] == meta["protocol"]
                and src["spec"].get("plain") == spec.get("plain")
            ):
                assert sha(prev) == read(prev.parent / "freeze.json")["ledger"]
                shutil.copy2(prev, frozen)
                shutil.copy2(prev.parent / "freeze.json", d / "freeze.json")
                break
    if frozen.exists():
        assert sha(frozen) == read(d / "freeze.json")["ledger"]
        bank = read(frozen)
    locks = []
    for kind in ["start", "session"]:
        f = (Path("/run/user") / str(os.getuid()) / f"nano-fast-{kind}.lock").open("a")
        fcntl.flock(f, fcntl.LOCK_EX)
        locks.append(f)
    before = snapshot()
    while not free(before):
        print("waiting for exclusive access", before, flush=True)
        for lock in reversed(locks):
            fcntl.flock(lock, fcntl.LOCK_UN)
        time.sleep(30)
        for lock in locks:
            fcntl.flock(lock, fcntl.LOCK_EX)
        before = snapshot()
    save(d / "before.json", before)
    failures = []
    try:
        with budget(d):
            for half, order in enumerate(meta["order"]):
                for name in order:
                    folder = d / f"{half}-{name}"
                    s = spec[name]
                    if meta.get("correction") and name in names[:2]:
                        assert complete(
                            folder, identity(s, bank[half]), bank[half]
                        ), folder
                        print("verified preserved", folder, flush=True)
                        continue
                    if limit(d) == REGRESSION and name in names[:-1]:
                        print("pinned reference", folder, flush=True)
                        continue
                    if (
                        s["config"]["kind"] == "upstream"
                        and (d / "plain-capacity.json").exists()
                    ):
                        s = read(d / "plain-capacity.json")
                    if frozen.exists():
                        key = identity(s, bank[half])
                        src = next(
                            (
                                p
                                for p in sorted(
                                    runs.glob("*/" + folder.name), reverse=True
                                )
                                if complete(p, key, bank[half])
                            ),
                            None,
                        )
                        if src:
                            if src != folder:
                                if folder.exists():
                                    folder.rename(
                                        d
                                        / (folder.name + ".old-" + uuid.uuid4().hex[:6])
                                    )
                                shutil.copytree(src, folder)
                                (folder / "reuse.txt").write_text(str(src))
                            print("reuse", src, flush=True)
                            continue
                    if folder.exists():
                        folder.rename(
                            d / (folder.name + ".old-" + uuid.uuid4().hex[:6])
                        )
                    folder.mkdir()
                    try:
                        with reserve(d, half, name), monitor(
                            folder
                        ) as intervals, launch(s, folder) as log:
                            if name == C:
                                assert (
                                    sha(folder / "template.json")
                                    in registry["templates"]
                                )
                                actual = read(folder / "launch.json")
                                assert (
                                    actual["speculative"]
                                    and "LW_CHECK" not in actual["env"]
                                )
                                for flag, val in [
                                    ("-b", "8192"),
                                    ("-ub", "32"),
                                    ("--spec-draft-n-max", "1"),
                                ]:
                                    assert (
                                        actual["argv"][actual["argv"].index(flag) + 1]
                                        == val
                                    )
                            if not frozen.exists():
                                bank = freeze(read("bank.json"))
                                save(frozen, bank)
                                save(
                                    d / "freeze.json",
                                    dict(
                                        ledger=sha(frozen),
                                        grader=sha("grade.py"),
                                        time=time.time(),
                                    ),
                                )
                            assert (
                                sha(frozen) == read(d / "freeze.json")["ledger"]
                                if (d / "freeze.json").exists()
                                else True
                            )
                            block = bank[half]
                            checks = {}
                            for q in block:
                                current = ids(q)
                                count = api("/v1/responses/input_tokens", q["request"])
                                checks[q["id"]] = dict(actual=current, count=count)
                                save(folder / "inputs.json", checks)
                                assert current == q["ids"] and count[
                                    "input_tokens"
                                ] == len(current), (q["id"], len(current), count)
                                assert len(current) + q["cap"] <= s["config"]["ctx"]
                            for q in block:
                                begin = time.monotonic()
                                row = generate(q, folder, log, s["config"]["kind"])
                                intervals[q["id"]] = [begin, time.monotonic()]
                                print(
                                    name,
                                    half,
                                    q["id"],
                                    row["timings"]["prompt_n"],
                                    row["timings"]["predicted_n"],
                                    row.get("lw"),
                                    round(spent(d), 1),
                                    flush=True,
                                )
                        seal(folder, identity(s, block), block)
                    except Reserved:
                        failures.append([folder.name, "other profiles reserved"])
                        save(d / "failures.json", failures)
                    except Deadline:
                        raise
                    except Exception:
                        failures.append([folder.name, traceback.format_exc()])
                        print(failures[-1], flush=True)
                        save(d / "failures.json", failures)
            if frozen.exists():
                render(d, bank, names, spent(d), True, free(snapshot()))
    except Deadline:
        print("time limit", flush=True)
    finally:
        after = snapshot()
        save(
            d / "end.json", dict(snapshot=after, restored=free(after), elapsed=spent(d))
        )
        if (d / "summary.json").exists():
            summary = read(d / "summary.json")
            summary["elapsed"] = spent(d)
            save(d / "summary.json", summary)
        elif frozen.exists():
            render(d, bank, names, spent(d), False, free(after))
    if failures or (C in names and not (d / "summary.json").exists()):
        sys.exit(1)
    if C in names:
        from wide import publish

        publish(d, d / "comparison")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="plain,stable")
    parser.add_argument("--candidate")
    parser.add_argument("--resume")
    parser.add_argument("--replace-diagnostic-l2", action="store_true")
    parser.add_argument("--regrade")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    assert (
        sum(
            bool(x) for x in (args.candidate, args.resume, args.regrade, args.self_test)
        )
        == 1
    )
    assert not args.replace_diagnostic_l2 or args.resume
    execute(args)
