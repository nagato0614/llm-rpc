import json, math, statistics, threading, time, subprocess
from pathlib import Path
from shortcut_cd import f, client, data, require, HERE, ROOT

W = ROOT / "mtp-fs-test"


def counters():
    with client.request("/metrics") as response:
        return {
            line.split()[0]: int(float(line.split()[1]))
            for line in response.read().decode().splitlines()
            if line.startswith("llamacpp:spec_decode_")
        }


def swap():
    values = {
        k: int(v.split()[0])
        for k, v in (line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    }
    return (values["SwapTotal"] - values["SwapFree"]) / 1024


def speed(proc, depth, n, kind):
    ids = cd_input(n, kind)
    k = 256 if n == 512 else 512
    before = counters()
    stop, ready = threading.Event(), threading.Event()
    path = W / "telemetry"
    th = threading.Thread(target=f.telemetry, args=(stop, path, proc, [], False, ready))
    th.start()
    windows = []
    bounds = []
    prev = 0
    last = 0
    first = None
    initial = swap()
    try:
        require(ready.wait(5), "NVML")
        payload = dict(
            client.SAMPLING,
            model="nano-local",
            id_slot=0,
            prompt=ids,
            n_predict=k,
            cache_prompt=False,
            return_tokens=True,
            stream=True,
            timings_per_token=True,
            return_progress=True,
        )
        start = time.monotonic()
        with client.request("/completion", payload) as response:
            for now, e in client.events(response):
                if "prompt_progress" in e:
                    continue
                require("error" not in e, str(e.get("error")))
                if e["tokens"] and first is None:
                    first = now
                num = e.get("tokens_predicted", 0)
                boundary = (len(windows) + 1) * 128
                if num >= boundary and "timings" in e:
                    ms = e["timings"]["predicted_ms"]
                    # UTF-8 buffering can omit the exact boundary event.
                    bounds.append([boundary, num, last if num > boundary else ms, ms])
                    windows.append((127 if not windows else 128) * 1000 / (ms - prev))
                    prev = ms
                    if len(windows) >= 2 and max(windows[-2:]) < 30 and num < k:
                        return dict(
                            stopped=True, windows=windows, bounds=bounds, confirmed=num, depth=depth, n=n
                        )
                if "timings" in e:
                    last = e["timings"]["predicted_ms"]
            end = time.monotonic()
    finally:
        stop.set()
        th.join()
    require(len(windows) == k // 128, "missing decode windows")
    t = e["timings"]
    require(
        e["stop"]
        and e["stop_type"] == "limit"
        and not e["truncated"]
        and t["cache_n"] == 0
        and t["prompt_n"] == n
        and t["predicted_n"] == k
        and t["draft_n"] > 0,
        "incomplete",
    )
    after = counters()
    delta = {key: v - before.get(key, 0) for key, v in after.items()}
    cycles = delta["llamacpp:spec_decode_num_drafts_total"]
    pos = [
        delta.get('llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position="%d"}' % i, 0)
        for i in range(depth)
    ]
    accepted = t["draft_n_accepted"]
    require(sum(pos) == accepted and cycles > 0, "acceptance counters")
    p = [a / b if b else None for a, b in zip(pos, [cycles] + pos)]
    samples = list(map(json.loads, path.read_text().splitlines()))
    return dict(
        depth=depth,
        n=n,
        kind=kind,
        k=k,
        input_sha256=data.token_hash(ids),
        timings=t,
        decode=(k - 1) * 1000 / t["predicted_ms"],
        prefill=n * 1000 / t["prompt_ms"],
        ttft=first - start,
        e2e=end - start,
        windows=windows,
        bounds=bounds,
        stopped=len(windows) >= 2 and max(windows[-2:]) < 30,
        cycles=cycles,
        pos=pos,
        conditional=p,
        accepted=accepted,
        rejected=t["draft_n"] - accepted,
        rate=accepted / t["draft_n"],
        mean=1 + accepted / cycles,
        tail=k - 1 - cycles - accepted,
        swap_mib=[initial, swap()],
        pp=f.resources(samples, start, first, n),
        tg=f.resources(samples, first, end, k - 1),
    )


def cd_input(n, kind):
    import shortcut_cd as cd

    ids = cd.mixed() if kind == "mixed" else f.fixture(n)
    old = json.loads((HERE / "SHORTCUT-CD.json").read_text())
    require(
        any(r["n"] == n and r["input_sha256"] == data.token_hash(ids) for r in old["runs"].values()),
        "input hash",
    )
    return ids


def quality(depth):
    rows = subprocess.check_output(
        [W / "compare", W / "reference.bin", W / f"tf{depth}.bin", W / "reference.ids"], text=True
    )
    kl, nll, one, five = zip(*(map(float, line.split()) for line in rows.splitlines()))
    require(len(kl) == 256, "quality length")
    mean = statistics.mean
    d = mean(nll)
    p = client.percentile(kl, 0.99)
    return dict(
        kl=mean(kl),
        p99=p,
        top1=mean(one),
        top5=mean(five),
        nll=d,
        ppl=math.exp(d),
        passed=mean(kl) <= 0.001
        and p <= 0.01
        and mean(one) >= 0.99
        and mean(five) >= 0.999
        and abs(d) <= 0.01
        and math.exp(d) <= 1.01,
    )


def functional(depth):
    import base64

    def chat(prompt):
        return client.fetch(
            "/v1/chat/completions",
            dict(
                model="nano-local",
                messages=[dict(role="user", content=prompt)],
                temperature=0,
                seed=42,
                max_tokens=384,
                cache_prompt=False,
            ),
        )["choices"][0]["message"]["content"]

    results = {}

    def save():
        (W / f"functions{depth}.json").write_text(json.dumps(results, ensure_ascii=False))

    for name, prompt, answer in [
        ("arithmetic", "Return only the integer product of 137 and 29.", "3973"),
        (
            "code",
            "Write just a single Python expression using slicing to reverse the string s.",
            "s[::-1]",
        ),
        (
            "retrieval",
            "".join(f"Record {i} status ok.\n" for i in range(420))
            + "Key result is KUMO-7739.\n"
            + "".join(f"Record {i} status ok.\n" for i in range(420, 850))
            + "Return only the key result.",
            "KUMO-7739",
        ),
    ]:
        value = chat(prompt) or ""
        results[name] = dict(answer=value, passed=answer in value)
        save()
    results["responses_tool"] = client.tool_check()
    save()
    image = base64.b64encode(
        (HERE.parents[1] / "tools/mtmd/tests/test-1-positive.png").read_bytes()
    ).decode()
    results["image"] = chat(
        [
            dict(type="text", text="Describe the image in one short sentence."),
            dict(type="image_url", image_url=dict(url="data:image/png;base64," + image)),
        ]
    )
    save()
    return results


def monitor(proc, stop, out):
    import ctypes as ct

    nv = ct.CDLL("libnvidia-ml.so.1")
    dev = ct.c_void_p()
    if nv.nvmlInit_v2() or nv.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(dev)):
        return
    mem = (ct.c_ulonglong * 3)()
    with out.open("w") as stream:
        while not stop.wait(0.25):
            try:
                info = Path(f"/proc/{proc.pid}/status").read_text()
                fields = {
                    x.split(":")[0]: int(x.split()[1]) / 1024
                    for x in info.splitlines()
                    if x.startswith(("VmRSS:", "VmSwap:"))
                }
                if nv.nvmlDeviceGetMemoryInfo(dev, ct.byref(mem)):
                    return
                print(
                    time.monotonic(),
                    fields["VmRSS"],
                    fields["VmSwap"],
                    mem[2] / 2**20,
                    swap(),
                    file=stream,
                    flush=True,
                )
            except (FileNotFoundError, ProcessLookupError, KeyError):
                break
    nv.nvmlShutdown()
