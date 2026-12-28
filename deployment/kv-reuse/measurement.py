import json
import math
import re
import statistics
import subprocess
from pathlib import Path


def resources(pid):
    rss = int(re.search(r"VmRSS:\s+(\d+)", Path(f"/proc/{pid}/status").read_text())[1])
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    vram = next(
        int(line.split(",")[1])
        for line in gpu.splitlines()
        if line.split(",")[0] == str(pid)
    )
    disk = sum(
        f.stat().st_blocks * 512
        for f in Path(".").rglob("*")
        if f.is_file() and not f.is_symlink()
    )
    return {"rss_kib": rss, "vram_mib": vram, "temp_bytes": disk}


def quality(tf):
    kl, match, diff = zip(*tf)
    mean = statistics.mean
    p99 = sorted(kl)[math.ceil(0.99 * len(kl)) - 1]
    return {
        "rows": len(tf),
        "mean_kl": mean(kl),
        "p99": p99,
        "top1": mean(match),
        "mean_nll_delta": mean(diff),
        "passed": mean(kl) <= 0.001
        and p99 <= 0.01
        and mean(match) >= 0.99
        and abs(mean(diff)) <= 0.01,
    }


def measure(q, kind, n, final, t, elapsed, first, mode, pid):
    u = final["usage"]
    cached = u["input_tokens_details"]["cached_tokens"]
    gen = u["output_tokens"]
    if not (
        u["input_tokens"] == n
        and 0 <= cached < n
        and gen > 0
        and first
        and t["prompt_n"] == n - cached
        and t["predicted_n"] == gen
        and t["cache_n"] == cached
    ):
        raise ValueError("usage/timing mismatch")
    lines = [l.split() for l in Path("probe").read_text().splitlines()]
    pref = [l for l in lines if l[0] == "prefix" and int(l[2]) == n]
    reuse = [l for l in lines if l[0] == "reuse"]
    tf = [list(map(float, l[1:])) for l in lines if l[0] == "tf"]
    if mode == "compare" and len(tf) != gen:
        raise ValueError("teacher forcing count")
    _, old, _, lcp, a, b = pref[-1]
    old, lcp = int(old), int(lcp)
    enabled = q.get("cache_prompt", True)
    possible = min(lcp, n - 1)
    reason = "exact-logits" if lcp == n else "suffix"
    state = None
    if not enabled:
        possible = 0
        reason = "cache_prompt=false"
    elif not old:
        reason = "empty"
    elif not lcp:
        reason = "first-token"
    else:
        _, k, _more, swa, low, usable, ckpt = reuse[-1]
        state = {
            "swa": int(swa),
            "pos_min": int(low),
            "ckpt": int(ckpt),
            "usable": int(usable),
        }
        if int(k) != lcp:
            raise ValueError("unexpected constraint")
        if int(usable) < possible:
            possible = int(usable)
            reason = "checkpoint" if int(ckpt) else "state-unavailable"
    log = Path("server.log").read_text()
    slot = int(re.findall(r"launch_slot_:\s+id\s+(\d+)", log)[-1])
    return dict(
        kind=kind,
        input=n,
        generated=gen,
        new=n - cached,
        cached=cached,
        prior=old,
        lcp=lcp,
        mismatch=lcp if lcp < min(n, old) else None,
        offset=max(0, lcp - 3),
        old_ids=json.loads(a),
        new_ids=json.loads(b),
        slot=slot,
        reason=reason,
        state=state,
        cache_prompt=enabled,
        possible=possible,
        loss=possible - cached,
        efficiency=cached / possible if possible else None,
        prefill=t["prompt_ms"] / 1000,
        prefill_tps=t["prompt_per_second"],
        ttft=first,
        decode_tps=t["predicted_per_second"],
        e2e=elapsed,
        quality=quality(tf) if tf else None,
        **resources(pid),
    )
