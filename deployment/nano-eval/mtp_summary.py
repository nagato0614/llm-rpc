"""Read private diagnostic logs. Times in milliseconds unless noted."""

from pathlib import Path
from statistics import mean, median
from collections import Counter
import json, sys, math


def groups(path):
    out = []
    for line in path.read_text().splitlines():
        if line.startswith("MTPTRACE "):
            _, key, *values = line.split()
            if key == "start":
                out.append([])
            if out:
                out[-1].append((key, *map(int, values)))
    return out


def widths(path):
    out = []
    for w, g in enumerate(groups(path)[:4], 1):
        times = [ns / 1e6 for key, t, ns, step, sync in g if key == "verify" and step + w <= 97]
        a = [(d, n) for key, t, ns, d, n in g if key == "accept"]
        assert (
            len(times) == 96 // w
            and len(a) == (96 // w if w > 1 else 0)
            and all(d == n == w - 1 for d, n in a)
        ), (w, len(times), a[:3])
        v = mean(times)
        out.append(
            dict(
                width=w,
                count=len(times),
                mean=v,
                median=median(times),
                perfect=1000 * w / v,
                budget50=20 * w - v,
                budget60=1000 * w / 60 - v,
                vs_base=23.80 * w - v,
            )
        )
    return out


def cycles(g):
    values = Counter()
    acc = Counter()
    drafts = [t for key, t, *_ in g if key == "draft"]
    for key, t, ns, a, b in g:
        if not drafts[0] <= t < drafts[-1]:
            continue
        if key == "accept":
            acc[(a, b)] += 1
        if key == "verify":
            values["verify_final_sync"] += b / 1000
        if key == "head" and any(s <= t < s + length for name, s, length, *_ in g if name == "draft"):
            continue
        values["catchup" if key == "head" else key] += ns / 1e6
    n = len(drafts) - 1
    total = (drafts[-1] - drafts[0]) / 1e6
    values["other"] = total - sum(values.values()) + values["verify_final_sync"]
    return dict(
        cycles=n,
        hist={f"{b}/{a}": count for (a, b), count in acc.items()},
        cycle_ms=total / n,
        times={key: v / n for key, v in values.items()},
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    print(json.dumps(dict(widths=widths(path), diagnostic=cycles(groups(path)[-1])), indent=2))


def measure(row):
    """Reconstruct chain probabilities. Residual single-token steps are separate."""
    if "cycles" not in row:
        return row
    c = row["cycles"]
    e = 1 + sum(math.prod(row["conditional"][:i]) for i in range(1, len(row["pos"]) + 1))
    assert abs(e - row["mean"]) < 1e-9
    t = row["timings"]["predicted_ms"] / c
    row.update(
        cycle_ms_including_tail=t,
        model_tps=1000 * e / t,
        model_with_tail=1000 * (e + row["tail"] / c) / t,
        save_ms_per_token={str(goal): 1000 / row["decode"] - 1000 / goal for goal in (50, 60)},
    )
    assert abs(row["model_with_tail"] - row["decode"]) < 1e-7
    return row


def collect(w, here):
    old = json.loads((here / "SHORTCUT-CD.json").read_text())
    base = {}
    for n in (512, 2048, 8192):
        s = old["speed"]["fixed%dD" % n]
        base[str(n)] = {k: s[k][0] for k in ("prefill", "decode", "ttft", "e2e", "k")}
    runs = [measure(json.loads(line)) for line in (w / "speed.jsonl").read_text().splitlines()]
    for r in runs:
        tag = r.get("tag", f"speed{r['n']}-{r['depth']}")
        stats = list(
            zip(*(map(float, line.split()) for line in (w / f"{tag}.mem").read_text().splitlines()))
        )
        r["lifetime_mib"] = dict(
            rss=max(stats[1]),
            process_swap=max(stats[2]),
            vram=max(stats[3]),
            system_swap_min=min(stats[4]),
            system_swap_max=max(stats[4]),
        )
    oracle = w / "oracle.log"
    if not oracle.exists():
        oracle = w / "oracle-3.log"
    return dict(
        fs=base,
        runs=runs,
        widths=widths(oracle),
        diagnostic3=cycles(groups(oracle)[-1]),
        metadata=json.loads((w / "meta.json").read_text()),
        quality={p.stem: json.loads(p.read_text()) for p in sorted(w.glob("quality*.json"))},
    )


def tf_detail(w, depth, reference):
    import subprocess
    from statistics import mean

    results = subprocess.check_output(
        [w / "compare", w / (reference + ".bin"), w / f"tf{depth}.bin", w / "reference.ids"], text=True
    )
    kl, nll, one, five = zip(*(map(float, line.split()) for line in results.splitlines()))
    assert len(kl) == 256
    values = sorted(kl)
    p99 = values[252] * 0.55 + values[253] * 0.45
    delta = mean(nll)
    stats = dict(
        kl=mean(kl),
        p99=p99,
        nll=delta,
        top1=mean(one),
        top5=mean(five),
        ppl=math.exp(delta),
        first=kl[0],
        max=max(kl),
        max_index=kl.index(max(kl)),
    )
    common = mean(one) >= 0.99 and mean(five) >= 0.999 and abs(delta) <= 0.01 and math.exp(delta) <= 1.01
    stats.update(
        cd_pass=common and mean(kl) <= 0.003 and p99 <= 0.03,
        strict_pass=common and mean(kl) <= 0.001 and p99 <= 0.01,
    )
    if depth:
        lines = (
            (w / f"tf-{depth}.log").read_text().split("MTPTRACE start ")[1].split("slot      release")[0]
        )
        after = []
        hist = Counter()
        removes = []
        for line in lines.splitlines():
            if line.startswith("MTPTRACE draft "):
                step = int(line.split()[-1])
            if line.startswith("MTPTRACE accept "):
                d, a = map(int, line.split()[-2:])
                hist[f"{a}/{d}"] += 1
                if a < d and step + a + 1 < 256:
                    after.append(step + a + 1)
            if line.startswith("MTPTRACE remove "):
                removes.append(int(line.split()[-1]))
        assert removes and all(removes) and after
        stats.update(
            hist=dict(hist),
            trim_successes=sum(removes),
            post_rejection_count=len(after),
            post_rejection_kl=mean(kl[i] for i in after),
            post_rejection_top1=mean(one[i] for i in after),
        )
    return stats
