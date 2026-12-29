"""Publish only aggregate measurements, IDs and verdicts from a sealed wide run."""

import sys, re
from statistics import mean
from audit import inspect, load, Path
from report import csvfile
from transfers import summarize
from grade import strict, number
from runtime import save
from profiles import B, C

NAMES = ["plain", "stable", B, C]
LETTERS = "PSBC"


def violation(q, v):
    if v["status"] == "pass":
        return ""
    k = q["id"][0]
    s = v["answer"].strip()
    calls = v["calls"]
    if calls:
        if k != "T" or not isinstance(q["key"], list):
            return "不要な呼出"
        return (
            "呼出回数"
            if len(calls) != 1
            else "関数名" if calls[0]["name"] != q["key"][0] else "引数"
        )
    if not s:
        return "空回答"
    if k == "J":
        try:
            strict(s)
        except (ValueError, TypeError):
            return "JSON構文"
    if k == "M" and not re.fullmatch(r"\(?[ABCD]\)?[.]?", s.replace("**", "")):
        return "選択肢形式"
    if k == "G" and number(s) is None:
        return "末尾数値なし"
    if k == "H" and not re.search(
        r"^def\s+" + re.escape(q["key"]["entry"]) + r"\s*\(", s, re.M
    ):
        return "指定関数なし"
    if k == "T" and isinstance(q["key"], list):
        return "呼出なし"
    if k == "R" and len(s.split()) != len(q["key"]):
        return "値の数"
    return "内容・テスト"


def usage(samples):
    assert samples
    return dict(
        samples=len(samples),
        cpu_pct=mean(s["cpu"] for s in samples),
        gpu_pct=mean(s["gpu"] for s in samples),
        **{
            k + "_peak_MiB": max(s[k] for s in samples) for k in ["vram", "ram", "swap"]
        },
        oom_delta=samples[-1]["oom"] - samples[0]["oom"],
    )


def metrics(items):
    def total(k):
        return sum(v[k] for v in items)

    n = total("prompt_n")
    out = total("predicted_n")
    dec = out - len(items)
    p = total("prompt_ms")
    t = total("predicted_ms")
    return dict(
        input=n,
        generated=out,
        pp_s=p / 1000,
        pp_tps=n * 1000 / p,
        pp_ms_token=p / n,
        decode_s=t / 1000,
        decode_tps=dec * 1000 / t if t else None,
        decode_ms_token=t / dec if dec else None,
        decode_all_tps=out * 1000 / t if t else None,
        ttft_mean_s=total("ttft") / len(items),
        e2e_mean_s=total("e2e") / len(items),
        e2e_sum_s=total("e2e"),
    )


def publish(d, out):
    audit = inspect(d)
    assert load(d / "meta.json")["names"] == NAMES
    out.mkdir(exist_ok=True)
    grades = load(d / "grades.json")
    ledger = load(d / "ledger.json")
    saved = load(d.parent / load(d / "meta.json")["reference"]["run"] / "grades.json")
    assert all(grades[i][a] == saved[i][a] for i in grades for a in NAMES[:3])
    transfers = {a: {r["id"]: r for r in summarize(d, a)} for a in [B, C]}
    rows = []
    points = []
    all_samples = []
    for h, block in enumerate(ledger):
        data = load(d / f"{h}-{C}" / "usage.json")
        all_samples.extend(data["samples"])
        for q in block:
            i = q["id"]
            g = grades[i]
            r = dict(id=i, half=h, cap=q["cap"])
            for k, a in zip(LETTERS, NAMES):
                v = g[a]
                r.update(
                    {
                        k: int(v["status"] == "pass"),
                        k + "_generated": v["predicted_n"],
                        k + "_cap": v["capped"],
                        k + "_failure": violation(q, v),
                    }
                )
            rows.append(r)
            start, end = data["intervals"][i]
            samples = [s for s in data["samples"] if start <= s["t"] <= end]
            for a in NAMES:
                item = dict(id=i, profile=a, **metrics([g[a]]))
                if a in transfers:
                    tr = transfers[a][i]
                    item.update(
                        {
                            k: tr[k]
                            for k in [
                                "lw",
                                "normal",
                                "windows",
                                "limit",
                                "widths",
                                "loads",
                                "dma_ms",
                            ]
                        },
                        expert_GiB=tr["expert_MiB"] / 1024,
                    )
                if a == C:
                    item.update(usage(samples))
                points.append(item)
    totals = {}
    for a in NAMES:
        total = metrics([g[a] for g in grades.values()])
        if a in transfers:
            sub = [v for v in points if v["profile"] == a]
            total.update(
                {
                    k: sum(v[k] for v in sub)
                    for k in [
                        "lw",
                        "normal",
                        "windows",
                        "loads",
                        "dma_ms",
                        "expert_GiB",
                    ]
                }
            )
            total["max_width"] = max(w for v in sub for w in v["widths"])
        if a == C:
            total.update(usage(all_samples))
        totals[a] = total
    for name, items in [("cases", rows), ("metrics", points)]:
        csvfile(out / (name + ".csv"), items)
    summary = load(d / "summary.json")
    save(
        out / "comparison.json",
        dict(
            audit=audit,
            gates=summary["gates"],
            scores=summary["scores"],
            pairs=summary["pairs"],
            totals=totals,
            cases=rows,
            metrics=points,
        ),
    )
    print(d.name, totals[C])


if __name__ == "__main__":
    d = Path(sys.argv[1])
    publish(d, d / "comparison")
