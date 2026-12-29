"""Export aggregate and per-position evidence. Takes a copy of raw/ and result files."""

import collections
import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

import analyze as a

data = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(exist_ok=True, parents=True)
a.raw = data / "raw"
pieces = json.loads((data / "pieces.json").read_text())
codes = [*range(33, 127), *range(161, 173), *range(174, 256)]
decode = {chr(i): i for i in codes}
decode.update(
    {chr(256 + j): i for j, i in enumerate(i for i in range(256) if i not in codes)}
)


def piece(i):
    raw = pieces[str(i)]
    try:
        return bytes(decode[x] for x in raw).decode("utf-8", errors="backslashreplace")
    except KeyError:
        return raw


def save(name, rows):
    with (dest / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (dest / (name + ".json")).write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


items = json.loads((data / "offline.json").read_text())
trials = {p.stem: json.loads(p.read_text()) for p in sorted(data.glob("*.result"))}
items.extend(t["summary"] for t in trials.values())
groups = collections.defaultdict(list)
for m in items:
    groups[m["sha256"]].append(m["mode"])
groups[next(m["sha256"] for m in items if m["mode"] == "Probe7")].insert(0, "S0")
summary = []
detail = {}
for m in items:
    tag = m["mode"]
    out, rows = a.summary(tag, m["n"], m["role"], m["sha256"])
    assert m == out
    out.update(
        identical=" ".join(groups[m["sha256"]]),
        cache_n=trials.get(tag, {}).get("cache_n", 0),
    )
    summary.append(out)
    detail[tag] = rows
    for r in rows:
        for key in ("s10", "c10"):
            for token in r[key]:
                token.append(piece(token[0]))
        p, q = r["ps"], r["pc"]
        if 0 < p < 1 and 0 < q < 1:
            r["binary_kl"] = max(
                0, p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
            )
        r["s1"], r["c1"] = r["s10"][0][0], r["c10"][0][0]
        r["dc_s1"] = next(
            (t[2] - r["s10"][0][2] for t in r["c10"] if t[0] == r["s1"]), None
        )
save("comparison", summary)
with (data / "positions.jsonl").open("w") as f:
    for tag, rows in detail.items():
        for r in rows:
            print(
                json.dumps(dict(mode=tag, **r), ensure_ascii=False, allow_nan=False),
                file=f,
            )
candidates = [m for m in summary if m["role"] == "candidate"]
assert len(candidates) == 19
A = [detail[m["mode"]] for m in candidates]
K = [v for rows in A for v in rows]
F = [v for v in K if v["flip"]]
total = sum(v["kl"] for v in K)
pos = []
for i in range(128):
    values = [rows[i] for rows in A]
    flips = [v for v in values if v["flip"]]
    s = values[0]
    pos.append(
        {
            "pos": i,
            "s1": s["s1"],
            "s2": s["s10"][1][0],
            "p1": s["s10"][0][2],
            "p2": s["s10"][1][2],
            "margin": s["margin"],
            "pgap": s["pgap"],
            "flips": len(flips),
            "shift": median(v["shift"] for v in flips) if flips else None,
            "kl": mean(v["kl"] for v in values),
            "share": sum(v["kl"] for v in values) / total,
            "tv": mean(v["tv"] for v in values),
            "dp": mean(v["dp"] for v in values),
            "peaks": sum(m["peak_index"] == i for m in candidates),
            "worst5": sum(i in m["worst5"] for m in candidates),
            "p99_pair": sum(i in m["worst5"][1:3] for m in candidates),
        }
    )
save("by-position", pos)
print("flips", len(F), collections.Counter(v["rank"] for v in F))
for label, vs in [
    ("flip", F),
    ("all", K),
    ("worst5", [rows[i] for rows, m in zip(A, candidates) for i in m["worst5"]]),
]:
    print(
        label,
        len(vs),
        sum(v["flip"] for v in vs),
        sum(v["kl"] for v in vs) / total,
        {
            k: median(v[k] for v in vs)
            for k in ("margin", "pgap", "needed", "shift", "tv", "kl")
        },
    )

stable = [m for m in summary if m["role"] == "stable" and m["n"] == 256]
if stable:
    envelope = []
    for m in items:
        if m["n"] != 256 or m["role"] == "stable":
            continue
        rows = detail[m["mode"]]
        higher = [
            i
            for i, v in enumerate(rows)
            if v["kl"] > max(detail[t["mode"]][i]["kl"] for t in stable)
        ]
        outside = [
            key
            for key in ("kl", "p99", "max_kl", "top1", "nll", "ppl_ratio", "bit_equal")
            if not min(t[key] for t in stable) <= m[key] <= max(t[key] for t in stable)
        ]
        envelope.append(
            {
                "mode": m["mode"],
                "role": m["role"],
                "outside": outside,
                "positions_above": len(higher),
                "by_descending_kl": sorted(higher, key=lambda i: -rows[i]["kl"]),
            }
        )
    save("envelope", envelope)
