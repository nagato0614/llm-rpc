from statistics import median


def summarize(rows, scale):
    stats = {}
    for variant in ("before", "after"):
        runs = []
        for trial in (1, 2, 3):
            prefix = f"{scale}-{trial}-{variant}/"
            group = {
                r["kind"].split("/")[-1]: r
                for r in rows
                if r["kind"].startswith(prefix)
            }
            if not group:
                continue
            if set(group) != {"initial", "normal", "compact", "post", "continue"}:
                raise ValueError(prefix)
            val = {
                k: sum(r[k] for r in group.values()) for k in ("e2e", "prefill", "new")
            }
            for phase, r in group.items():
                for k in ("e2e", "new", "cached", "prefill"):
                    val[phase + "_" + k] = r[k]
            val["ordinary"] = sum(
                group[p]["e2e"] for p in ("initial", "normal", "continue")
            )
            val["compression"] = group["compact"]["e2e"] + group["post"]["e2e"]
            runs.append(val)
        if not runs:
            continue
        stats[variant] = {
            k: [min(seq), median(seq), max(seq)]
            for k in runs[0]
            for seq in [[r[k] for r in runs]]
        }
    return stats


def assess(rows):
    stats = summarize(rows, "8k")
    before, after = stats["before"], stats["after"]
    by_name = {r["kind"]: r for r in rows}
    tf = {r["kind"]: r["quality"] for r in rows if r["quality"]}
    warm = by_name["after-compaction"]
    cold = by_name["before-compaction"]
    checks = {
        "diagnosis": cold["cached"] == 0
        and cold["lcp"] > 0
        and cold["state"]["usable"] == 0
        and warm["cached"] > 0,
        "repeats": sum(r["kind"].endswith("/compact") for r in rows) == 6,
        "work": after["new"][1] < before["new"][1],
        "beyond_scatter": after["e2e"][2] < before["e2e"][0]
        and after["compression"][2] < before["compression"][0],
        "ordinary": after["ordinary"][1] <= 1.05 * before["ordinary"][1],
        "teacher": len(tf) == 8 and all(v["passed"] for v in tf.values()),
        "semantics": all(
            all(r.get("retention", []))
            and r.get("continued", True)
            and r.get("tool", True)
            for r in rows
        ),
        "negatives": "negative/discard" in by_name
        and by_name["negative/discard"]["cached"] == 0,
    }
    return {
        "summary": stats,
        "checks": checks,
        "eligible": all(checks.values()),
        "teacher": tf,
    }
