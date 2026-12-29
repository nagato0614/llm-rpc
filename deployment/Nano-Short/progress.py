"""Calculate remaining time from completed, first-attempt requests only."""

import json, time, sys
from pathlib import Path
from datetime import datetime, timedelta, timezone


def load(p):
    return json.loads(p.read_text())


def totals(rows):
    total = lambda k: sum(r["timings"][k] for r in rows)
    return dict(
        n=len(rows),
        prompt=total("prompt_n"),
        output=total("predicted_n"),
        pp=total("prompt_n") * 1000 / total("prompt_ms"),
        decode=(total("predicted_n") - len(rows)) * 1000 / total("predicted_ms"),
    )


def forecast(d):
    ledger = load(d / "ledger.json")
    meta = load(d / "meta.json")
    budget = load(d / "budget.json")
    used = budget["used"] + (
        time.time() - budget["started"] if budget["started"] else 0
    )
    report = {}
    overhead = []
    todo = {}
    in_progress = None
    for a in meta["names"]:
        rows = []
        pending = []
        for h, block in enumerate(ledger):
            folder = d / f"{h}-{a}"
            done = []
            for q in block:
                f = folder / (q["id"] + ".json")
                if f.exists():
                    done.append(load(f))
                else:
                    pending.append(q)
            rows += done
            if (folder / "reuse.txt").exists():
                continue
            if (folder / "resource.json").exists() and len(done) == len(block):
                overhead.append(
                    load(folder / "resource.json")["seconds"]
                    - sum(r["e2e"] for r in done)
                )
            elif pending and len(done) != len(block):
                todo[a] = todo.get(a, 0) + 1
                if (folder / "server.log").exists():
                    in_progress = a
        r = totals(rows) if rows else {}
        long = [v for v in rows if v["timings"]["prompt_n"] >= 2000]
        if long:
            r["long"] = totals(long)
            if len(rows) > len(long):
                r["short"] = totals(
                    [v for v in rows if v["timings"]["prompt_n"] < 2000]
                )
        r.update(
            left=len(pending),
            long_left=sum(len(q["ids"]) for q in pending if len(q["ids"]) >= 2000),
            input_left=sum(len(q["ids"]) for q in pending),
            cap_left=sum(q["cap"] for q in pending),
            cap_done=sum(q["cap"] for b in ledger for q in b)
            - sum(q["cap"] for q in pending),
        )
        report[a] = r
    first = next((r for r in report.values() if r.get("n")), None)
    if first is None:
        return report
    est = 0
    full = 0
    for a, r in report.items():
        speed = r if r.get("n", 0) >= 3 else first
        ratio = speed["output"] / speed["cap_done"]
        seconds = (r["input_left"] - r["long_left"]) / speed.get("short", speed)[
            "pp"
        ] + r["long_left"] / speed.get("long", speed)["pp"]
        extras = (sum(overhead) / len(overhead) if overhead else 80) * todo.get(a, 0)
        r["estimate"] = (
            seconds
            + max(0, ratio * r["cap_left"] - r["left"]) / speed["decode"]
            + extras
        )
        r["at_cap"] = (
            seconds + max(0, r["cap_left"] - r["left"]) / speed["decode"] + extras
        )
        est += r["estimate"]
        full += r["at_cap"]
    archive = d / "diagnostic-lw-check"
    if archive.exists():
        used_for_current = used - load(archive / "budget.json")["used"]
        remeasuring = True
    else:
        used_for_current = used
        remeasuring = False
    current = max(
        0,
        used_for_current
        - sum(
            load(p)["seconds"]
            for p in d.glob("[01]-*/resource.json")
            if ".old-" not in str(p)
            and not (p.parent / "reuse.txt").exists()
            and (not remeasuring or p.parent.name.endswith("l2-original"))
        ),
    )
    active = sum(
        sum(
            load(f)["e2e"]
            for f in folder.glob("[GHMRTJ]*.json")
            if not f.name.endswith("events.json")
        )
        for folder in d.glob("[01]-*")
        if folder.is_dir()
        and ".old-" not in str(folder)
        and not (folder / "resource.json").exists()
    )
    credit = min(
        max(0, current - active), report[in_progress]["estimate"] if in_progress else 0
    )
    now = datetime.now(timezone(timedelta(hours=9)))

    def eta(seconds):
        return (now + timedelta(seconds=max(0, seconds - credit))).strftime("%H:%M:%S")

    return dict(
        done=sum(r.get("n", 0) for r in report.values()),
        used=used,
        now=now.strftime("%H:%M:%S"),
        eta=eta(est),
        at_cap=eta(full),
        profiles=report,
    )


if __name__ == "__main__":
    print(json.dumps(forecast(Path(sys.argv[1])), ensure_ascii=False))
