"""Run the eligible 8K speed trials serially. Resume from the private run log."""

import json, subprocess, sys
from mtp_fs import W, require
from statistics import median


def load():
    return list(map(json.loads, (W / "speed.jsonl").read_text().splitlines()))


def run(d, m):
    subprocess.run([sys.executable, "-u", "mtp_fs.py", str(d), m, "split"], check=True)
    row = load()[-1]
    require(row["depth"] == d and row["n"] == 8192, "run not captured")
    require(not row["stopped"], "slow windows")


if __name__ == "__main__":
    eligible = [r["depth"] for r in load() if r["n"] == 2048 and not r["stopped"] and r["decode"] > 42.01]
    require(eligible, "no candidate")
    require(not any(r["stopped"] and r["depth"] in eligible for r in load()), "stopped candidate")

    def rows(d):
        return [r for r in load() if r["n"] == 8192 and r["depth"] == d and r.get("kind") == "fixed"]

    for index in range(3):
        for d in (eligible if index % 2 == 0 else eligible[::-1]):
            require((W / f"quality{d}.json").exists(), "missing comparison")
            if len(rows(d)) <= index:
                run(d, "speed8192")
    best = max(eligible, key=lambda d: median(r["decode"] for r in rows(d)))
    if not any(r.get("kind") == "mixed" and r["depth"] == best for r in load()):
        run(best, "speedmixed")
