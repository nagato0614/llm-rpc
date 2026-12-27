"""Summarize completed requests without exporting prompts, logits, or machine paths."""
import argparse
import json
import statistics as stats
from pathlib import Path

import data
import policy

def summary(runs):
    speeds = [row["decode"] for row in runs]
    median = stats.median(speeds)
    return dict(runs=runs,median=median,minimum=min(speeds),maximum=max(speeds),
                ms_token=1000/median,gap_ms=1000/median-25,
                mad=stats.median(abs(x-median) for x in speeds),
                observed_range_pct=100*(max(speeds)-min(speeds))/median,
                provisional=len(speeds)<3)

def old(path):
    row = json.loads(path.read_text())
    t = row["timings"]
    data.require(row["valid"] and not row["truncated"] and not t["cache_n"]
                 and row["output"]==t["predicted_n"] and row["input"]==t["prompt_n"],"invalid run")
    return dict(decode=t["predicted_per_second"],prefill=t["prompt_per_second"],
                prefill_s=t["prompt_ms"]/1000,decode_s=t["predicted_ms"]/1000,
                ttft=row["ttft_s"],e2e=row["total_s"],generated=row["output"],input=row["input"])

def report(root):
    history = root.parent/"logs/moe-screen-dec27"
    result = dict(historical={},stage1={},requests={},quality={},diagnostics={})
    for name in ("overlap-speed","overlap-depth100","overlap-depth250m","overlap-ref"):
        result["historical"][name] = summary([old(p) for p in sorted((history/name).glob("r*/result.json"))])
    for key in "ABCD":
        folder = history/("baseline-"+key)
        runs = [old(p) for p in sorted(folder.glob("r*/result.json"))]
        if runs:
            result["stage1"][key] = summary(runs)
    for file in sorted(root.glob("*-*-*-*-*/result.json")):
        row = json.loads(file.read_text())
        name = file.parent.name
        key,mode,n,count,repeat = name.split("-")
        target = policy.E2E.get((int(n),int(count)))
        if mode=="speed" and target:
            row["e2e_gap_s"] = row["e2e"]-target
        if mode=="quality":
            for metric in sorted(file.parent.glob("[0-9]*-*.json")):
                result["quality"][name+"-"+metric.stem] = json.loads(metric.read_text())
        elif mode!="inputs":
            result["requests"][name] = row
    for name in ("overlap-profile100","overlap-profile250"):
        file = history/name/"capture.breakdown.json"
        if file.exists():
            info = json.loads(file.read_text())
            result["diagnostics"][name] = {key:info[key] for key in ("tokens","wall_ms_per_token",
                "partition_ms_per_token","gpu_union_by_class_ms")}
    pairs = []
    for p in "CD":
        run = result["requests"].get(p+"-short-8192-1024-1")
        if run and p in result["stage1"]:
            pairs.append((stats.median(r["decode"] for r in run["rows"]),result["stage1"][p]["median"]))
    if len(pairs)==2:
        result["calibration"] = policy.reliability(pairs)
    return result

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.root),indent=2,allow_nan=False))
