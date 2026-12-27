"""Summarize completed requests without exporting prompts, logits, or machine paths."""
import argparse
import json
import statistics as stats
from datetime import datetime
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
    settings = json.loads((path.parent/"settings.json").read_text())
    data.require(settings["input"]==row["input"] and settings["output"]==row["output"]
                 and not settings["cache_prompt"] and settings["seed"]==42,"settings")
    return dict(decode=t["predicted_per_second"],prefill=t["prompt_per_second"],
                input_sha256=settings["input_sha256"],text_sha256=row["text_sha256"],
                prefill_s=t["prompt_ms"]/1000,decode_s=t["predicted_ms"]/1000,
                ttft=row["ttft_s"],e2e=row["total_s"],generated=row["output"],input=row["input"])

def hardware(folder, runs, root):
    samples = []
    for line in (folder/"telemetry.csv").read_text().splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        stamp = datetime.strptime(" ".join(fields[:2]),"%Y%m%d %H:%M:%S").timestamp()
        samples.append((stamp,int(fields[3]),int(fields[6]),int(fields[7])))
    monitor = root/"gpu.csv"
    gpu = []
    if monitor.exists():
        for line in monitor.read_text().splitlines():
            columns = line.split(",")
            if len(columns)==8:
                stamp = datetime.strptime(columns[0],"%Y/%m/%d %H:%M:%S.%f").timestamp()
                gpu.append((stamp,*map(float,columns[1:])))
    result = []
    for path,run in zip(sorted(folder.glob("r*/result.json")),runs):
        end = json.loads(path.read_text())["end_epoch"]
        window = [s for s in samples if end-run["decode_s"]<=s[0]<=end]
        status = (folder/(path.parent.name+"-status")).read_text().splitlines()
        memory = {line.split(":")[0]:int(line.split()[1]) for line in status
                  if line.startswith(("VmHWM:","VmSwap:"))}
        clocks = [s for s in gpu if end-run["decode_s"]<=s[0]<=end]
        result.append(dict(gpu_samples=len(clocks),sm_mhz=stats.median(s[1] for s in clocks) if clocks else None,
                           gpu_pct=stats.mean(s[4] for s in clocks) if clocks else None,
                           memory_busy_pct=stats.mean(s[5] for s in clocks) if clocks else None,
                           temperature_max_c=max((s[6] for s in clocks),default=None),
                           samples=len(window),vram_max_mib=max(s[1] for s in window),
                           rx_mb_s=stats.mean(s[2] for s in window),tx_mb_s=stats.mean(s[3] for s in window),
                           rss_peak_kib=memory["VmHWM"],swap_kib=memory["VmSwap"]))
    return result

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
            result["stage1"][key]["hardware"] = hardware(folder,runs,root)
            result["stage1"][key]["same_text_as_A"] = [
                r["text_sha256"]==a["text_sha256"] for r,a in zip(runs,result["stage1"]["A"]["runs"])]
    for file in sorted(root.glob("*-*-*-*-*/result.json")):
        row = json.loads(file.read_text())
        name = file.parent.name
        key,mode,n,count,repeat = name.split("-")
        target = policy.E2E.get((int(n),int(count)))
        if mode=="speed" and target:
            row["e2e_gap_s"] = row["e2e"]-target
        if mode in ("quality","history"):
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
