"""Offline analysis of isolated trials and optional trial2 diagnostic logs."""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from data import require
from policy import trace

def moe_host(lines):
    """Host dispatch intervals. Synchronization includes prior GPU work, submit is not DMA completion."""
    fields = ("layer","clock","tokens","pairs","hits","fills","cpu_experts","evicted",
              "cpu_pairs","reused","reuse_distance_sum","weight_bytes","read_wait_us","plan_us","submit_us")
    rows = []
    for line in lines:
        if "NANO_MOE_HOST " not in line:
            continue
        values = list(map(int,line.split("NANO_MOE_HOST ",1)[1].split()))
        require(len(values)==len(fields) and min(values)>=0,"host profile schema")
        row = dict(zip(fields,values))
        unique = row["hits"]+row["fills"]+row["cpu_experts"]
        pairs = row["pairs"]
        require(0<unique<=pairs and row["tokens"]>0 and row["reused"]<=unique
                and row["cpu_pairs"]<=pairs and row["evicted"]<=row["fills"],"host routing counts")
        row.update(unique=unique,duplicate_fraction=1-unique/pairs,hit_fraction=row["hits"]/unique,
                   gpu_pairs=pairs-row["cpu_pairs"],pairs_per_byte=pairs/row["weight_bytes"] if row["weight_bytes"] else None,
                   mean_reuse_tokens=row["reuse_distance_sum"]/row["reused"] if row["reused"] else None)
        rows.append(row)
    require(rows,"no host lookup records")
    return rows

def trial2(lines):
    layers = defaultdict(list)
    counts = []
    for line in lines:
        if line.startswith("NANO_LAYER "):
            layer,*values = map(int,line.split()[1:])
            require(len(values)==8,"layer schema")
            layers[layer].append(values)
        elif line.startswith("NANO_COUNT "):
            counts.append(list(map(int,line.split()[1:])))
    require(len(counts)>=2 and len(layers)==28 and all(len(v)==len(counts) for v in layers.values()),"missing counters")
    windows = []
    for i in range(1,len(counts)):
        delta = [b-a for a,b in zip(counts[i-1],counts[i])]
        steps,hits,fills,cpu,volume = delta
        require(steps>0 and hits+fills+cpu==280*steps and volume==3342336*fills,"counter discontinuity")
        rows = {}
        for layer,values in layers.items():
            n,h,f,c,total,host,gpu,wait = [b-a for a,b in zip(values[i-1],values[i])]
            require(n==steps and h+f+c==10*n and min(h,f,c,total,host,gpu,wait)>=0,"layer discontinuity")
            rows[layer] = dict(hit=h/(10*n),cpu=c/(10*n),gpu=(h+f)/(10*n),
                               fill=f/(10*n),total_ms=total/n/1000,cpu_ms=host/n/1000,
                               gpu_ms=gpu/n/1000,wait_ms=wait/n/1000)
        windows.append(dict(start=counts[i-1][0],end=counts[i][0],hit=hits/(280*steps),
                            cpu=cpu/(280*steps),fill_mib_token=volume/steps/1048576,layers=rows))
    return windows

def critical(spans):
    # Dependency edges are explicitly supplied. Overlapping nodes cannot form a serial edge.
    by_id = {s["id"]:s for s in spans}
    require(len(by_id)==len(spans),"duplicate node")
    paths = {}
    for span in sorted(spans,key=lambda s:s["end"]):
        parents = span["after"]
        require(all(p in paths and by_id[p]["end"]<=span["begin"] for p in parents),"invalid dependency")
        elapsed,path = max((paths[p] for p in parents),default=(0,[]))
        paths[span["id"]] = elapsed+span["end"]-span["begin"],path+[span["id"]]
    duration,path = max(paths.values())
    wall = max(s["end"] for s in spans)-min(s["begin"] for s in spans)
    parts = trace(spans)
    return dict(observed_wall_ms=wall,exclusive_ms=parts,critical_ms=duration,path=path,
                unassigned_ms=wall-duration,share={k:v/wall for k,v in parts.items()},
                upper_bound_ms={k:min(v,duration) for k,v in parts.items() if k not in ("overlap","unobserved")})

def profile(obj):
    report = {}
    for phase in ("prefill","decode"):
        spans = [s for s in obj["spans"] if s["phase"]==phase]
        if not spans:
            continue
        layers = {s["layer"] for s in spans}
        report[phase] = dict(phase=critical(spans),layers={str(k):trace([s for s in spans if s["layer"]==k]) for k in layers})
    experts = defaultdict(lambda:defaultdict(int))
    for row in obj.get("routes",[]):
        experts[row["layer"]][row["expert"]]+=1
    report["expert_counts"] = experts
    return report

def trends(result):
    windows = result.get("windows",[])
    if len(windows)<2:
        return None
    size = max(1,len(windows)//3)
    first = statistics.median(x["tps"] for x in windows[:size])
    last = statistics.median(x["tps"] for x in windows[-size:])
    return dict(first=first,last=last,slowdown_percent=100*(first-last)/first)

def compare_profiles(a,b):
    result = {}
    for key in ("prefill","decode"):
        if key in a and key in b:
            x,y = [p[key]["phase"]["exclusive_ms"] for p in (a,b)]
            result[key] = {k:x[k]-y[k] for k in x.keys() & y.keys()}
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["trial2","trace","trend","moe-host"])
    parser.add_argument("file",type=Path)
    parser.add_argument("--candidate",type=Path)
    args = parser.parse_args()
    if args.mode=="moe-host":
        result = moe_host(args.file.read_text().splitlines())
    elif args.mode=="trial2":
        result = trial2(args.file.read_text().splitlines())
    else:
        obj = json.loads(args.file.read_text())
        if args.mode=="trace":
            result = profile(obj)
            if args.candidate:
                result["delta_ms"] = compare_profiles(result,profile(json.loads(args.candidate.read_text())))
        else:
            result = trends(obj["result"])
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
