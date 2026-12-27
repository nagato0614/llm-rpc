"""Pure planning and decisions. No server access."""
import math
import json
from pathlib import Path
import statistics as stats
from data import LENGTHS, require

DEFAULT = json.loads(Path(__file__).with_name("evaluation.json").read_text())
SETTINGS = DEFAULT
E2E = {(n,k):t for n,k,t in DEFAULT["goals"]["e2e"]}
METRICS = ("decode","prefill","ttft","e2e","work")
CHANGE = {"prefill100":("prefill","decode"),"kernel":METRICS,"decode":("decode","e2e","work"),"prefill":("prefill","ttft","e2e","work"),
          "cache":METRICS,"sampling":("decode","ttft","e2e","work"),"long":METRICS}
BUDGET = {8192:30,100000:60,250000:120,500000:180}
LAYERS = (4,8,17,22,30,32)
OPS = ("MXFP4","Q8","GEMV","GEMM","Attention","Indexer","Top-K","MoE","transfer")

def case(mode,n,count,extra=0,metric=None,target=None,kind="archive"):
    return dict(mode=mode,n=n,count=count,extra=extra,metric=metric,target=target,kind=kind)

def configure(settings):
    global SETTINGS, E2E
    SETTINGS = settings
    E2E = {(n,k):t for n,k,t in settings["goals"]["e2e"]}

def plan(level, metrics, change="kernel"):
    goals = SETTINGS["goals"]
    selected = set(metrics)
    if level==0:
        return [case("op",0,0)]
    if level==1:
        return [case("layer",0,0)]
    if level==3:
        lengths = (100000,500000) if change=="long" else (256,8192,100000,500000)
        return [case("quality",n,1024) for n in lengths]+[
            case("function",8192,512,kind=k) for k in ("search","agent","code","jp","game")]
    cases = []
    if level==2:
        if "decode" in selected:
            for n in BUDGET:
                if n!=8192 or change!="long":
                    cases.append(case("restore",n,256 if n<250000 else 1024,metric="decode"))
            cases.append(case("restore",500000,2048,metric="decode",target=goals["decode"]))
        if "prefill" in selected:
            cases.append(case("cold",100000 if change=="long" else 8192,1,metric="prefill",target=goals["prefill"]))
        if "ttft" in selected:
            cases.append(case("warm",500000,1,34,"ttft",goals["warm_ttft"]))
            cases.append(case("cold",100000 if change=="long" else 8192,1,metric="ttft"))
        if "e2e" in selected:
            cases.append(case("cold",100000 if change=="long" else 8192,512,metric="e2e"))
        if "work" in selected:
            cases.extend(case("work",0,n,metric="work") for n in SETTINGS["work_counts"][:-1])
        return cases
    require(level==4,"stage")
    if "decode" in selected:
        cases.extend(case("cold",500000,n,metric="decode",target=goals["decode"]) for n in SETTINGS["decode_counts"])
    if "e2e" in selected:
        cases.extend(case("cold",n,k,metric="e2e",target=t) for (n,k),t in E2E.items())
        cases.extend(case("warm",n,k,34,"e2e") for n,k in ((8192,2048),(500000,16384)))
    if selected & {"ttft","prefill"}:
        for n in LENGTHS:
            for key in ("prefill","ttft"):
                if key in selected:
                    target = {"prefill":goals["prefill"],"ttft":goals["cold_ttft"]}[key] if n==500000 else None
                    cases.append(case("cold",n,1,metric=key,target=target))
    if "ttft" in selected:
        for n in BUDGET:
            for k in (34,256,1024):
                cases.append(case("warm",n,1,k,"ttft",goals["warm_ttft"] if (n,k)==(500000,34) else None))
        for n,k in ((100000,4096),(100000,16384),(250000,8192),(500000,16384)):
            cases.extend(case(mode,n,1,k,"ttft") for mode in ("partial","edited"))
    if "work" in selected:
        cases.append(case("work",0,SETTINGS["work_counts"][-1],metric="work",target=goals["work"]))
    return cases

def direction(metric):
    return 1 if metric in ("decode","prefill") else -1

def decision(case, values):
    key,target = case["metric"],case["target"]
    require(values and all(type(x) in (float,int) and math.isfinite(x) and x>0 for x in values),"invalid samples")
    repeats = SETTINGS["repeats"]
    median = stats.median(values)
    gap = direction(key)*(target-median) if target is not None else None
    passed = None if gap is None else gap<=0
    failures = sum(direction(key)*(target-x)>0 for x in values) if target is not None else 0
    return dict(median=median,gap=gap,passed=passed if len(values)>=repeats else None,
                impossible=failures>repeats//2,spread=max(values)-min(values),samples=values)

def compare(key,a,b):
    require(len(a)==len(b)>=SETTINGS["repeats"] and all(math.isfinite(x) and x>0 for x in a+b),"paired samples")
    ref,trial = map(stats.median,(a,b))
    # Conservative observed noise envelope, not a confidence interval.
    noise = max(max(v)-min(v) for v in (a,b))*SETTINGS["cutoff"]["noise_factor"]
    gain = direction(key)*(trial-ref)
    return dict(reference=ref,change=gain,percent=100*gain/ref,noise=noise,
                improved=gain>noise,regression=gain < -noise)

def reliability(pairs):
    require(len(pairs)>=2 and all(math.isfinite(a) and math.isfinite(b) and a>0 and b>0 for a,b in pairs),"calibration")
    tolerance = SETTINGS["cutoff"]["calibration_error"]
    errors = [abs(a/b-1) for a,b in pairs]
    flips = sum((a-c)*(b-d)<0 for i,(a,b) in enumerate(pairs) for c,d in pairs[:i] if abs(b-d)>tolerance*d)
    a,b = zip(*pairs)
    correlation = stats.correlation(a,b) if len(set(a))>1 and len(set(b))>1 else None
    return dict(error=max(errors),reversals=flips,correlation=correlation,passed=max(errors)<=tolerance and not flips)

def measured_calibration(rows):
    """Compare independent short and longer requests at the same context and cache state."""
    pairs = {}
    for row in rows:
        c = row["case"]
        metric = c["metric"]
        if metric not in ("prefill","ttft","decode") or not row.get("details"):
            continue
        for side,attempts in enumerate(row["details"]):
            if len(attempts)!=SETTINGS["repeats"]:
                continue
            values = [a[metric] for a in attempts]
            if metric=="decode":
                if c["count"]!=2048 or not all(len(a.get("windows",[]))>=2 for a in attempts):
                    continue
                short = stats.median(a["windows"][0]["tps"] for a in attempts)
                pairs.setdefault(metric,[]).append((short,stats.median(values)))
            elif c["mode"]=="cold" and c["count"]==1:
                longer = next((r for r in rows if r["case"]["n"]==c["n"] and r["case"]["mode"]=="cold"
                               and r["case"]["count"]>1 and r.get("details")),None)
                if longer and len(longer["details"][side])==SETTINGS["repeats"] and all(
                        a.get(metric) for a in longer["details"][side]):
                    normal = stats.median(a[metric] for a in longer["details"][side])
                    pairs.setdefault(metric,[]).append((stats.median(values),normal))
    return {k:dict(reliability(v),pairs=v) for k,v in pairs.items() if len(v)>=2}


def promote(rows, calibration):
    eligible = []
    for metric in METRICS:
        group = [r for r in rows if r["case"]["metric"]==metric]
        if not group or not calibration.get(metric,{}).get("passed"):
            continue
        if any(r["regression"] for r in group):
            continue
        if metric=="decode":
            if any(r["case"]["n"]==500000 and r["case"]["count"]==2048 and r["passed"] and r.get("improved") for r in group):
                eligible.append(metric)
        elif any(r["improved"] for r in group):
            eligible.append(metric)
    return eligible

def quality_pass(rows):
    require(rows,"empty logits")
    from client import percentile
    kl = [r["kl"] for r in rows]
    nll = stats.mean(r["nll_trial"]-r["nll_ref"] for r in rows)
    top = stats.mean(r["top1"] for r in rows)
    require(all(x>=0 for x in kl) and all(0<=r["top1"]<=1 for r in rows) and all(math.isfinite(x) for x in kl+[nll,top]),"nonfinite quality")
    mean,p99 = stats.mean(kl),percentile(kl,.99)
    q = SETTINGS["quality"]
    return dict(kl=mean,p99=p99,top1=top,nll=nll,
                passed=mean<=q["kl"] and p99<=q["p99"] and top>=q["top1"] and nll<=q["nll"])

def score(text, answer):
    if isinstance(answer,str):
        return text.strip().startswith(answer)
    import json
    try:
        response = json.loads(text)
    except ValueError:
        return False
    from data import encode
    return encode(response)==encode(answer)

def trace(spans):
    """Exclusive wall-time decomposition for a single phase, in milliseconds."""
    require(spans and all(s["begin"]<s["end"] for s in spans),"spans")
    changes = []
    for i,s in enumerate(spans):
        changes.extend([(s["begin"],i,True),(s["end"],i,False)])
    totals = {}
    active = set()
    last = min(s["begin"] for s in spans)
    for now,i,begin in sorted(changes):
        if now>last:
            name = "unobserved" if not active else "overlap" if len(active)>1 else spans[next(iter(active))]["op"]
            totals[name] = totals.get(name,0)+now-last
        if begin:
            active.add(i)
        else:
            active.remove(i)
        last = now
    return totals


def prepare_allowed(n):
    return SETTINGS["prepare_missing"] and (n!=500000 or SETTINGS["prepare_500k"])

# Fixed replay shape based on observed request sizes. The actual turn texts are not logged.
PREFILL_TURNS = (70,128,512,1024,1024,1197,2318)

def prefill100(cfg):
    result = {0:plan(0,()),1:plan(1,()),2:[],3:[],4:[]}
    for level in (2,4):
        if level==4 and cfg["mode"]!="candidate":
            break
        for extra in ((512,2048) if level==2 else (128,512,2048)):
            histories = [8192,60000]
            if level==4:
                histories.append(100000-extra)
            for history in histories:
                result[level].append(case("restore",history+extra,1,extra,"prefill",250))
        if level==4:
            for n in (512,2048,8192,100000):
                result[level].append(case("cold",n,1,metric="prefill",target=250))
        result[level].append(case("restore",100000 if level==4 else 60000,2049,34,"decode",40))
        if level==4:
            result[level].append(case("sequence",60000+sum(PREFILL_TURNS),256,metric="prefill",target=250))
    if cfg["mode"]=="baseline":
        return result
    result[3] = [case("quality",n,1024) for n in (256,8192,100000)]
    result[3].extend(case("function",8192,512,kind=k) for k in ("search","agent","code","jp","game"))
    if cfg["tool_check"]:
        result[3].append(case("tool",0,128))
    require(all(c["n"]<=100000 and c["extra"]<c["n"] for rows in result.values()
                for c in rows if c["n"]),"prefill100 limit")
    return result

def stages(cfg):
    if cfg["change"]=="prefill100":
        return prefill100(cfg)
    """Plan the physical requests. Stages are gated independently at execution."""
    mode,change = cfg["mode"],cfg["change"]
    metrics = list(METRICS) if cfg["target"]=="all" else [cfg["target"]] if cfg["target"]!="quality" else []
    if mode=="candidate" and cfg["target"]=="all":
        metrics = list(CHANGE[change])
    quick = mode=="quick"
    lengths = cfg["lengths"]
    if cfg.get("smoke"):
        lengths = [256,1024]
    elif quick:
        lengths = lengths[:1]
    elif mode=="baseline":
        lengths = lengths[:-1]
    elif change=="long":
        lengths = [n for n in lengths if n>=100000]
    result = {0:plan(0,metrics),1:plan(1,metrics),2:[],3:[],4:[]}
    for n in lengths:
        i = cfg["lengths"].index(n) if n!=1024 else 1
        for metric in metrics:
            if metric=="work":
                continue
            count = (64 if n==256 else 128) if cfg.get("smoke") else cfg["short_counts"][i]
            if metric=="decode":
                method = "cold" if n==256 or quick else "restore"
                if cfg.get("smoke") and n==1024:
                    result[2].append(case("restore",n,count,metric="decode"))
                if n==500000:
                    count = 2048
                result[2].append(case(method,n,count,metric=metric,
                                      target=cfg["goals"]["decode"] if n==500000 else None))
            elif metric=="prefill":
                result[2].append(case("cold",n,1,metric=metric))
                if mode=="candidate" and "e2e" not in metrics and metric not in cfg["calibration"]:
                    result[2].append(case("cold",n,64,metric=metric))
            elif metric=="ttft":
                result[2].append(case("cold",n,1,metric=metric))
                result[2].append(case("warm",n,1,34,metric))
                if mode=="candidate" and "e2e" not in metrics and metric not in cfg["calibration"]:
                    result[2].append(case("cold",n,64,metric=metric))
            else:
                result[2].append(case("cold",n,count if cfg.get("smoke") else 512,metric=metric))
        result[3].append(case("quality",n,32 if cfg.get("smoke") else cfg["quality_counts"][i]))
    if "work" in metrics:
        for count in ([128] if cfg.get("smoke") else cfg["work_counts"][:1 if quick else -1]):
            result[2].append(case("work",0,count,metric="work"))
    for kind in (() if cfg.get("smoke") else ("search","agent","code","jp","game")):
        result[3].append(case("function",256 if quick else 8192,512,kind=kind))
    if cfg["tool_check"]:
        result[3].append(case("tool",0,128))
    if quick and cfg.get("through") in ("L1","L2"):
        result[3] = []
        if cfg["through"]=="L1":
            result[2] = []
    if mode in ("candidate","full"):
        result[4] = [c for c in plan(4,metrics,change) if c["target"] is not None]

    return result
