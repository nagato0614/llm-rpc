"""Pure planning and decisions. No server access."""
import math
import statistics as stats
from data import LENGTHS, require

E2E = {(256,512):15,(8192,2048):90,(100000,16384):840,(250000,16384):1440,
       (500000,16384):2520,(500000,32768):2940,(100000,100000):3000}
METRICS = ("decode","prefill","ttft","e2e","work")
CHANGE = {"kernel":METRICS,"decode":("decode","e2e","work"),"prefill":("prefill","ttft","e2e","work"),
          "cache":METRICS,"sampling":("decode","ttft","e2e","work"),"long":METRICS}
BUDGET = {8192:30,100000:60,250000:120,500000:180}
LAYERS = (4,8,17,22,30,32)
OPS = ("MXFP4","Q8","GEMV","GEMM","Attention","Indexer","Top-K","MoE","transfer")

def case(mode,n,count,extra=0,metric=None,target=None,kind="archive"):
    return dict(mode=mode,n=n,count=count,extra=extra,metric=metric,target=target,kind=kind)

def plan(level, metrics, change="kernel"):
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
            cases.append(case("restore",500000,2048,metric="decode",target=40))
        if "prefill" in selected:
            cases.append(case("cold",100000 if change=="long" else 8192,1,metric="prefill",target=250))
        if "ttft" in selected:
            cases.append(case("warm",500000,1,34,"ttft",1))
            cases.append(case("cold",100000 if change=="long" else 8192,1,metric="ttft"))
        if "e2e" in selected:
            cases.append(case("cold",100000 if change=="long" else 8192,512,metric="e2e"))
        if "work" in selected:
            cases.extend(case("work",0,n,metric="work") for n in (1000,4000,16000))
        return cases
    require(level==4,"stage")
    if "decode" in selected:
        cases.extend(case("cold",500000,n,metric="decode",target=40) for n in (16384,32768))
    if "e2e" in selected:
        cases.extend(case("cold",n,k,metric="e2e",target=t) for (n,k),t in E2E.items())
        cases.extend(case("warm",n,k,34,"e2e") for n,k in ((8192,2048),(500000,16384)))
    if selected & {"ttft","prefill"}:
        for n in LENGTHS:
            for key in ("prefill","ttft"):
                if key in selected:
                    target = {"prefill":250,"ttft":2100}[key] if n==500000 else None
                    cases.append(case("cold",n,1,metric=key,target=target))
    if "ttft" in selected:
        for n in BUDGET:
            for k in (34,256,1024):
                cases.append(case("warm",n,1,k,"ttft",1 if (n,k)==(500000,34) else None))
        for n,k in ((100000,4096),(100000,16384),(250000,8192),(500000,16384)):
            cases.extend(case(mode,n,1,k,"ttft") for mode in ("partial","edited"))
    if "work" in selected:
        cases.append(case("work",0,100000,metric="work",target=2400))
    return cases

def direction(metric):
    return 1 if metric in ("decode","prefill") else -1

def decision(case, values):
    key,target = case["metric"],case["target"]
    require(values and all(math.isfinite(x) and x>0 for x in values),"invalid samples")
    median = stats.median(values)
    gap = direction(key)*(target-median) if target is not None else None
    passed = None if gap is None else gap<=0
    failures = sum(direction(key)*(target-x)>0 for x in values) if target is not None else 0
    return dict(median=median,gap=gap,passed=passed if len(values)>=3 else None,
                impossible=failures>=2,spread=max(values)-min(values),samples=values)

def compare(key,a,b):
    require(len(a)==len(b)>=3 and min(a+b)>0,"paired samples")
    ref,trial = map(stats.median,(a,b))
    # Conservative observed noise envelope, not a confidence interval.
    noise = max(max(v)-min(v) for v in (a,b))
    gain = direction(key)*(trial-ref)
    return dict(reference=ref,change=gain,percent=100*gain/ref,noise=noise,
                improved=gain>noise,regression=gain < -noise)

def reliability(pairs):
    require(len(pairs)>=2 and all(a>0 and b>0 for a,b in pairs),"calibration")
    errors = [abs(a/b-1) for a,b in pairs]
    flips = sum((a-c)*(b-d)<0 for i,(a,b) in enumerate(pairs) for c,d in pairs[:i] if abs(b-d)>.03*d)
    a,b = zip(*pairs)
    correlation = stats.correlation(a,b) if len(set(a))>1 and len(set(b))>1 else None
    return dict(error=max(errors),reversals=flips,correlation=correlation,passed=max(errors)<=.03 and not flips)

def promote(rows, calibration):
    eligible = []
    for metric in METRICS:
        group = [r for r in rows if r["case"]["metric"]==metric]
        if not group or not calibration.get(metric,{}).get("passed"):
            continue
        if any(r["regression"] for r in group):
            continue
        if metric=="decode":
            if any(r["case"]["count"]==2048 and r["passed"] for r in group):
                eligible.append(metric)
        elif any(r["improved"] or r["passed"] for r in group):
            eligible.append(metric)
    return eligible

def quality_pass(rows):
    require(rows,"empty logits")
    from client import percentile
    kl = [r["kl"] for r in rows]
    nll = stats.mean(r["nll_trial"]-r["nll_ref"] for r in rows)
    top = stats.mean(r["top1"] for r in rows)
    mean,p99 = stats.mean(kl),percentile(kl,.99)
    return dict(kl=mean,p99=p99,top1=top,nll=nll,
                passed=mean<=.001 and p99<=.01 and top>=.99 and nll<=.01)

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
