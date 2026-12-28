"""Linux-only bounded screen, on the archived Nano B runtime."""
import ctypes as ct
import fcntl
import json
import math
import os
import re
import runpy
import shutil
import statistics as stats
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import client
import data
import policy
from data import require
from fiddler_build import BASE, HERE, LIBS, MODEL, ROOT, prepare

def telemetry(stop, out, proc, errors, mock, ready):
    nv = ct.CDLL("libnvidia-ml.so.1")
    def call(fn,*args):
        require(getattr(nv,"nvml"+fn)(*args)==0,fn)
    call("Init_v2")
    dev = ct.c_void_p()
    call("DeviceGetHandleByIndex_v2",0,ct.byref(dev))
    previous = None
    with out.open("w") as stream:
        while not stop.is_set():
            now = time.monotonic()
            mem = (ct.c_ulonglong*3)()
            util = (ct.c_uint*2)()
            def rate(kind):
                value = ct.c_uint()
                call("DeviceGetPcieThroughput",dev,kind,ct.byref(value))
                return value.value/1024
            call("DeviceGetMemoryInfo",dev,ct.byref(mem))
            call("DeviceGetUtilizationRates",dev,ct.byref(util))
            stat = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")",1)[1].split()
            ticks = int(stat[11])+int(stat[12])
            if previous:
                cpu = 100*(ticks-previous[1])/os.sysconf("SC_CLK_TCK")/(now-previous[0])
                print(json.dumps([now,rate(1),rate(0),cpu,util[0],int(stat[21])*os.sysconf("SC_PAGE_SIZE")/2**20,
                                  mem[2]/2**20]),file=stream,flush=True)
                ready.set()
            previous = now,ticks
            stop.wait(.04)
    call("Shutdown")

def resources(samples,start,end,tokens):
    rows = [x for x in samples if start<=x[0]<end]
    require(rows,"no samples")
    cols = list(zip(*rows))
    values = dict(samples=len(rows),cpu_pct=stats.mean(cols[3]),gpu_pct=stats.mean(cols[4]),
                  rss_peak_mib=max(cols[5]),vram_peak_mib=max(cols[6]))
    for direction,col in zip(("rx","tx"),cols[1:3]):
        rate = stats.mean(col)
        total = rate*(end-start)
        values[direction] = dict(mib_s=rate,mib=total,mib_token=total/tokens)
    return values

def config(folder,root,variant,build,libs,diag):
    for name in ("disk","slots"):
        (folder/name).mkdir()
    args = ["-m",str(MODEL),"--mmproj",str(MODEL.parent/"mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"),
            "--no-mmproj-offload","--alias","nano-local","-t","8","-tb","8","-b","256","-ub","32","-fa","on",
            "-ctk","q8_0","-ctv","q8_0","--load-mode","dio","--reasoning-effort","low","--predict","32768",
            "--cache-ram","1024","--cache-disk",str(folder/"disk"),"--cache-disk-max-size","4096","--fit","off",
            "-ngl","99","--cpu-moe","--no-repack","--moe-cache-mib","5120","--moe-cache-cpu-share","0.5","--metrics"]
    features = dict(NANO_BALANCE_FIXED="1",NANO_SHORTCUT="shared",GGML_CPU_NANO_FUSE="1",
                    GGML_OP_OFFLOAD_MIN_BATCH="32" if variant=="A" else "33")
    if variant=="C":
        features["NANO_FID_TABLE"] = str(root/"table")
    if diag:
        features["NANO_FID_PROFILE"] = "1"
    if diag=="join":
        features["NANO_FID_JOIN"] = "1"
    expected = [build/"libllama.so.1",LIBS[0]/"libggml-cpu.so.1",LIBS[1]/"libggml-cuda.so.1"]
    return dict(server=str(BASE/"llama-server"),args=args,features=features,expected=list(map(str,expected)),
                slots=str(folder/"slots"),libraries=libs,diagnostic=diag,hook=str(root/"hook.so"))

def fixture(n):
    text = "".join(f"""試験記録{i}。分散処理では要求IDを照合し、再送時に同じデータを二重登録しない。
def accept_{i}(key, seen):
    if key in seen: return False
    seen.add(key)
    return True
$ pytest tests/test_{i}.py -q
{i+2} passed in 0.{i:03d}s
""" for i in range(n//40+2))
    def encode(s,bos=False):
        return client.fetch("/tokenize",dict(content=s,add_special=bos,parse_special=False))["tokens"]
    tail = encode("\n以上のテストの目的と、追加すべき境界条件を日本語で詳しく説明してください。\n")
    ids = encode(text,True)[:n-len(tail)]+tail
    require(len(ids)==n,"fixture")
    return ids

def trial(root,build,libs,variant,n,k,diag=False,quality=None,fixed=None):
    tag = f"{variant}-{n}-{k}"
    with tempfile.TemporaryDirectory(dir=root,prefix=tag) as name:
        folder = Path(name)
        cfg = config(folder,root,variant,build,libs,diag)
        log = folder/"server.log"
        def execute(control):
            ids = fixture(n)
            client.complete(ids[32:96],8,control=control)
            offset = log.stat().st_size
            if quality:
                vocab = client.fetch("/v1/models")["data"][0]["meta"]["n_vocab"]
                require(vocab*4*k*2<2**30,"capture limit")
                quality.mkdir()
                return client.quality(ids,fixed,control,quality,vocab,1)
            start = time.monotonic()
            row,tokens = client.complete(ids,k,control=control,stop=True)
            end = time.monotonic()
            require(max(tokens)<client.fetch("/v1/models")["data"][0]["meta"]["n_vocab"],"token range")
            require(len(set(tokens))>=4 and len(set(tokens[-32:]))>1,"degenerate output")
            samples = list(map(json.loads,(folder/"telemetry.jsonl").read_text().splitlines()))
            boundary = start+row["ttft"]
            out = {key:row[key] for key in ("prefill","decode","prefill_s","decode_s","ttft","e2e","cached","output_sha256")}
            out.update(variant=variant,n=n,k=k,input_sha256=data.token_hash(ids),
                       pp=resources(samples,start,boundary,n),tg=resources(samples,boundary,end,k-1))
            if diag:
                trace = log.read_bytes()[offset:].decode(errors="replace")
                if diag=="join":
                    deltas = list(map(int,re.findall(r"FID_JOIN (-?\d+)",trace)))
                    require(len(deltas)==trace.count("FID 32 ") and deltas,"missing joins")
                    return dict(variant=variant,calls=len(deltas),wait_cpu_us=sum(max(x,0) for x in deltas),
                                wait_gpu_us=sum(max(-x,0) for x in deltas),input_sha256=data.token_hash(ids))
                try:
                    out["profile"] = profile(trace,variant,n,k)
                except Exception:
                    (root/(variant+".trace")).write_text(trace)
                    data.write(root/(variant+".partial"),out)
                    raise
            if n==8192 and variant=="A":
                (root/"targets").write_text(json.dumps(tokens[:256]))
            return out
        try:
            return client.isolated(cfg,folder,execute)
        except Exception:
            if log.exists():
                print(log.read_text(errors="replace")[-1200:],file=sys.stderr)
            raise

def setup(root):
    policy.SETTINGS["port"] = 19287
    policy.SETTINGS["cutoff"]["window"] = 64
    client.telemetry = telemetry
    for key in ("NANO_FID_TABLE","NANO_FID_PROFILE","NANO_FID_JOIN","LD_PRELOAD","NANO_TF_DIR"):
        os.environ.pop(key,None)
    require(not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).strip(),"GPU busy")
    return prepare(root)

def profile(log,variant,n,k,*,splits_required=True):
    def columns(label):
        return [x.split() for x in re.findall(label+r" ([^\n]+)",log)]
    rows = [list(map(int,x)) for x in columns("FID")]
    # Server checkpoint boundaries can split off a smaller host batch and a device tail.
    host_tokens = sum(x[0] for x in rows)
    require(host_tokens%28==0 and 0<=n-host_tokens//28<=8,"missing host calls")
    full = [x for x in rows if x[0]==32]
    require(full and len(full)%28==0,"partial layer group")
    require((sum(x[3] for x in full)==0)==(variant=="A"),"CPU path")
    n = host_tokens//28
    totals = list(map(sum,zip(*rows)))
    _,h,weighted,c,p,f,e,size,requested,ns,*hist = totals
    require(sum(hist)==h+c+f and sum(i*x for i,x in enumerate(hist,1))==280*n,"route accounting")

    splits = columns("FID_SPLIT")
    times = {key:sum(int(x[1]) for x in splits if x[0].startswith(key)) for key in ("CPU","CUDA")}
    if splits_required:
        require(times["CUDA"] and (variant=="A" or times["CPU"]),"split hook")
    counts = [list(map(int,x)) for x in columns("NANO_COUNT")]
    require([x[0] for x in counts]==[0,k-1],"decode samples")
    _,dh,df,dc,db = [b-a for a,b in zip(*counts)]
    require(dh+df+dc==280*(k-1),"decode accounting")
    layers = [list(map(int,x)) for x in columns("NANO_LAYER")]
    require(len(layers) in (28,56),"layer counters")
    if len(layers)==28:
        layers = [[0]*9 for _ in layers]+layers
    half = len(layers)//2
    dt = [sum(b[i]-a[i] for a,b in zip(layers[:half],layers[half:])) for i in (5,6,7,8)]
    return dict(prefill=dict(host_tokens=n,full_tokens=len(full)*32//28,cpu_full=sum(x[3] for x in full),hits=h,hit=h/(h+c+f),weighted_hit=weighted/(280*n),cpu=c,gpu=h+f,
                             cpu_pairs=p,gpu_pairs=280*n-p,fills=f,evictions=e,bytes=size,mib_token=size/2**20/n,
                             hist=hist,fallback=requested-c if variant=="C" else 0,decision_ns_layer=ns/len(rows),
                             split_us=times if splits else None,pre_sync_us=sum(int(x[2]) for x in splits) if splits else None),
                decode=dict(hits=dh,hit=dh/(dh+df+dc),weighted_hit=dh/(dh+df+dc),fills=df,evictions=df,
                            cpu=dc,cpu_pairs=dc,gpu=dh+df,gpu_pairs=dh+df,bytes=db,mib_token=db/2**20/(k-1),
                            hist=[dh+df+dc],elapsed_us=dt[0],cpu_us=dt[1],gpu_us=dt[2],wait_us=dt[3]))

def select(rows,variants):
    values = {v:[r["prefill"] for r in rows if r["variant"]==v] for v in variants}
    def beat(v,w):
        return min(values[v])>max(values[w])
    return [v for v in variants if v!="A" and beat(v,"A")], any(
        v!="A" and not beat(v,"A") and not beat("A",v) for v in variants)

def compare(ref,dest):
    metrics = runpy.run_path(str(HERE.parent/"design-study/evidence/tf-metrics.py.txt"))
    s = metrics["compare"](ref,dest)["summary"]
    manifest = json.loads((ref/"manifest.json").read_text())
    inside = []
    for i in range(256):
        x,y = (metrics["load_row"](d,i,manifest["vocab_size"]) for d in (ref,dest))
        top = max(range(len(x)),key=x.__getitem__)
        inside.append(sum(v>y[top] for v in y)<5)
    s["top5_inclusion"] = stats.mean(inside)
    s["ppl_ratio"] = 1+s["ppl_relative"]
    s["nll_delta"] = math.log(s["ppl_ratio"])
    del s["pass"]
    s["reference_only"] = (s["kl_mean"]<=.003 and s["kl_p99"]<=.03 and s["top1_mean"]>=.99
                           and s["top5_inclusion"]>=.999 and abs(s["nll_delta"])<=.01 and s["ppl_ratio"]<=1.01)
    return s

def summary(rows):
    out = {}
    for n,v in sorted({(x["n"],x["variant"]) for x in rows}):
        group = [x for x in rows if (x["n"],x["variant"])==(n,v)]
        result = dict(count=len(group))
        for field in ("prefill","decode","prefill_s","decode_s","ttft","e2e","pp.rx.mib_token",
                      "pp.tx.mib_token","tg.rx.mib_token","tg.tx.mib_token","pp.cpu_pct","pp.gpu_pct"):
            vals = []
            for row in group:
                value = row
                for part in field.split("."):
                    value = value[part]
                vals.append(value)
            result[field] = [stats.median(vals),min(vals),max(vals)]
        out[str(n)+v] = result
    return out

def screen(root):
    build,libs,key,cal = setup(root)
    spec = dict(environment=key,calibration=cal,library=build.name)
    identity = root/"identity.json"
    if identity.exists():
        require(json.loads(identity.read_text())==spec,"changed environment, use a fresh directory")
    else:
        data.write(identity,spec)
    report = dict(**spec,runs=[],diagnostics=[],quality={},stopped=[],orders=[])
    def save():
        report["summary"] = summary(report["runs"])
        tmp = root/"report.tmp"
        tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
        tmp.replace(root/"report.json")
    stopped = report["stopped"]
    def run(v,n,index,diag=False):
        if v in stopped:
            return
        file = root/(f"{v}{n}"+("-diag" if diag else f"-{index}" if index else "")+".json")
        if not file.exists():
            try:
                row = trial(root,build,libs,v,n,512 if n==8192 else 128,diag)
            except client.SlowDecode as ex:
                row = dict(slow=ex.windows)
            data.write(file,row)
        row = json.loads(file.read_text())
        if "slow" in row:
            require(v!="A","baseline slow")
            stopped.append(v)
            save()
            return
        require(row["n"]==n and row["variant"]==v and row["cached"]==0,"checkpoint")
        require(all(x["input_sha256"]==row["input_sha256"] for x in report["runs"] if x["n"]==n),"input mismatch")
        report["diagnostics" if diag else "runs"].append(row)
        print(file.name,row["prefill"],row["decode"],flush=True)
        same = [x for x in report["runs"] if x["variant"]==v]
        if not diag and len(same)>=2 and all(x["decode"]<30 for x in same[-2:]):
            require(v!="A","baseline slow")
            stopped.append(v)
        save()
    for v in "ABC":
        run(v,512,0)
    for v in "ABC":
        run(v,512,0,True)
    candidates = []
    for i,order in enumerate(("ABC","BCA","CAB","CBA","BAC")):
        report["orders"].append(order)
        for v in order:
            run(v,2048,i)
        if i>=2:
            candidates,tied = select([x for x in report["runs"] if x["n"]==2048],
                                     [v for v in "ABC" if v not in stopped])
            if not tied:
                break
    report["promoted"] = candidates
    if candidates:
        for v in ["A",*candidates]:
            run(v,8192,0)
        first = {x["variant"]:x["prefill"] for x in report["runs"] if x["n"]==8192}
        keep = [v for v in candidates if v not in stopped and first[v]>first["A"]]
        if keep:
            for i,order in enumerate(([*keep,"A"],[keep[-1],"A",*keep[:-1]]),1):
                for v in order:
                    run(v,8192,i)
            good,_ = select([x for x in report["runs"] if x["n"]==8192],
                            ["A",*(v for v in keep if v not in stopped)])
            previous = root/"quality.json"
            if good and previous.exists():
                report["quality"] = json.loads(previous.read_text())
                require(set(good)==set(report["quality"]),"quality checkpoint")
            elif good:
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    fixed = json.loads((root/"targets").read_text())
                    for v in ["A",*good]:
                        dest = Path(tmp)/v
                        trial(root,build,libs,v,8192,256,quality=dest,fixed=fixed)
                        if v!="A":
                            report["quality"][v] = compare(Path(tmp)/"A",dest)
                            shutil.rmtree(dest)
                            save()
                data.write(previous,report["quality"])
    report["joins"] = {}
    for v in "BC":
        if v in stopped:
            continue
        path = root/(v+"-join.json")
        if not path.exists():
            data.write(path,trial(root,build,libs,v,512,128,"join"))
        row = json.loads(path.read_text())
        require(row["input_sha256"]==report["runs"][0]["input_sha256"],"join input")
        report["joins"][v] = row
    report["complete"] = True
    save()

if __name__=="__main__":
    root = Path(sys.argv[1]).resolve()
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    with (root/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        screen(root)
