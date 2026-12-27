"""Single-slot isolated server. No automatic retries inside a stateful replay."""
import json
import os
import shutil
import socket
import statistics
import struct
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from data import file_hash as binary_hash, SAMPLING, digest, encode, prefix, require, token_hash, write

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def request(path, payload=None):
    req = urllib.request.Request("http://127.0.0.1:18080"+path, None if payload is None else encode(payload),
                                 {"Content-Type":"application/json"})
    return HTTP.open(req,timeout=86400)

def fetch(path, payload=None):
    with request(path,payload) as res:
        return json.load(res)

def percentile(values,p):
    values = sorted(values)
    pos = (len(values)-1)*p
    i = int(pos)
    return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(pos-i)

def distribution(values):
    return dict(mean=statistics.mean(values),p50=percentile(values,.5),p95=percentile(values,.95),
                p99=percentile(values,.99),maximum=max(values))

def stream(events, start, ids, count, possible, fixed=None, stop=False, control=None):
    tokens, times, windows = [], [], []
    last_ms = 0
    indices = []
    final = None
    for now,event in events:
        if "error" in event:
            raise RuntimeError(str(event["error"]))
        if "prompt_progress" in event:
            continue
        part = event["tokens"]
        tokens.extend(part)
        indices.extend([event.get('tokens_predicted',len(tokens))]*len(part))
        times.extend([now]*len(part))
        if event["stop"]:
            final = event
            continue
        if part and indices[-1] and indices[-1]%1024==0:
            ms = event.get("timings",{}).get("predicted_ms")
            if ms is not None and ms>last_ms:
                windows.append(dict(end=indices[-1],tps=(1024 if last_ms else 1023)*1000/(ms-last_ms)))
                last_ms = ms
                if stop and len(windows)>1 and windows[-2]["end"]==indices[-1]-1024:
                    if max(w["tps"] for w in windows[-2:])<30:
                        raise RuntimeError("two consecutive slow windows")
    elapsed = time.monotonic()-start
    observed = len(tokens)
    sampling = {}
    if control:
        path = control/"samples"
        raw = path.read_bytes()
        require(len(raw)==24*count,"sampler count")
        path.unlink()
        rows = list(struct.iter_unpack("<qqq",raw))
        full = [r[0] for r in rows]
        require(all(0<i<=count and full[i-1]==t for i,t in zip(indices,tokens)),"SSE ID mismatch")
        tokens = full
        stamps = [r[1] for r in rows]
        gaps_ms = [(b-a)/1e6 for a,b in zip(stamps,stamps[1:])]
        require(all(x>0 for x in gaps_ms),"sampling clock")
        sampling = dict(sampling_hook_s=sum(r[2] for r in rows)/1e9,first_hook_ms=rows[0][2]/1e6,
                        sampler_intervals_ms=distribution(gaps_ms) if gaps_ms else None,
                        sampler_stalls_100ms=sum(x>=100 for x in gaps_ms),
                        sampler_stalls_1s=sum(x>=1000 for x in gaps_ms),
                        sse_observed=observed)
    require(final and not final["truncated"] and final["tokens_evaluated"]==len(ids)
            and final["stop_type"]=='limit' and final["tokens_predicted"]==len(tokens)==count,"incomplete response")
    require(all(isinstance(x,int) and x>=0 for x in tokens),"invalid tokens")
    require(fixed is None or tokens==fixed,"forced IDs differ")
    t = final["timings"]
    cached,new = t["cache_n"],t["prompt_n"]
    require(t["predicted_n"]==count and not t.get("draft_n"),"unexpected sampling path")
    require(0<=cached<=possible and cached+new==len(ids),"cache mismatch")
    pre,dec = t["prompt_ms"]/1000,t["predicted_ms"]/1000
    require(times,"missing first SSE token")
    intervals = [1000*(b-a) for a,b in zip(times,times[1:])]
    gaps = None
    if intervals and observed==count and min(intervals)>0:
        gaps = dict(distribution(intervals),over100=sum(x>=100 for x in intervals),
                    over1000=sum(x>=1000 for x in intervals))
    other = elapsed-pre-dec
    result = dict(input=len(ids),generated=count,cached=cached,possible=possible,recomputed=possible-cached,
                  reuse=cached/len(ids),effective=cached/possible if possible else None,
                  ttft=times[0]-start,e2e=elapsed,prefill_s=pre,decode_s=dec,
                  prefill=new/pre if pre else None,decode=(count-1)/dec if count>1 and dec else None,steps=count-1,
                  ms_token=1000*dec/(count-1) if count>1 else None,
                  decode_gap_ms=1000*dec/(count-1)-25 if count>1 else None,
                  prefill_target_s=new/250,other_estimate_s=other,
                  fractions_estimate=[v/elapsed for v in (pre,dec,other)],windows=windows,
                  sse_intervals_ms=gaps,output_sha256=token_hash(tokens))
    result.update(sampling)
    return result,tokens

def events(response):
    for line in response:
        if line.startswith(b"data:"):
            raw = line[5:].strip()
            if raw==b"[DONE]":
                return
            yield time.monotonic(),json.loads(raw)

def complete(ids, count, possible=0, fixed=None, control=None, positions=(), stop=False):
    require(0<count and len(ids)+count<=534528,"context")
    if control:
        require(not (control/"samples").exists(),"stale samples")
        (control/"count").write_text(str(count))
    if fixed is not None:
        require(control and len(fixed)==count and not (control/"request").exists(),"control")
        tmp = control/"request.tmp"
        tmp.write_text(" ".join(map(str,[count,len(positions),*positions,*fixed])))
        tmp.replace(control/"request")
    payload = dict(SAMPLING,model="nano-local",id_slot=0,prompt=ids,n_predict=count,
                   cache_prompt=bool(possible),return_tokens=True,stream=True,timings_per_token=True)
    start = time.monotonic()
    with request("/completion",payload) as response:
        result,tokens = stream(events(response),start,ids,count,possible,fixed,stop,control)
    if fixed is not None:
        require(not (control/"request").exists(),"hook inactive")
    return result,tokens

def function(ids, count):
    result = fetch("/completion",dict(model="nano-local",prompt=ids,n_predict=count,return_tokens=True,
                                      temperature=0,seed=42,ignore_eos=False,cache_prompt=False,stream=False))
    require(not result["truncated"] and result["tokens_evaluated"]==len(ids)
            and result["timings"]["cache_n"]==0 and result["tokens_predicted"]<=count,"function response")
    return result["content"]

def common(left,right):
    return next((i for i,(a,b) in enumerate(zip(left,right)) if a!=b),min(len(left),len(right)))

def replay(turns, limit, control, run=complete):
    # Validate and slice before the clock starts. No tool execution or file reads in the loop.
    turns = list(prefix(turns,limit))
    history,rows = [],[]
    start = time.monotonic()
    for turn in turns:
        ids,fixed = turn["prompt"],turn["fixed"]
        possible = common(history,ids)
        row,tokens = run(ids,len(fixed),possible,fixed,control)
        require(tokens==fixed,"replay mismatch")
        history = ids+tokens[:-1]
        rows.append(row)
    elapsed = time.monotonic()-start
    totals = {key:sum(r[key] for r in rows) for key in ("input","cached","possible","recomputed","generated","prefill_s","decode_s")}
    require(totals["generated"]==limit,"replay count")
    totals["sampling_hook_s"] = sum(r.get("sampling_hook_s",0) for r in rows)
    thirds = [rows[i*len(rows)//3:(i+1)*len(rows)//3] for i in range(3)]
    return dict(totals,work=elapsed,work_gap_s=elapsed-2400 if limit==100000 else None,
                effective_tps=limit/elapsed,decode=limit/totals["decode_s"],
                reuse=totals["cached"]/totals["input"],ttft_stats=distribution([r["ttft"] for r in rows]),
                thirds=[sum(r["generated"] for r in group)/sum(r["e2e"] for r in group) if group else None
                        for group in thirds],rows=rows)

def slot(action, name):
    return fetch("/slots/0?action="+action,{"filename":name})

def snapshot(folder, ids, identity, save):
    key = digest(dict(identity=identity,prefix=token_hash(ids),format=1))
    path = folder/(key+".bin")
    meta = folder/(key+".json")
    if save:
        require(not path.exists() and not meta.exists(),"snapshot exists")
        result = slot("save",path.name)
        require(result["n_saved"]==len(ids),"saved size")
        write(meta,dict(key=key,size=path.stat().st_size,sha256=binary_hash(path)))
        return result
    require(json.loads(meta.read_text())==dict(key=key,size=path.stat().st_size,sha256=binary_hash(path)),"state mismatch")
    start = time.monotonic()
    result = slot("restore",path.name)
    require(result["n_restored"]==len(ids),"restore size")
    return dict(restore_s=time.monotonic()-start,restore_ms=result["timings"]["restore_ms"])

def quality(ids, fixed, control, dest, vocab, stride=8):
    positions = sorted(set(range(0,len(fixed),stride))|{len(fixed)-1})
    result,_ = complete(ids,len(fixed),fixed=fixed,control=control,positions=positions)
    write(dest/"manifest.json",dict(prefix_sha256=token_hash(ids),fixed=fixed,positions=positions,vocab_size=vocab))
    for step in positions:
        file = control/f"row-{step}.f32"
        require(file.stat().st_size==4*vocab,"row size")
        shutil.move(file,dest/file.name)
    return result

def telemetry(stop, out):
    with out.open("x") as stream:
        while not stop.is_set():
            gpu = subprocess.run(["nvidia-smi","--query-gpu=temperature.gpu,clocks.sm,memory.used,pcie.link.gen.current",
                                  "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=10)
            ram = {k:v for k,v in (line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
                   if k in ("MemAvailable","SwapFree","SwapTotal")}
            print(json.dumps(dict(epoch=time.time(),gpu=gpu.stdout.strip(),ram=ram)),file=stream,flush=True)
            stop.wait(1)

def isolated(config, folder, callback, hook=True):
    require(os.uname().sysname=="Linux","Linux only")
    control = folder/"control"
    control.mkdir()
    env = dict(os.environ,LD_LIBRARY_PATH=config["libraries"])
    for name in ("LD_PRELOAD","NANO_TF_DIR","NANO_SHORTCUT","NANO_BALANCE_FIXED",
                 "NANO_BALANCE_TIMING","GGML_CPU_NANO_FUSE","LLAMA_MOE_CACHE_TRACE"):
        env.pop(name,None)
    env.update(config.get("features", {}))
    if hook:
        env.update(NANO_TF_DIR=str(control),LD_PRELOAD=config["hook"])
    else:
        env.pop('LD_PRELOAD',None)
    args = [config["server"],*config["args"],"--host","127.0.0.1","--port","18080","--parallel","1",
            "--ctx-size","534528","--slot-save-path",config["slots"]]
    require(not any(x.startswith(("--host","--port","--parallel","--ctx-size","--slot-save-path","--spec"))
                    for x in config["args"]),"unsafe arguments")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1",18080))
    gpu = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"])
    require(not gpu.strip(),"GPU occupied")
    start = time.monotonic()
    with (folder/"server.log").open("x") as log:
        proc = subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(1800):
                require(proc.poll() is None,"server exited")
                try:
                    if fetch("/health")["status"]=="ok" and proc.poll() is None:
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("startup")
            maps = Path(f"/proc/{proc.pid}/maps").read_text().splitlines()
            loaded = sorted({line.split()[-1] for line in maps if "/libllama" in line or "/libggml" in line})
            for library in config.get("expected", []):
                require(str(Path(library).resolve()) in loaded, "unexpected library: "+library)
            write(folder/"loaded.json", loaded)
            load = time.monotonic()-start
            stop = threading.Event()
            monitor = threading.Thread(target=telemetry,args=(stop,folder/"telemetry.jsonl"))
            monitor.start()
            try:
                result = callback(control)
                require(proc.poll() is None,"server failed")
                return dict(result,load_s=load)
            finally:
                stop.set()
                monitor.join()
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
