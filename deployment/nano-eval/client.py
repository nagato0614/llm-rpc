"""Single-slot isolated server. No automatic retries inside a stateful replay."""
import json
import math
import sys
import policy
import records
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

_progress = None
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def request(path, payload=None):
    req = urllib.request.Request(f"http://127.0.0.1:{policy.SETTINGS['port']}"+path, None if payload is None else encode(payload),
                                 {"Content-Type":"application/json"})
    return HTTP.open(req,timeout=policy.SETTINGS["timeout"]["stall"])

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

class SlowDecode(RuntimeError):
    def __init__(self, windows):
        super().__init__("consecutive slow windows")
        self.windows = windows

def stream(events, start, ids, count, possible, fixed=None, stop=False, control=None):
    tokens, times, windows = [], [], []
    last_ms = 0
    indices = []
    cutoff = policy.SETTINGS["cutoff"]
    window = cutoff["window"]
    slow = 0
    progress = -1
    last_progress = start
    final = None
    for now,event in events:
        if _progress:
            _progress(event)
        if "error" in event:
            raise RuntimeError(str(event["error"]))
        if "prompt_progress" in event:
            processed = event["prompt_progress"]["processed"]
            if processed>progress:
                progress,last_progress = processed,now
            if now-last_progress > policy.SETTINGS["timeout"]["stall"]:
                raise TimeoutError("prefill stalled")
            continue
        part = event["tokens"]
        tokens.extend(part)
        indices.extend([event.get('tokens_predicted',len(tokens))]*len(part))
        times.extend([now]*len(part))
        if event["stop"]:
            final = event
            continue
        if part and indices[-1] and indices[-1]%window==0:
            ms = event.get("timings",{}).get("predicted_ms")
            if ms is not None and ms>last_ms:
                windows.append(dict(end=indices[-1],tps=(window if last_ms else window-1)*1000/(ms-last_ms)))
                # Compare cumulative timestamps to avoid cancellation at exactly 30 tok/s.
                below = ms > last_ms + (window if last_ms else window-1)*1000/cutoff["slow_tps"]
                last_ms = ms
                slow = slow+1 if below else 0
                if stop and cutoff["slow"] and slow>=cutoff["windows"]:
                    raise SlowDecode(windows)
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
    require(math.isfinite(pre) and math.isfinite(dec) and pre>=0 and dec>=0
            and (count==1 or dec>0) and (not new or pre>0),"invalid timings")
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
                  decode_gap_ms=1000*dec/(count-1)-1000/policy.SETTINGS["goals"]["decode"] if count>1 else None,
                  prefill_target_s=new/policy.SETTINGS["goals"]["prefill"],other_estimate_s=other,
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
                   cache_prompt=bool(possible),return_tokens=True,stream=True,timings_per_token=True,return_progress=True)
    start = time.monotonic()
    with request("/completion",payload) as response:
        result,tokens = stream(events(response),start,ids,count,possible,fixed,stop,control)
    if fixed is not None:
        require(not (control/"request").exists(),"hook inactive")
    return result,tokens

def tool_check():
    payload = dict(model="nano-local",input="Call check with path loop.js. Return only the tool call.",
                   tools=[dict(type="function",name="check",parameters=dict(type="object",
                           properties={"path":{"type":"string"}},required=["path"]))],tool_choice="required",
                   max_output_tokens=128,temperature=0)
    response = fetch("/v1/responses",payload)
    calls = [x for x in response["output"] if x["type"]=="function_call"]
    if len(calls)!=1 or calls[0]["name"]!="check":
        return False
    try:
        return json.loads(calls[0]["arguments"])=={"path":"loop.js"}
    except (TypeError,ValueError):
        return False

def function(ids, count):
    result = fetch("/completion",dict(model="nano-local",prompt=ids,n_predict=count,return_tokens=True,
                                      temperature=0,seed=42,ignore_eos=False,cache_prompt=False,stream=False))
    require(not result["truncated"] and result["tokens_evaluated"]==len(ids)
            and result["timings"]["cache_n"]==0 and result["tokens_predicted"]<=count,"function response")
    return result["content"]

def common(left,right):
    return next((i for i,(a,b) in enumerate(zip(left,right)) if a!=b),min(len(left),len(right)))

def prefill_sequence(ids, fixed, control, stop, run=complete):
    # Prime a single slot once. Reuse the fixed generated IDs so candidates have identical inputs.
    require(len(ids)==60000+sum(policy.PREFILL_TURNS) and len(fixed)>=256,"sequence shape")
    history = ids[:60000]
    run(history,1,control=control)
    rows = []
    cursor = len(history)
    start = time.monotonic()
    for size in policy.PREFILL_TURNS:
        prompt = history+ids[cursor:cursor+size]
        cursor += size
        require(len(prompt)<=100000,"sequence input limit")
        row,tokens = run(prompt,256,len(history),fixed[:256],control,stop=stop)
        require(row["cached"]==len(history) and tokens==fixed[:256],"sequence reuse")
        rows.append(row)
        history = prompt+tokens[:-1]
    total = sum(row["prefill_s"] for row in rows)
    return dict(rows=rows,prefill=sum(policy.PREFILL_TURNS)/total,prefill_s=total,
                e2e=time.monotonic()-start,decode_s=sum(row["decode_s"] for row in rows),
                ttft_stats=distribution([row["ttft"] for row in rows]),
                e2e_stats=distribution([row["e2e"] for row in rows]))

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
    return dict(totals,work=elapsed,work_gap_s=elapsed-policy.SETTINGS["goals"]["work"] if limit==policy.SETTINGS["work_counts"][-1] else None,
                effective_tps=limit/elapsed,decode=limit/totals["decode_s"],
                reuse=totals["cached"]/totals["input"],ttft_stats=distribution([r["ttft"] for r in rows]),
                thirds=[sum(r["generated"] for r in group)/sum(r["e2e"] for r in group) if group else None
                        for group in thirds],rows=rows)

def slot(action, name):
    return fetch("/slots/0?action="+action,{"filename":name})

def has_snapshot(folder,key):
    return (folder/(key+".json")).is_file() or records.archive_path(folder/key).is_file()


def snapshot(folder, ids, identity, save):
    key = digest(dict(identity=identity,prefix=token_hash(ids),format=1))
    path = folder/(key+".bin")
    meta = folder/(key+".json")
    if save:
        require(not path.exists() and not has_snapshot(folder,key),"snapshot exists")
        result = slot("save",path.name)
        require(result["n_saved"]==len(ids),"saved size")
        write(meta,dict(key=key,size=path.stat().st_size,sha256=binary_hash(path)))
        if records.enabled(folder):
            records.snapshot(folder,key)
        return result
    if records.archive_path(folder/key).exists():
        require(not path.exists() and not meta.exists(),"unexpected snapshot files")
        with records.unpack(folder/key) as temp:
            try:
                shutil.copyfile(temp/path.name,path)
                return restore_snapshot(path,temp/meta.name,key,ids)
            finally:
                path.unlink(missing_ok=True)
    return restore_snapshot(path,meta,key,ids)


def restore_snapshot(path,meta,key,ids):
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

def summarize_telemetry(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    require(rows,"empty telemetry")
    if rows[0].get("mock"):
        return dict(mock=True,samples=len(rows))
    gpu = [list(map(float,row["gpu"].split(","))) for row in rows]
    pcie = [row["pcie"].split() for row in rows if row.get("pcie")]
    cpu = [x["cpu_pct"] for x in rows if x.get("cpu_pct") is not None]
    return dict(samples=len(rows),cpu_pct=statistics.mean(cpu) if cpu else None,temperature_max_c=max(x[0] for x in gpu),
                sm_mhz=statistics.median(x[1] for x in gpu),vram_peak_mib=max(x[2] for x in gpu),
                gpu_pct=statistics.mean(x[4] for x in gpu),memory_busy_pct=statistics.mean(x[5] for x in gpu),
                ram_available_min_kib=min(int(x["ram"]["MemAvailable"].split()[0]) for x in rows),
                swap_free_min_kib=min(int(x["ram"]["SwapFree"].split()[0]) for x in rows),
                pcie_rx_mb_s=statistics.mean(float(x[-2]) for x in pcie) if pcie else None,
                pcie_tx_mb_s=statistics.mean(float(x[-1]) for x in pcie) if pcie else None)

def telemetry(stop, out, proc, errors, mock, ready):
    swaps = 0
    previous = None
    old_cpu = None
    with out.open("x") as stream:
        while not stop.is_set():
            if mock:
                print(json.dumps(dict(epoch=time.time(),mock=True)),file=stream,flush=True)
                ready.set()
                stop.wait(.1)
                continue
            gpu = subprocess.run(["nvidia-smi","--query-gpu=temperature.gpu,clocks.sm,memory.used,pcie.link.gen.current,utilization.gpu,utilization.memory",
                                  "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=10)
            ram = {k:v for k,v in (line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
                   if k in ("MemAvailable","SwapFree","SwapTotal")}
            pcie = subprocess.run(["nvidia-smi","dmon","-s","t","-c","1"],capture_output=True,text=True,timeout=10)
            if gpu.returncode:
                errors.append("telemetry failed: "+gpu.stderr.strip())
                proc.terminate()
                return
            free = int(ram["SwapFree"].split()[0])
            swaps = swaps+1 if previous is not None and previous-free>=policy.SETTINGS["swap_kib"] else 0
            previous = free
            if swaps>=policy.SETTINGS["swap_intervals"] or shutil.disk_usage(out.parent).free<policy.SETTINGS["free_gib"]*2**30:
                errors.append("sustained swap or insufficient disk space")
                proc.terminate()
                return
            try:
                stat = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")",1)[1].split()
                ticks = int(stat[11])+int(stat[12])
                sample = (time.monotonic(),ticks)
                cpu = None if old_cpu is None else 100*(ticks-old_cpu[1])/os.sysconf("SC_CLK_TCK")/(sample[0]-old_cpu[0])
                old_cpu = sample
            except FileNotFoundError:
                return
            print(json.dumps(dict(epoch=time.time(),gpu=gpu.stdout.strip(),ram=ram,cpu_pct=cpu,
                                  pcie=pcie.stdout.splitlines()[-1] if pcie.returncode==0 and pcie.stdout else None)),file=stream,flush=True)
            ready.set()
            stop.wait(1)

def isolated(config, folder, callback, hook=True):
    mock = config.get("mock",False)
    require(mock or os.uname().sysname=="Linux","Linux only")
    control = folder/"control"
    control.mkdir()
    env = dict(os.environ,LD_LIBRARY_PATH=config["libraries"])
    for name in ("LD_PRELOAD","NANO_TF_DIR","NANO_SHORTCUT","NANO_BALANCE_FIXED",
                 "NANO_BALANCE_TIMING","GGML_CPU_NANO_FUSE","LLAMA_MOE_CACHE_TRACE","NANO_MOE_HOST_PROFILE","NANO_PREFILL_SHORTCUT"):
        env.pop(name,None)
    env.update(config.get("features", {}))
    if config.get("diagnostic"):
        env["NANO_BALANCE_TIMING"] = "1"
    if hook:
        env.update(NANO_TF_DIR=str(control))
        if not mock:
            env.update(LD_PRELOAD=config["hook"])
    else:
        env.pop('LD_PRELOAD',None)
    port = policy.SETTINGS["port"]
    args = [config["server"],*config["args"],"--host","127.0.0.1","--port",str(port),"--parallel","1",
            "--ctx-size","534528","--slot-save-path",config["slots"]]
    require(not any(x.startswith(("--host","--port","--parallel","--ctx-size","--slot-save-path","--spec"))
                    for x in config["args"]),"unsafe arguments")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1",port))
    if mock:
        args = [sys.executable,str(Path(__file__).with_name("mock_server.py")),str(port),config.get("fault","ok")]
    else:
        gpu = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"])
        require(not gpu.strip(),"GPU occupied")
    start = time.monotonic()
    errors = []
    with (folder/"server.log").open("x") as log:
        proc = subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(policy.SETTINGS["timeout"]["startup"]):
                require(proc.poll() is None,"server exited")
                try:
                    if fetch("/health")["status"]=="ok" and proc.poll() is None:
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("startup")
            maps = [] if mock else Path(f"/proc/{proc.pid}/maps").read_text().splitlines()
            if not mock:
                require(Path(f"/proc/{proc.pid}/exe").resolve()==Path(config["server"]).resolve(),"unexpected executable")
                require([x["id"] for x in fetch("/v1/models")["data"]]==["nano-local"],"model ID")
                live = dict(x.split("=",1) for x in Path(f"/proc/{proc.pid}/environ").read_bytes().decode().split("\0") if "=" in x)
                for name in ("NANO_SHORTCUT","NANO_BALANCE_FIXED","GGML_CPU_NANO_FUSE","LD_PRELOAD","LD_LIBRARY_PATH",
                             "NANO_MOE_HOST_PROFILE","NANO_PREFILL_SHORTCUT"):
                    require(live.get(name)==env.get(name),"unexpected environment: "+name)
            loaded = sorted({line.split()[-1] for line in maps if "/libllama" in line or "/libggml" in line})
            for library in config.get("expected", []):
                require(str(Path(library).resolve()) in loaded, "unexpected library: "+library)
            write(folder/"loaded.json", loaded)
            load = time.monotonic()-start
            stop = threading.Event()
            ready = threading.Event()
            def watch():
                try:
                    telemetry(stop,folder/"telemetry.jsonl",proc,errors,mock,ready)
                except Exception as exc:
                    errors.append(str(exc))
                    proc.terminate()
                finally:
                    ready.set()
            monitor = threading.Thread(target=watch)
            monitor.start()
            try:
                require(ready.wait(25),"telemetry startup timeout")
                require(not errors and proc.poll() is None and (folder/"telemetry.jsonl").stat().st_size>0,
                        "telemetry startup failed: "+"; ".join(errors))
                result = callback(control)
                require(not errors,"; ".join(errors))
                require(proc.poll() is None,"server failed")
                require((folder/"telemetry.jsonl").stat().st_size>0,"missing telemetry")
                if not mock:
                    for line in (folder/"server.log").read_text().splitlines():
                        if any(x in line.lower() for x in ("out of memory","cuda error","cudaerror","cuda graph failed")):
                            raise RuntimeError(line)
                return dict(result,load_s=load)
            finally:
                stop.set()
                monitor.join()
        except BaseException as error:
            log.flush()
            failures = (folder/"server.log").read_text(errors="replace").lower()
            if any(x in failures for x in ("out of memory","cuda error","cudaerror","cuda graph failed")):
                raise RuntimeError("CUDA/OOM") from error
            if errors:
                raise RuntimeError(errors[0]) from error
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
