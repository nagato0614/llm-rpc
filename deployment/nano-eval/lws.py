"""Private speed exploration. No S launch or change to the normal gates."""
import fcntl
import inspect
import json
import sys
import threading
import time
from pathlib import Path

import mtp_fs as fs
import pp250 as p

W=p.W
H=p.HERE
p.port=p.policy.SETTINGS["port"]=19557
p.policy.SETTINGS["timeout"]["stall"]=2400
p.require(W.parent==p.ROOT and W.name.startswith("long-lw-"),"private directory")
lock=(W/"sweep.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
fs.W=W
read=lambda path:json.loads(path.read_text())
check=p.require
sha=p.data.file_hash
replace=p.layer_build.replace
saved=read(H/"LW.json")
def build():
    # Reuse the exact isolated relink logic, with a second patch after the LW port.
    base=(H/"lw.py").read_text()
    source=base[base.index("def server_build("):base.index("worker.start()")]
    source=replace(source,'    source = (here / "layer_build.py").read_text()', '''        p.sp.run(["git","apply","--whitespace=error",here/"lws.patch"],cwd=d,check=True)
    source = (here / "layer_build.py").read_text()
    source = p.layer_build.replace(source,'cmd.extend(["-I"+str(HERE)', 'cmd.extend(["-I/usr/local/cuda/include","-I"+str(HERE)')
    source = p.layer_build.replace(source,"subprocess.run(link,cwd=tree", 'link.extend(["-L/usr/local/cuda/lib64","-lcudart","-Wl,-rpath,/usr/local/cuda/lib64"])\\n    subprocess.run(link,cwd=tree')''')
    source=replace(source,'    d = builder.build(','''    deps += [here/n for n in ["lws.h","lws-cuda.h","lws-stage.inc","lws.patch","lws.py"]]
    d = builder.build(''')
    source=replace(source,'link = W / "candidate"','link = W / "sweep"')
    scope=dict(globals())
    exec(source,scope)
    scope["build"]()
    p.hook()

def trace(text,n,width,faces):
    head=f"LWREQUEST {n} 0 1 {width}"
    check(head in text, "wrong route or cache")
    lines=text.rsplit(head,1)[1].splitlines()
    result=[]
    cursor=0
    for line in lines:
        parts=line.split()
        if not parts: continue
        name=parts[0]
        if name=="LWBEGIN":
            count,start,passes=map(int,parts[1:])
            check(passes==40 and start==cursor and count==min(width,n-36-cursor), "window")
            window={"W":count,"offset":start,"layers":{},"dma":[]}
            result.append(window)
        elif name=="WSTAT":
            il,*v=map(int,parts[1:])
            check(il not in window["layers"] and v[1]==count and v[0]==(count+31)//32 and v[2]>0,"coverage")
            check(v[5]*3342336==v[7],"transfer bytes")
            window["layers"][il]=v
        elif name=="WBANK":
            window["bank"]=list(map(int,parts[1:]))
        elif name=="WDMA":
            window["dma"].append(list(map(float,parts[1:])))
        elif name=="WRESET":
            window["reset_us"]=int(parts[1])
        elif name=="WPASS":
            check(parts[1]=="40" and parts[3]=="1","passes")
            window["residual_us"]=int(parts[2])
        elif name=="LWEND":
            check(int(parts[1])==count and len(window["layers"])==28 and "residual_us" in window,"incomplete")
            check(len(window["dma"])==(28 if faces else 0) and (not faces or "reset_us" in window),"stage")
            cursor+=count
    check(cursor==n-36,"tail")
    return result

def payload(n,kind):
    if kind=="fixed" and n<=8192:
        ids=p.m.f.fixture(n)
        expected={r["input_sha256"] for r in saved["speed"] if r["n"]==n}
        check(expected=={p.data.token_hash(ids)},"input")
    else:
        src=H.parents[1]/"src"
        files=[H/"LW.md",src/"llama-memory-hybrid-idx.cpp",H/"MTP-FS.md",src/"llama-model.cpp",H/"SHORTCUT-CD.md",src/"llama-graph.cpp",src/"llama-context.cpp"]
        chunks=[f.read_text() for f in files]
        text="\n".join(chunk[i:i+1600] for i in range(0,max(map(len,chunks)),1600) for chunk in chunks if i<len(chunk))
        ids=p.client.fetch("/tokenize",dict(content=text,add_special=True,parse_special=False))["tokens"][:n]
    check(len(ids)==n,"length")
    return ids

def speed(proc,n,k,ids,kind):
    scope=dict(vars(p.m),cd_input=lambda *_:ids)
    source=inspect.getsource(p.m.speed)
    source=replace(source,"k = 256 if n == 512 else 512",f"k = {k}\n    first64=None")
    source=replace(source,"                boundary =",'''                if first64 is None and num>=64 and "timings" in e:
                    first64=(num,e["timings"]["predicted_ms"])
                boundary =''')
    source=replace(source,"if len(windows) >= 2 and max(windows[-2:]) < 30 and num < k:", "if False:")
    source=replace(source,"        depth=depth,\n", "        first64=first64,depth=depth,\n")
    exec(source,scope)
    return scope["speed"](proc,1,n,kind)

def launch(tag,lib,width,env):
    s=inspect.getsource(p.server)
    s=replace(s,'source.replace("--port 8080", f"--port {port}")',
        f'source.replace("--port 8080", f"--port {{port}}").replace("-b 256 ", "-b {width} ")')
    scope=dict(vars(p))
    exec(s,scope)
    return scope["server"](tag,lib,env)

def run(mode,width,n=256,rep=0,kind="fixed",quality=False):
    check(mode in ("F","G","B","D") and width in (256,1024,2048,4096,8192),"unsupported mode")
    check(n in (256,512,1024,2048,4096,8192,32768,100000),"unsupported N")
    faces={"G":0,"F":0,"B":1,"D":2}[mode]
    lib=(W/"sweep").resolve()
    env={"NANO_LW":"1"}
    if mode!="F":env["NANO_LW_GPU"]="1"
    if faces:env["LW_FACES"]=str(faces)
    if quality:
        env.update(LW_CHECK="1",LD_PRELOAD=str(W/"tf.so"),MTP_DIR=str(W))
    k=128 if quality else (512 if n in (2048,8192) else 256)
    tag=f"q{mode}{width}" if quality else f"v{mode}{width}-{kind}-{n}-{rep}"
    path=W/(tag+".json")
    p.verify_environment()
    key=p.data.digest([tag,k,env,p.data.SAMPLING,*[sha(x) for x in (
        lib/"libllama.so.1",lib/"libllama-server-impl.so",W/"tf.so",W/"hashes",W/"prior/tf-S-256.ids",
        *[H/x for x in ["client.py","pp250.py","mtp_measure.py","fiddler.py","mtp_fs.py","LW.json"]])],
        *[inspect.getsource(f) for f in (speed,launch,payload,run,trace)]])
    if path.exists():
        row=read(path)
        check(row["key"]==key and row["valid"],"stale")
        return row
    if not quality:
        check(run(mode,width,quality=True)["valid"],"sanity")
    log=W/(tag+".log")
    if log.exists():log.rename(W/f"{tag}.{time.time_ns()}.log")
    p.state.update(stage=tag,mode=mode,width=width,n=n,k=k)
    with launch(tag,lib,width,env) as proc:
        args=read(W/(tag+".args.json"))
        for x in ("libllama.so.1","libllama-server-impl.so"):
            check(str(lib/x) in args["libs"],"library")
        ids=payload(n,kind)
        row=dict(key=key,mode=mode,width=width,n=n,k=k,kind=kind,rep=rep,tag=tag,quality=quality,formal=False)
        if quality:
            fixed=list(map(int,(W/"prior/tf-S-256.ids").read_text().split()))
            fs.diagnostic(ids,k,"tf",tag,fixed)
            ref="qG256" if mode!="F" else "qF256"
            row["delta"]=p.compare(ref,tag,k)
            row["logits"]=sha(W/(tag+".bin"))
            row["input_sha256"]=p.data.token_hash(ids)
        else:
            p.client.fetch("/completion",dict(prompt=ids[32:96],n_predict=8,cache_prompt=False,**p.data.SAMPLING))
            p.state.update(stage=tag+" speed")
            row.update(speed(proc,n,k,ids,kind))
            check(row["timings"]["draft_n"]<=row["cycles"],"MTP")
        text=log.read_text()
        check(not any(x in text.lower() for x in ("cuda error","out of memory","ggml_assert","failed to allocate","nan detected")),"backend")
        row["windows_lw"]=trace(text,n,width,faces)
        row["valid"]=True
        p.save(path,row)
        print(tag,row.get("prefill"),row.get("decode"),row.get("ttft"),row.get("delta"),flush=True)
        return row


def aggregate(root):
    import csv
    import statistics as stats
    def write(name,rows):
        keys=list(dict.fromkeys(k for row in rows for k in row))
        with (root/name).open("w") as f:
            w=csv.DictWriter(f,fieldnames=keys,lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    checkpoints=[]
    points=[]
    layers=[]
    def common(r):
        t=r["timings"]
        x=r.get("first64")
        return dict(n=r["n"],kind=r["kind"],k=r["k"],cache=t["cache_n"],sha=r["input_sha256"],
            pp=r["prefill"],decode=r["decode"],pp_ms=t["prompt_per_token_ms"],decode_ms=t["predicted_per_token_ms"],
            pp_s=t["prompt_ms"]/1000,decode_s=t["predicted_ms"]/1000,ttft=r["ttft"],e2e=r["e2e"],
            draft=t["draft_n"],accepted=t["draft_n_accepted"],rate=r["rate"],confirmed=r["mean"],
            first_ids=x[0] if x else None,first_tps=(x[0]-1)*1000/x[1] if x else None,
            tg_cpu=r["tg"]["cpu_pct"],tg_gpu=r["tg"]["gpu_pct"],tg_vram=r["tg"]["vram_peak_mib"],tg_rss=r["tg"]["rss_peak_mib"],
            tg_rx=r["tg"]["rx"]["mib_token"],tg_tx=r["tg"]["tx"]["mib_token"],
            cpu=r["pp"]["cpu_pct"],gpu=r["pp"]["gpu_pct"],rss=r["pp"]["rss_peak_mib"],
            vram=r["pp"]["vram_peak_mib"],swap=r["swap_mib"][1],rx=r["pp"]["rx"]["mib_token"],
            tx=r["pp"]["tx"]["mib_token"],gap_ms=t["prompt_per_token_ms"]-4)
    for r in saved["speed"]:
        points.append(dict(config="S",source=r["origin"],**common(r)))
    for path in sorted(root.glob("v*-*.json")):
        if ".args." in path.name:continue
        r=read(path)
        check(r["valid"] and r["timings"]["cache_n"]==0 and r["timings"]["prompt_n"]==r["n"]
              and r["timings"]["predicted_n"]==r["k"] and r["timings"]["draft_n"]>0,"invalid sample")
        windows=r["windows_lw"]
        tag=r["tag"]
        if r["kind"]=="fixed" and r["n"]<=8192:
            check({(r["input_sha256"],r["k"])}=={(b["input_sha256"],b["k"]) for b in saved["speed"] if b["n"]==r["n"]},"S mismatch")
        if r["n"]>=32768:
            import re
            text=(root/(tag+".log")).read_text().rsplit("LWREQUEST ",1)[1]
            prev=0
            elapsed=0
            for pos,seconds in re.findall(r"prompt processing, n_tokens =\s*(\d+).*?t =\s*([0-9.]+) s",text):
                count=int(pos)
                end=float(seconds)
                if count<=prev or end<=elapsed:continue
                checkpoints.append(dict(tag=tag,through=count,seconds=end,interval=count-prev,
                    interval_s=round(end-elapsed,3),approx_tps=(count-prev)/(end-elapsed)))
                prev=count
                elapsed=end
        counts=[w["W"] for w in windows]
        staged=r["mode"] in ("B","D")
        for w in windows:
            dma={int(v[0]):v[1:] for v in w["dma"]}
            for il,v in w["layers"].items():
                calls,tokens,pairs,hits,cpu,fills,repeat,b=v
                d=dma.get(int(il))
                layers.append(dict(tag=tag,offset=w["offset"],W=w["W"],layer=il,calls=calls,tokens=tokens,pairs=pairs,hits=hits,cpu=cpu,fills=fills,repeat=repeat,bytes=b,
                    face=d[0] if d else None,dma_ms=d[1] if d else None,wait_us=d[2] if d else None,elapsed_us=d[3] if d else None))
        ls=layers[-len(windows)*28:]
        total=lambda key:sum(x[key] or 0 for x in ls)
        n=r["n"]
        expert=total("bytes")
        residual=39*2*sum(counts)*3072*3*4
        dma=total("dma_ms")
        wait=total("wait_us")/1000
        points.append(dict(config=r["mode"]+str(r["width"]),source=tag,**common(r),
           coverage=sum(counts)/n,W=" ".join(map(str,counts)),windows=len(counts),tail="32 4",passes=40*len(counts),
           repeat=total("repeat"),expert_mib_id=expert/(2**20*n),hc_mib_id=residual/(2**20*n),
           dma_min_ms=expert/13.9e6,expert_limit_tps=13.9e9*n/expert if expert else None,
           host_residual_ms=sum(w["residual_us"] for w in windows)/1000,
           hit=None if staged else total("hits")/(total("hits")+total("cpu")+total("fills")),
           dma_ms=dma if staged else None,wait_ms=wait if staged else None,
           hidden_est=max(0,1-wait/dma) if dma else None,
           reset_ms=sum(w.get("reset_us",0) for w in windows)/1000 if staged else None))
    write("SWEEP.csv",points)
    if checkpoints:write("SWEEP-progress.csv",checkpoints)
    write("SWEEP-layers.csv",layers)
    groups={}
    for row in points:groups.setdefault((row["config"],row["kind"],row["n"]),[]).append(row)
    medians=[]
    for (config,kind,n),rows in sorted(groups.items()):
        medians.append(dict(config=config,kind=kind,n=n,count=len(rows),lo=min(r["pp"] for r in rows),hi=max(r["pp"] for r in rows),
            **{x:stats.median(r[x] for r in rows) for x in ("pp","decode","ttft","e2e","pp_ms","gap_ms","rate","vram")}))
    write("SWEEP-medians.csv",medians)
    p.save(root/"SWEEP.json",dict(status="exploratory_only",prior_fail=saved["quality"],medians=medians,points=points))

    charts(root,medians,points)

def charts(root,medians,points):
    from statistics import median
    def plot(file,title,left,right,panels):
        svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="440" viewBox="0 0 1120 440">',
            '<rect width="1120" height="440" fill="#f8fafc"/><g font-family="sans-serif" fill="#16324d" font-size="14">']
        def label(x,y,value,size=14,anchor="start",color="#16324d"):
            svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}">{value}</text>')
        label(32,39,title,22)
        for j,(names,series,limit,step) in enumerate(panels):
            start=78+j*545
            label(start,80,[left,right][j],17)
            for i,name in enumerate(names):
                label(start+i*445/(len(names)-1),384,name,12,"middle")
            for v in range(0,limit+1,step):
                y=354-v/limit*224
                label(start-12,y+4,v,12,"end")
                svg.append(f'<path d="M{start} {y}h445" stroke="#cad6e2"/>')
            for i,(name,color,values) in enumerate(series):
                label(start+i*144,110,name,13,"start",color)
                xy=[(start+u*445/(len(names)-1),354-v/limit*224) for u,v in enumerate(values) if v is not None]
                coords=" ".join(f"{x:.1f},{y:.1f}" for x,y in xy)
                svg.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="3" fill="none"/>')
                for x,y in xy:svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        label(32,422,"Cold  •  FSM1  •  MXFP4  •  MTP-1  •  LW は品質 FAIL の探索値  •  各点は保存試行の中央値",13)
        (root/file).write_text("\n".join(svg+["</g></svg>"])+"\n")
    fixed={(r["config"],r["n"]):r for r in medians if r["kind"]=="fixed"}
    ns=[256,512,1024,2048,4096,8192]
    configs=[("S","#526277"),("G256","#007e79"),("F256","#b94a37")]
    plot("SWEEP.svg","入力長と処理時間","Prefill  (tok/s)","TTFT  (s)",
         [(ns,[(c,color,[fixed[c,n][key] for n in ns]) for c,color in configs],limit,20)
          for key,limit in [("pp",120),("ttft",120)]])
    upper=[8192,32768,100000]
    if all(("B8192",n) in fixed for n in upper):
        short=[256,512]
        compare=[("S","#526277"),("G256","#007e79"),("B8192","#b94a37")]
        if all((c,n) in fixed for c,_ in compare for n in short):
            plot("SWEEP-range.svg","単面転用の短文負担と長文性能  •  Prefill  (tok/s)",
                 "固定入力  •  対照との比較","単面  •  8K固定、上位は混在資料",
                 [(short,[(c,color,[fixed[c,n]["pp"] for n in short]) for c,color in compare],150,30),
                  (upper,[("B8192","#b94a37",[fixed["B8192",n]["pp"] for n in upper]),
                          ("目標","#718096",[250]*3)],300,50)])
    cases=[c for c in ["G256","G1024","G2048","G4096","G8192","B8192","D8192"] if (c,8192) in fixed]
    for c,n in fixed:
        if n==8192 and c[0] in "BD" and c not in cases:cases.append(c)
    if len(cases)<2:return
    def vals(k):
        return [median(r[k] for r in points if r["config"]==c and r["n"]==8192 and r["kind"]=="fixed") for c in cases]
    plot("SWEEP-transfer.svg","8192 入力  •  W 上限とキャッシュ転用","Prefill  (tok/s)","LW 内の Expert 転送量  (MiB/入力)",
         [(cases,[("GPU → 単面 → 2面","#007e79",vals("pp"))],max(300,50*(int(max(vals("pp"))/50)+1)),50),
          (cases,[("補充・全層 DMA","#aa5626",vals("expert_mib_id"))],150,30)])

def publish():
    stage=p.state.get("stage","")
    info=dict(p.state,elapsed=round(time.time()-p.start),time=time.time(),
        completed=sum(1 for x in W.glob("v*.json") if ".args." not in x.name),
        gpu=p.out("nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader"),
        available_mib=int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])//1024,swap=p.m.swap())
    log=W/(stage.split()[0]+".log")
    if log.is_file():
        lines=log.read_text(errors="replace").splitlines()
        info["last"]=next((x for x in reversed(lines) if x.startswith(("LWBEGIN","LWEND","WDMA")) or "prompt processing," in x),"")
    p.save(W/"progress.json",info)
    (W/"progress.md").write_text("# LW exploration\n\n"+str(info))
    with (W/"timeline.jsonl").open("a") as f:print(json.dumps(info),file=f)

def recovery(mode,width):
    faces={"B":1,"D":2}[mode]
    sanity=run(mode,width,quality=True)
    tag=f"restore{mode}{width}"
    key=p.data.digest([sanity["key"],inspect.getsource(recovery)])
    path=W/(tag+".json")
    if path.exists():
        check(read(path)["key"]==key and read(path)["valid"],"stale recovery")
        return
    log=W/(tag+".log")
    if log.exists():log.rename(W/f"{tag}.{time.time_ns()}.log")
    env=dict(NANO_LW="1",NANO_LW_GPU="1",LW_FACES=str(faces),LW_CHECK="1")
    with launch(tag,(W/"sweep").resolve(),width,env) as proc:
        ids=payload(256,"fixed")
        def req(seq,k=32,reuse=False,**kw):
            return dict(p.data.SAMPLING,prompt=seq,n_predict=k,cache_prompt=reuse,id_slot=0,return_tokens=True,**kw)
        with p.client.request("/completion",req(ids,512,stream=True,return_progress=True)) as response:
            for _,e in p.client.events(response):
                if "prompt_progress" in e or e.get("tokens"):break
            deadline=time.time()+30
            while "LWBEGIN" not in log.read_text() and time.time()<deadline:time.sleep(.05)
            closed_inside="LWBEGIN" in log.read_text() and "LWEND" not in log.read_text()
        def get(seq,reuse=False):
            row=p.client.fetch("/completion",req(seq,reuse=reuse))
            t=row["timings"]
            check(not row["truncated"] and t["prompt_n"]+t["cache_n"]==len(seq) and
                  t["predicted_n"]==32 and t["draft_n"]>0 and (reuse or not t["cache_n"]),"state")
            return dict(t=t,sha=p.data.token_hash(row["tokens"]))
        a=get(ids)
        warm=get(ids+payload(512,"fixed")[-128:],True)
        b=get(ids[32:96])
        c=get(ids)
        data=log.read_text()
        resets=data.count("WRESET ")
        check(resets==data.count("WBANK ")==data.count("LWBEGIN ") and resets>=3 and "truncated = 1" not in data,"reset")
        trace(data,256,width,faces)
        result=dict(valid=True,key=key,resets=resets,closed_inside=closed_inside,first=a,warm=warm,short=b,last=c)
        print(result,flush=True)
        p.save(path,result)

def refill(mode):
    width=8192
    faces={"G":0,"B":1,"D":2}[mode]
    ref=run(mode,width,width)
    tag=f"refill{mode}"
    key=p.data.digest([ref["key"],inspect.getsource(refill)])
    path=W/(tag+".json")
    if path.exists():
        check(read(path)["key"]==key and read(path)["valid"],"stale refill")
        return
    log=W/(tag+".log")
    if log.exists():log.rename(W/f"{tag}.{time.time_ns()}.log")
    env=dict(NANO_LW="1",NANO_LW_GPU="1",LW_FACES=str(faces),LD_PRELOAD=str(W/"tf.so"),
             MTP_DIR=str(W),NANO_MOE_HOST_PROFILE="1")
    p.state.update(mode=mode,n=width,width=width,k=64)
    with launch(tag,(W/"sweep").resolve(),width,env) as proc:
        ids=payload(width,"fixed")
        p.client.fetch("/completion",dict(prompt=ids[32:96],n_predict=8,cache_prompt=False,**p.data.SAMPLING))
        fs.diagnostic(ids,64,"trace",tag)
        data=log.read_text()
        trace(data,width,width,faces)
        tail=data.rsplit("LWEND 8156",1)[1].split("MTPTRACE start")[0]
        rows=[list(map(int,x.split("NANO_MOE_HOST ")[1].split())) for x in tail.splitlines() if "NANO_MOE_HOST " in x]
        counts=[list(map(int,x.split()[1:])) for x in data.splitlines() if x.startswith("MTP_COUNT ")]
        check(len(counts)==2 and counts[0][0]==0 and counts[1][0]==63,"counters")
        diff=[b-a for a,b in zip(*counts)][1:]
        result=dict(key=key,valid=True,mode=mode,initial64=diff,counts=counts,tail_host=rows)
        print(tag,len(rows),diff,flush=True)
        p.save(path,result)

def tailcheck(mode):
    width=8192
    faces={"G":0,"B":1,"D":2}[mode]
    ref=run(mode,width,width)
    tag=f"tailcheck{mode}"
    key=p.data.digest([ref["key"],inspect.getsource(tailcheck)])
    path=W/(tag+".json")
    if path.exists():
        check(read(path)["key"]==key and read(path)["valid"],"stale tailcheck")
        return
    log=W/(tag+".log")
    if log.exists():log.rename(W/f"{tag}.{time.time_ns()}.log")
    env=dict(NANO_LW="1",NANO_LW_GPU="1",LW_FACES=str(faces),LD_PRELOAD=str(W/"tf.so"),
             MTP_DIR=str(W),NANO_LW_TRACE="1")
    p.state.update(mode=mode,n=width,width=width,k=8)
    with launch(tag,(W/"sweep").resolve(),width,env) as proc:
        ids=payload(width,"fixed")
        fs.diagnostic(ids[32:96],8,"trace",tag+"-warm")
        fs.diagnostic(ids,8,"trace",tag)
        data=log.read_text()
        trace(data,width,width,faces)
        tail=data.rsplit("LWEND 8156",1)[1].split("MTPTRACE start")[0]
        rows=[list(map(int,x.split()[1:])) for x in tail.splitlines() if x.startswith("LWEX ")]
        counts=[list(map(int,x.split()[1:])) for x in data.splitlines() if x.startswith("MTP_COUNT ")]
        check([v[0] for v in counts]==[0,7,0,7],"tail counters")
        diff=[b-a for a,b in zip(counts[1][1:],counts[2][1:])]
        check(len(rows)==28 and all(v[1]==32 and v[3]*3342336==v[5] for v in rows),"tail host")
        result=dict(key=key,valid=True,mode=mode,small_delta=diff,counts=counts,tail32=rows)
        print(tag,len(rows),diff,flush=True)
        p.save(path,result)

def audit(root):
    import hashlib
    def digest(x):
        return hashlib.sha256(x.read_bytes()).hexdigest()
    libs=read(root/"vG256-fixed-256-0.args.json")
    pairs={name:h for h,name in (line.split(maxsplit=1) for line in (root/"hashes").read_text().splitlines())}
    variants={}
    for path in sorted(root.glob("v*.args.json")):
        a=read(path)
        check(a["libs"]==libs["libs"],"libraries")
        argv=a["argv"]
        check(argv[argv.index("--spec-draft-n-max")+1]=="1" and argv[argv.index("-ub")+1]=="32","runtime")
        argv[argv.index("--cache-disk")+1]="<private>"
        a["env"]["NANO_PROMPT_CACHE_DIR"]="<private>"
        key=path.name.split("-")[0]
        check(variants.setdefault(key,a)==a,"variant")
    build=read(root/"sweep/manifest.json")
    info=dict(stable=pairs,build=build["identity"],inputs=build["inputs"],
              prior_server=read(root/"candidate/server.json")["sha256"] if (root/"candidate/server.json").is_file() else None,
              prior_library=read(root/"candidate/manifest.json")["library"] if (root/"candidate/manifest.json").is_file() else None,
              baseline_args=variants["vG256"],variants={k:{"batch":v["argv"][v["argv"].index("-b")+1],
              "gpu":v["env"].get("NANO_LW_GPU"),"faces":v["env"].get("LW_FACES")} for k,v in variants.items()},
              files={x.name:digest(x) for x in [H/n for n in ("lw.patch","lw-server.patch","lws.patch","lws.h","lws-cuda.h","lws-stage.inc","lws.py","LW.json","mtp_hook.cpp")]+[root/"prior/tf-S-256.ids"]})
    info["diagnostic_id_sha256"]={x.name:digest(x) for x in sorted(root.glob("refill*.ids"))}
    info["inputs_runtime"]={str(x.relative_to(H.parents[1])):digest(x) for x in [
        H/n for n in ("client.py","pp250.py","mtp_measure.py","fiddler.py","mtp_fs.py","data.py",
                      "LW.md","MTP-FS.md","SHORTCUT-CD.md")]+[H.parents[1]/"src"/n for n in
                      ("llama-memory-hybrid-idx.cpp","llama-model.cpp","llama-graph.cpp","llama-context.cpp")]}
    p.save(root/"SWEEP-build.json",info)
    q={}
    for path in sorted(root.glob("q*.json")):
        if ".args." in path.name:continue
        r=read(path)
        q[path.stem]={k:r[k] for k in ("input_sha256","logits","delta","formal","key")}
        q[path.stem]["reference"]="qF256" if r["mode"]=="F" else "qG256"
    diag={x.stem:read(x) for pattern in ("restore*.json","refill*.json","tailcheck*.json") for x in root.glob(pattern) if ".args." not in x.name}
    p.save(root/"SWEEP-checks.json",dict(quality=q,diagnostics=diag))

def main(cmd):
    if cmd=="build":
        p.free()
        build()
        if not (W/"environment.json").exists():p.fingerprint()
        return
    check((W/"hashes").read_text()==(W/"prior/hashes").read_text(),"hash drift")
    if cmd=="aggregate":
        p.verify_environment()
        checked=set()
        for x in sorted(W.glob("v*-*.json")):
            if ".args." in x.name:continue
            row=read(x)
            check(row["valid"] and row["tag"]==x.stem and
                  x.stem=="v{mode}{width}-{kind}-{n}-{rep}".format(**row),"filename")
            q=W/f'q{row["mode"]}{row["width"]}.json'
            check(q.is_file(),"missing diagnostic")
            if q not in checked:
                run(row["mode"],row["width"],quality=True)
                checked.add(q)
            run(row["mode"],row["width"],row["n"],row["rep"],row["kind"])
        aggregate(W)
        audit(W)
    elif cmd=="short":
        # Locate only a change of ordering against the measured L0 GPU control.
        # A new server is used per sample. Never dispatch a stable measurement.
        prev=None
        for n in (256,512,1024,2048,4096,8192):
            control=run("G",256,n)
            candidate=run("B",8192,n)
            ahead=candidate["prefill"]>=control["prefill"]
            if prev is not None and prev[1]!=ahead:
                for i in (1,2):
                    for length in (prev[0],n):
                        for mode,width in [("G",256),("B",8192)][::1 if i==1 else -1]:
                            run(mode,width,length,i)
                break
            if n==512 and ahead and prev is not None and prev[1]:
                break
            prev=n,ahead
    elif cmd=="repeats":
        for rep in (1,2):
            for mode,width in [("D",8192),("B",8192),("G",256),("G",8192)][::1 if rep==1 else -1]:
                run(mode,width,8192,rep)
        for mode in "GBD":run(mode,8192,8192,0,"mixed")
    elif cmd=="upper":
        mode=sys.argv[2]
        n=int(sys.argv[3])
        check(n in (32768,100000) and mode in "BD","upper")
        import statistics
        previous=8192 if n==32768 else 32768
        samples=[run(mode,8192,previous,i) for i in range(3)]
        check(all(r["valid"] for r in samples) and statistics.median(r["prefill"] for r in samples)>96.70,"no evidence")
        for rep in range(3):run(mode,8192,n,rep)
    elif cmd=="widths":
        for width in (1024,2048,4096,8192):
            run("G",width,8192)
    elif cmd=="base":
        for mode in "GF":run(mode,256,quality=True)
        for n in (256,512,1024,2048,4096,8192):
            for mode in "GF":run(mode,256,n)
    elif cmd=="tailcheck":
        for mode in sys.argv[2]:tailcheck(mode)
    elif cmd=="refill":
        refill(sys.argv[2])
    elif cmd=="recovery":
        recovery(sys.argv[2],int(sys.argv[3]))
    elif cmd=="probe":
        run(sys.argv[2],int(sys.argv[3]),quality=True)
    elif cmd=="point":
        run(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6])
    else:raise ValueError(cmd)

if __name__=="__main__":
    stop=threading.Event()
    def monitor():
        while not stop.wait(5):publish()
    p.state.update(stage=sys.argv[1])
    worker=threading.Thread(target=monitor,daemon=True)
    worker.start()
    try:
        publish()
        main(sys.argv[1])
        p.state.update(stage=sys.argv[1]+" complete")
    except BaseException:
        p.state.update(stage=p.state["stage"]+" failed")
        raise
    finally:
        stop.set()
        worker.join()
        publish()
