"""Independent Fiddler C/D screen. Run in a detached a6a50a8c2 tree on Linux."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import client
import data
import fiddler as f
import policy
from data import require
from fiddler_build import HERE, ROOT, SRC

F = ROOT/"profiles/F"
OLD = json.loads((HERE/"FIDDLER.json").read_text())
PORT = 19287


def mixed():
    def encode(s, bos=False):
        return client.fetch("/tokenize",dict(content=s,add_special=bos,parse_special=False))["tokens"]
    jp = (HERE/"PREFILL100.md").read_text()+ (HERE/"FIDDLER.md").read_text()
    cpp = (HERE.parents[1]/"src/models/nemochonk.cpp").read_text()
    text = "".join(jp[i:i+420]+"\n"+cpp[2*i:2*i+840]+"\n" for i in range(0,max(len(jp),len(cpp)//2),420))
    tail = encode("\n処理順と性能上の制約を日本語で解説し、確認手順を提案してください。")
    ids = encode(text,True)[:8192-len(tail)]+tail
    require(len(ids)==8192,"mixed")
    return ids


def setup(root):
    policy.SETTINGS["port"] = PORT
    policy.SETTINGS["cutoff"]["window"] = 64
    client.telemetry = f.telemetry
    os.environ.pop("CD_SPARSE",None)
    for key in list(os.environ):
        if key.startswith(("NANO_","GGML_","LLAMA_ARG_")) or key=="LD_PRELOAD":
            del os.environ[key]
    for name,h in OLD["environment"]["hashes"].items():
        if name.endswith(".cpp"):
            continue
        require(data.file_hash(F/name)==h,name)
    require((F/"table").read_text().split()==["768","4096","1"*5+"0"*27],"mask")
    hook = (HERE/"sampler.cpp").read_text().replace("step==32 || step==480","step==0 || step+1==count")
    (root/"sampler.inc").write_text(hook)
    subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC","-I"+str(HERE),"-I"+str(SRC/"include"),
                    "-I"+str(SRC/"ggml/include"),"-x","c++",root/"sampler.inc","-ldl","-o",root/"hook.so"],check=True)


def trial(root,v,n,kind,mode):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        cfg = f.config(folder,F,"C",F,str(F),False)
        cfg.update(hook=str(root/"hook.so"),server=str(F/"llama-server"),expected=[str(F/x) for x in OLD["environment"]["hashes"] if x.endswith(".1")])
        if v=="D":
            cfg["features"]["NANO_PREFILL_SHORTCUT"]="1"
        if mode=="count":
            cfg["features"].update(NANO_FID_PROFILE="1",NANO_BALANCE_TIMING="1")
            if n==2048:
                cfg["features"]["NANO_MOE_HOST_PROFILE"]="1"
                cfg["args"]+=["-lv","4"]
        if mode in ("trace","check","sparse"):
            import cd_trace
            cd_trace.setup(cfg,root,mode)
        log = folder/"server.log"
        def execute(control):
            ids = mixed() if kind=="mixed" else f.fixture(n)
            h = data.token_hash(ids)
            if kind=="fixed":
                require(h==next(r["input_sha256"] for r in OLD["runs"] if r["n"]==n),"input")
            client.complete(ids[32:96],8,control=control)
            offset = log.stat().st_size
            if mode=="tf":
                dest = root/("tf"+v)
                dest.mkdir()
                row = client.quality(ids,json.loads((root/"targets").read_text()),control,dest,262144,1)
                require(row["cached"]==0,"TF cache")
                return dict(input_sha256=h)
            if mode in ("trace","check","sparse"):
                (control/"arm").touch()
            k = 8 if mode=="check" else (128 if n!=8192 else 512)
            start = time.monotonic()
            row,tokens = client.complete(ids,k,control=control,stop=True)
            end = time.monotonic()
            require(row["cached"]==0 and max(tokens)<262144 and (mode=="check" or len(set(tokens))>=4),"invalid run")
            samples = list(map(json.loads,(folder/"telemetry.jsonl").read_text().splitlines()))
            boundary = start+row["ttft"]
            out = {key:row[key] for key in ("prefill","decode","prefill_s","decode_s","ttft","e2e","cached","output_sha256")}
            out.update(variant=v,n=n,k=k,kind=kind,input_sha256=h,unique_8gram=len(set(zip(*(ids[i:] for i in range(8)))))/(n-7),
                       pp=f.resources(samples,start,boundary,n),tg=f.resources(samples,boundary,end,k-1),
                       prefill_ms_token=1000/row["prefill"],decode_ms_token=1000/row["decode"])
            if mode in ("count","sparse"):
                if n==2048:
                    (root/("plan"+v)).write_text("\n".join(x for x in log.read_bytes()[offset:].decode(errors="replace").splitlines() if "NANO_MOE_HOST " in x))
                out["profile"]=f.profile(log.read_bytes()[offset:].decode(errors="replace"),"C",n,k,splits_required=False)
            if mode in ("trace","check","sparse"):
                cd_trace.collect(root,control,v,mode,log,offset)
            if mode=="speed" and v=="C" and n==8192 and kind=="fixed" and not (root/"targets").exists():
                data.write(root/"targets",tokens[:256])
            return out
        try:
            return client.isolated(cfg,folder,execute)
        except Exception:
            if log.exists():
                print(log.read_text(errors="replace")[-1100:])
            raise


def screen(root,phase):
    setup(root)
    runs=[]
    def run(v,n,i=0,kind="fixed",mode="speed"):
        file=root/f"{mode}-{kind}-{n}-{i}-{v}.json"
        if not file.exists():
            print("start",file.name,time.ctime())
            try:
                row=trial(root,v,n,kind,mode)
            except client.SlowDecode as exc:
                data.write(root/"STOP",exc.windows)
                raise
            data.write(file,row)
        r=json.loads(file.read_text())
        require(all(x["input_sha256"]==r["input_sha256"] for x in runs if x["kind"]==kind and x["n"]==n),"IDs")
        runs.append(r)
        print(file.name,r["prefill"],r["decode"])
        if mode=="check":
            return  # The tensor callback synchronizes every split.
        same=[x for x in runs if x["variant"]==v]
        if any(len(g)>=2 and max(x["decode"] for x in g[-2:])<30 for g in (runs,same)):
            data.write(root/"STOP","slow")
            raise RuntimeError("slow")
    if phase in ("trace","check","sparse"):
        for v in "CD":
            run(v,512 if phase=="trace" else 8192,mode=phase)
        return
    for v in "CD":
        run(v,512)
    for i,order in enumerate(["DC","CD","DC"]):
        for v in order:
            run(v,2048,i)
    values=[[r["prefill"] for r in runs if r["n"]==2048 and r["variant"]==v] for v in "CD"]
    ratio=statistics.median(values[1])/statistics.median(values[0])
    bad=ratio<.97 and max(values[1])<min(values[0])
    if phase=="short":
        return
    for v in "CD":
        run(v,512,mode="trace")
    for v in "CD":
        run(v,512,mode="count")
    if bad:
        print("2048 regression")
        return
    if phase=="diagnose":
        return
    for i,order in enumerate(["CD","DC","CD"]):
        for v in order:
            run(v,8192,i)
        if i==0 and ratio<=1.03 and runs[-1]["prefill"]<.97*runs[-2]["prefill"]:
            print("8192 regression")
            return
    for v in "DC":
        run(v,8192,kind="mixed")
    for n,kind in [(2048,"fixed"),(8192,"fixed"),(8192,"mixed")]:
        for v in "CD":
            run(v,n,kind=kind,mode="sparse" if n==8192 and kind=="fixed" else "count")
    for v in "CD":
        run(v,8192,mode="check")
    if not (root/"quality.json").exists():
        for v in "CD":
            dest=root/("tf"+v)
            if not (dest/"manifest.json").exists():
                trial(root,v,8192,"fixed","tf")
            require(len(list(dest.glob("row-*.f32")))==256,"incomplete TF")
        data.write(root/"quality.json",f.compare(root/"tfC",root/"tfD"))
        for v in "CD":
            shutil.rmtree(root/("tf"+v))


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    root.mkdir(mode=0o700,exist_ok=True)
    with (root/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not (root/"STOP").exists(),"stopped")
        phase=sys.argv[2] if len(sys.argv)>2 else "all"
        require(phase in ("all","short","diagnose","trace","check","sparse"),"unknown phase")
        screen(root,phase)
        if phase=="all" and (root/"quality.json").exists():
            subprocess.run([sys.executable,HERE/"cd_analysis.py",root],check=True)
