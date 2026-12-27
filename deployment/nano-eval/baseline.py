"""Run from a private directory with the archived input and verified Linux binaries."""
import argparse
import json
import math
from pathlib import Path
import runpy
import fcntl

import client
import data

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] if (HERE.parents[2]/"logs").exists() else HERE.parents[3]
ARCHIVE = ROOT/"logs/decode40-kzzZ2PXB"
HISTORY = ROOT/"logs/moe-screen-dec27"
BASE = ROOT/"fast-runtime/bin"
LIBS = {"A": [], "B": ["overlap-libs","trial2"], "C": ["overlap-libs","trial2"],
        "D": ["overlap-mask","overlap-libs","overlap-score"]}
METRIC = runpy.run_path(str(HERE.parent/"design-study/evidence/tf-metrics.py.txt"))

def config(profile, folder):
    args = json.loads((ARCHIVE/"ref/config.json").read_text())["command"]
    server = args.pop(0)
    for flag in ("--host","--port","-np","-c","--slot-save-path"):
        i = args.index(flag)
        del args[i:i+2]
    small = profile in ("A","B","B16")
    for flag,value in (("--cache-disk",folder/"disk"),("--moe-cache-mib",5120 if small else 6656),
                       ("-ub",32 if profile in ("A","B","C32") else 16)):
        args[args.index(flag)+1] = str(value)
    for name in ("disk","slots"):
        (folder/name).mkdir()
    paths = [HISTORY/p for p in LIBS[profile[0]]] + [BASE]
    expected = [str(next(path/name for path in paths if (path/name).exists()))
                for name in ("libllama.so.1","libggml-cpu.so.1","libggml-cuda.so.1")]
    features = {} if profile=="A" else dict(NANO_BALANCE_FIXED="1",NANO_SHORTCUT="shared",GGML_CPU_NANO_FUSE="1")
    return dict(server=server,args=args,slots=str(folder/"slots"),libraries=":".join(map(str,paths)),
                expected=expected,features=features,hook=str(folder.parent/"hook.so"))

def compare(ref, trial):
    result = METRIC["compare"](ref,trial)
    s = result["summary"]
    s["nll_delta"] = math.log(s["ppl_trial"]/s["ppl_ref"])
    s["pass"] = (s["kl_mean"]<=.001 and s["kl_p99"]<=.01 and s["top1_mean"]>=.99
                 and s["nll_delta"]<=.01 and not s["new_nonfinite"])
    s["first_change"] = next((r["step"] for r in result["rows"] if r["max_logit_abs"]),None)
    return s

def run(profile, mode, folder, n, count):
    cfg = config(profile,folder)
    data.write(folder/"config.json",cfg)
    def execute(control):
        vocab = client.fetch("/v1/models")["data"][0]["meta"]["n_vocab"]
        ids, _ = data.archive(ARCHIVE, n)
        if mode in ("quality","history"):
            lengths = ((256,128),(8192,512)) if n==8192 else ((n,512),)
            if mode=="history":
                lengths = tuple(reversed(lengths))
            for length,steps in lengths:
                prompt,_ = data.archive(ARCHIVE,length)
                fixed = data.archive(ARCHIVE,20000)[0][17623:17623+steps]
                dest = folder/str(length)
                dest.mkdir()
                result = client.quality(prompt,fixed,control,dest,vocab,1 if length==256 else 8)
                data.write(dest/"result.json",result)
            return dict(vocab=vocab)
        if mode=="content":
            inputs = folder.parent/"inputs"
            manifest = json.loads((inputs/"manifest.json").read_text())
            rows = {}
            for kind in ("code","jp","agent"):
                name = f"{kind}-{n}"
                case = json.loads((inputs/(name+".json")).read_text())
                data.require(data.digest(case)==manifest["files"][name],"changed input")
                rows[kind] = client.complete(case["prompt"],count)[0]
            return dict(rows=rows)
        if mode=="work":
            manifest = json.loads((folder.parent/"inputs/manifest.json").read_text())
            turns = json.loads((folder.parent/"inputs/work.json").read_text())
            data.require(data.digest(turns)==manifest["files"]["work"],"changed workload")
            return client.replay(turns,count,control)
        if mode=="inputs":
            model = Path(cfg["args"][cfg["args"].index("-m")+1])
            data.build(folder.parent/"inputs",ARCHIVE,lambda s,b:client.fetch("/tokenize",
                       dict(content=s,add_special=b,parse_special=False))["tokens"],data.file_hash(model))
            return dict(vocab=vocab)
        if mode=="warm":
            rows = []
            for added in (34,256,1024):
                prefix = ids[:-added]
                client.complete(prefix,1)
                rows.append(client.complete(ids,1,len(prefix))[0])
            return dict(rows=rows)
        if mode=="short":
            prefix = ids[:-34]
            client.complete(prefix,1)
            slot = Path(cfg["slots"])
            key = data.digest(cfg)
            client.snapshot(slot,prefix,key,True)
            rows = []
            for _ in range(3):
                restored = client.snapshot(slot,prefix,key,False)
                rows.append(dict(client.complete(ids,count,len(prefix))[0],**restored))
            return dict(rows=rows)
        if mode=="speed" and count==1:
            return client.complete(ids,1)[0]
        client.complete(data.archive(ARCHIVE,40)[0],128,control=control if mode=='hook' else None)
        return client.complete(ids,count,control=control if mode=="hook" else None)[0]
    result = client.isolated(cfg,folder,execute,hook=mode in ("hook","quality","history","work"))
    data.write(folder/"result.json",result)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("profile",choices=["A","B","C","D","B16","C32"])
    p.add_argument("mode",choices=["quality","speed","short","warm","inputs","work","hook","content","history"])
    p.add_argument("n",type=int)
    p.add_argument("count",type=int)
    p.add_argument("repeat",type=int)
    a = p.parse_args()
    folder = a.root/f"{a.profile}-{a.mode}-{a.n}-{a.count}-{a.repeat}"
    lock = (a.root/"baseline.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (folder/"result.json").exists():
        folder.mkdir()
        run(a.profile,a.mode,folder,a.n,a.count)
    if a.mode in ("quality","history") and a.repeat==2:
        for length in (256,8192) if a.n==8192 else (a.n,):
            for ref in (a.profile,"A"):
                dest = folder/f"{length}-{ref}.json"
                if not dest.exists():
                    other = a.root/f"{ref}-{a.mode}-{a.n}-{a.count}-1"
                    data.write(dest,compare(other/str(length),folder/str(length)))
    print(folder,flush=True)

if __name__=="__main__":
    main()
