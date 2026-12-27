#!/usr/bin/env python3
"""Nano evaluation runner. dry-run is the default; only --execute starts processes."""
import argparse
import fcntl
import hashlib
import time
import json
import os
import runpy
import subprocess
import tempfile
import traceback
from pathlib import Path

import client
import policy
from data import digest, require, write

HERE = Path(__file__).resolve().parent
TF = HERE.parent/"design-study/evidence/tf-metrics.py.txt"

def load(path):
    return json.loads(path.read_text())

def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def key_for(case,config,manifest,repeat,stop):
    physical = {k:v for k,v in case.items() if k not in ("target","metric")}
    return digest([physical,config,manifest,repeat,stop,
                   [file_hash(p) for p in sorted(HERE.glob("*.py"))]+[file_hash(TF)]])

def cached(root,key,run):
    path = root/key
    if path.exists():
        record = load(path/"result.json")
        require(record["key"]==key and digest(record["result"])==record["hash"],"corrupt result")
        return record["result"],path
    folder = Path(tempfile.mkdtemp(dir=root,prefix="attempt-"))
    try:
        result = run(folder)
        write(folder/"result.json",dict(key=key,result=result,hash=digest(result)))
        folder.rename(path)
        return result,path
    except BaseException:
        (folder/"failure.txt").write_text(traceback.format_exc())
        raise

def native(config, mode, folder):
    capture = Path(config["capture"])
    require(file_hash(capture/"index")==config["capture_index_sha256"],"capture index")
    for line in (capture/"index").read_text().splitlines():
        name = line.split()[0]
        if name!="skip":
            require(file_hash(capture/name)==config["capture_files"][name],"capture payload")
    with (folder/"backend.log").open("x") as log:
        result = subprocess.run([config["micro"],"replay",str(capture)],stdout=subprocess.PIPE,
                                stderr=log,text=True,check=True)
    rows = []
    for line in result.stdout.splitlines():
        path,phase,layer,name,device,op,ms = line.split()
        rows.append(dict(path=path,phase=phase,layer=int(layer),name=name,device=device,op=op,ms=float(ms)))
    transfers = []
    for line in (folder/"backend.log").read_text().splitlines():
        if line.startswith("transfer "):
            _,path,size,ms = line.split()
            transfers.append(dict(path=Path(path).name,bytes=int(size),ms=float(ms)))
    coverage = {(r["phase"],r["name"]) for r in rows}
    coverage.update((r["phase"],"transfer") for r in rows for t in transfers if t["path"]==r["path"])
    if mode=="layer":
        coverage = {(r["phase"],r["layer"]) for r in rows}
    expected = {(p,k) for p in ("prefill","decode") for k in (policy.OPS if mode=="op" else policy.LAYERS)}
    return dict(rows=rows,transfers=transfers,missing=sorted(expected-coverage),
                isolated_nodes_only=True,passed=mode=="op" and not (expected-coverage))

def micro(config, case, folder):
    mode = case["mode"]
    runner = config["micro"]
    if config.get("native_probe") and not (mode=='layer' and config.get('layer_adapter')):
        return native(config,mode,folder)
    if mode=="layer" and config.get("layer_adapter"):
        runner = config["layer_adapter"]
    spec = dict(mode=mode,phases=["prefill","decode"],ops=policy.OPS,layers=policy.LAYERS,
                capture=config["capture"],identity=config["model_sha256"])
    write(folder/"request.json",spec)
    start = time.monotonic()
    with (folder/"backend.log").open("x") as log:
        subprocess.run([runner,str(folder/"request.json"),str(folder/"response.json")],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    rows = load(folder/"response.json")
    required = policy.OPS if mode=="op" else policy.LAYERS
    require({(r["phase"],r["name"]) for r in rows}=={(p,k) for p in spec["phases"] for k in required},"coverage")
    for row in rows:
        if mode=="layer":
            require(set(row["state"])>={"activation","kv","indexer","router","experts","cache"},"layer state")
        require(row["ms"]>0 and row["reference_sha256"]==row["output_sha256"]
                and len(row["output_sha256"])==64,"micro mismatch")
    return dict(rows=rows,passed=True,wall_s=time.monotonic()-start)

class Lab:
    def __init__(self, cfg):
        self.cfg = cfg
        self.data = Path(cfg["data"]).resolve()
        self.root = Path(cfg["results"]).resolve()
        self.manifest = load(self.data/"manifest.json")
        self.answers = load(self.data/"answers.json")
        require(digest(self.answers)==self.manifest["answers"],"answers")
        self.models = [cfg["baseline"],cfg["candidate"]]
        for model in self.models:
            require(model["model_sha256"]==self.manifest["tokenizer"],"tokenizer")
            for name in ("server","hook","model","libraries","slots"):
                require(Path(model[name]).is_absolute(),"absolute paths")
            require(model["model"] in model["args"],"model argument")
            require(model["args"].count("-m")==1 and model["args"][model["args"].index("-m")+1]==model["model"],"model selection")
            for name,path in model["artifacts"].items():
                require(file_hash(name)==path,"artifact changed")
            require(all(model[k] in model["artifacts"] for k in ("server","hook","model")),"missing hashes")
            require(model["artifacts"][model["model"]]==model["model_sha256"],"model changed")
            require(model["micro"] in model["artifacts"],"probe hash")
            if model.get("layer_adapter"):
                require(model["layer_adapter"] in model["artifacts"],"adapter hash")
            require(all(str(p) in model["artifacts"] for p in Path(model["libraries"]).glob("*.so*")),"library hashes")
            require(set(model["args"]).isdisjoint({"--cache-disk","--api-key","--api-key-file","--rpc","--model","-np","-c"}),"unsafe settings")
        require(self.models[0]["model_sha256"]==self.models[1]["model_sha256"],"model mismatch")
        self.root.mkdir(mode=0o700,exist_ok=True)
        self.lock = (self.root/"lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def read(self,name):
        obj = load(self.data/(name+".json"))
        require(digest(obj)==self.manifest["files"][name],"changed fixture")
        return obj

    def execute(self,model,c,folder,stop):
        mode,n,count,extra = (c[k] for k in ("mode","n","count","extra"))
        if mode in ("op","layer"):
            return micro(model,c,folder)
        def run(control):
            vocab = client.fetch("/v1/models")["data"][0]["meta"]["n_vocab"]
            require(vocab==model["vocab"],"vocab mismatch")
            if mode=="work":
                return client.replay(self.read("work"),count,control)
            name = f'{c["kind"]}-{n}'
            ids = self.read(name)["prompt"]
            require(len(ids)==n,"input length")
            if mode=="quality":
                fixed = self.read("work")[1]["fixed"][:count]
                require(len(fixed)==count,"continuation")
                result = client.quality(ids,fixed,control,folder,vocab)
                return dict(result,logit_files={p.name:file_hash(p) for p in folder.glob("row-*.f32")})
            if mode=="function":
                text = client.function(ids,count)
                return dict(passed=policy.score(text,self.answers[name]))
            if mode=="cold":
                if n>=8192:
                    client.complete(ids[:40],128,control=control)
                return client.complete(ids,count,stop=stop,control=control)[0]
            if mode=="restore":
                client.complete(ids[:40],128,control=control)
                slots = Path(model["slots"])
                state = client.snapshot(slots,ids,model,False)
                result = client.complete(ids,count,n,stop=stop,control=control)[0]
                require(result["cached"]>=n-1,"restore ineffective")
                return dict(result,**state)
            require(mode in ("warm","partial","edited"),"mode")
            client.complete(ids,1,control=control)
            addition = self.read("archive-100000")["prompt"][100:100+extra]
            prompt = ids+addition
            if mode=="edited":
                prompt[n//2] = (ids[n//2]+1)%vocab
            possible = client.common(ids,prompt)
            result = client.complete(prompt,count,possible,control=control)[0]
            require(result["cached"]>0,"warm cache absent")
            return result
        return client.isolated(model,folder,run,hook=mode!='function')

    def sample(self,c,index,repeat,stop=False):
        model = self.models[index]
        key = key_for(c,model,self.manifest,repeat,stop)
        result,path = cached(self.root,key,lambda folder:self.execute(model,c,folder,stop))
        if c["mode"]=="quality":
            require(result["logit_files"]=={p.name:file_hash(p) for p in path.glob("row-*.f32")},"logit cache")
        return result,path

    def prepare(self,index,n):
        model = self.models[index]
        ids = self.read(f"archive-{n}")["prompt"]
        folder = Path(tempfile.mkdtemp(dir=self.root))
        def save(control):
            client.complete(ids,1,control=control)
            return client.snapshot(Path(model["slots"]),ids,model,True)
        return client.isolated(model,folder,save)

    def quality(self,c):
        if c["mode"]=="function":
            results = [self.sample(c,i,0)[0]["passed"] for i in (0,1)]
            return dict(case=c,passed=all(results),functional=results)
        compare = runpy.run_path(str(TF))["compare"]
        ref = self.sample(c,0,0)[1]
        scores = []
        for index,repeat in ((0,1),(1,0)):
            path = self.sample(c,index,repeat)[1]
            scores.append(policy.quality_pass(compare(ref,path)["rows"]))
            if not scores[-1]["passed"]:
                break
        return dict(case=c,passed=all(s["passed"] for s in scores),scores=scores)

    def paired(self,c,level,stop):
        metric = c["metric"]
        samples = [[],[]]
        wall = [[],[]]
        raw = [[],[]]
        # A B B A A B. A fresh isolated process per sample controls cache history.
        for index in (0,1,1,0,0,1):
            result,path = self.sample(c,index,len(samples[index]),stop)
            raw[index].append(path.name)
            samples[index].append(result[metric])
            wall[index].append(result.get("e2e",result.get("work")))
            if index and level==4 and policy.decision(c,samples[1])["impossible"]:
                break
        decision = policy.decision(c,samples[1])
        row = dict(case=c,artifacts=raw,wall_s=wall,**decision)
        if c["mode"]=="restore":
            row["budget_s"] = policy.BUDGET[c["n"]] if c["count"]<2048 else None
            row["budget_met"] = max(wall[1])<=row["budget_s"] if row["budget_s"] else None
        if not row["impossible"]:
            row.update(policy.compare(metric,*samples))
            row["reference_samples"] = samples[0]
            if metric=="work":
                row["effective_tps"] = c["count"]/row["median"]
            if metric=="decode":
                row["ms_token"] = 1000/row["median"]
                row["gap_ms"] = row["ms_token"]-25
        return row

    def evaluate(self,level,metrics,change):
        rows = []
        for c in policy.plan(level,metrics,change):
            if level<2:
                results = [self.sample(c,i,0) for i in (0,1)]
                row = dict(case=c,passed=all(r["passed"] for r,p in results),
                           artifacts=[p.name for r,p in results])
            elif level==3:
                row = self.quality(c)
            else:
                try:
                    row = self.paired(c,level,metrics==["decode"] and c["metric"]=="decode")
                except RuntimeError as error:
                    if str(error)!="two consecutive slow windows":
                        raise
                    row = dict(case=c,passed=False,stopped=str(error))
                    rows.append(row)
                    break
            rows.append(row)
            if level==3 and not row["passed"]:
                break
        return rows

    def pipeline(self,metrics,change):
        report = {}
        for level in (0,1,2,3,4):
            if not metrics:
                break
            rows = self.evaluate(level,metrics,change)
            report[str(level)] = rows
            if level==2:
                if any("stopped" in r for r in rows):
                    break
                calibration = {k:policy.reliability(v) for k,v in self.cfg["calibration"].items()}
                report["calibration"] = calibration
                metrics = policy.promote(rows,calibration)
                report["eligible"] = metrics
                report["retained"] = [r["case"] for r in rows if r.get("improved")]
            if level in (0,1,3) and not all(r["passed"] for r in rows):
                break
        formal = report.get("4",[])
        report["goals"] = {k:all(r["passed"] for r in formal if r["case"]["metric"]==k and r["case"]["target"] is not None)
                           for k in metrics} if formal else {}
        report["auto_adopt"] = (set(report["goals"])==set(policy.METRICS) and all(report["goals"].values())
                                and not any(r.get("regression") for r in report["2"]+formal))
        return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("level",choices=["L0","L1","L2","L3","L4","auto","prepare"])
    parser.add_argument("--change",choices=policy.CHANGE,default="kernel")
    parser.add_argument("--metric",choices=policy.METRICS,action="append")
    parser.add_argument("--execute",type=Path,help="explicit Linux config")
    parser.add_argument("--single",action="store_true",help="L2/L4 only, paired diagnostic without adoption")
    parser.add_argument("--case",type=int,help="zero-based diagnostic case index")
    parser.add_argument("--kind",choices=["archive","mixed","local","code","jp","agent","game","search"],default="archive")
    parser.add_argument("--n",type=int,choices=policy.BUDGET,default=8192)
    parser.add_argument("--index",type=int,choices=[0,1],default=0)
    args = parser.parse_args()
    metrics = args.metric or list(policy.CHANGE[args.change])
    levels = range(5) if args.level=="auto" else [] if args.level=="prepare" else [int(args.level[1])]
    require(not args.single or args.level in ("L2","L4"),"single stage")
    require(args.case is None or (args.single and args.case>=0),"case requires --single")
    if args.case is not None:
        chosen = policy.plan(levels[0],metrics,args.change)[args.case]
        if args.kind!="archive":
            require(chosen["mode"]=="cold","alternative fixtures require cold diagnostic")
            chosen["kind"] = args.kind
    else:
        require(args.kind=="archive","kind requires --case")
    if args.level=="L4" and not args.single:
        levels = range(5)
    if not args.execute:
        if args.case is not None:
            print(json.dumps(chosen,indent=2))
            return
        print(json.dumps(dict(mode="dry-run",metrics=metrics,stages={i:policy.plan(i,metrics,args.change) for i in levels},
                              prepare=args.n if not levels else None),indent=2))
        return
    require(os.uname().sysname=="Linux","Linux only")
    lab = Lab(load(args.execute))
    if args.case is not None:
        report = dict(diagnostic=True,rows=[lab.paired(chosen,levels[0],metrics==["decode"])])
    elif not levels:
        report = lab.prepare(args.index,args.n)
    elif args.level in ("auto","L4") and not args.single:
        report = lab.pipeline(metrics,args.change)
    else:
        report = dict(diagnostic=True,rows=lab.evaluate(levels[0],metrics,args.change))
    path = lab.root/("report-"+digest(report)+".json")
    if not path.exists():
        write(path,report)
    print(path)

if __name__=="__main__":
    main()
