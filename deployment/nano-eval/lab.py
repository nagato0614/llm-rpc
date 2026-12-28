#!/usr/bin/env python3
"""Nano evaluation runner. dry-run is the default; only --execute starts processes."""
import argparse
import shutil
import fcntl
import time
import json
import os
import runpy
import subprocess
import tempfile
import traceback
import sys
from pathlib import Path

import records
import client
import policy
from data import file_hash, digest, require, write

HERE = Path(__file__).resolve().parent
TF = HERE.parent/"design-study/evidence/tf-metrics.py.txt"

def load(path):
    return json.loads(path.read_text())

def model_for(cfg,models,c,index):
    if index==0 and c["mode"] in ("quality","function","tool") and cfg and cfg.get("quality_reference"):
        return cfg["quality_reference"]
    return models[index]

def physical_case(case,mock=False):
    physical = {k:v for k,v in case.items() if k not in ("target","metric")}
    if mock:
        physical.update(metric=case["metric"],target=case["target"])
    return physical

def key_for(case,config,manifest,repeat,stop):
    physical = physical_case(case,config.get("mock",False))
    if policy.SETTINGS.get("exhaustive"):
        config = {k:v for k,v in config.items() if k not in ("capture","capture_index_sha256","capture_files","capture_error","layer_ids_sha256")}
        inputs = ["client.py","lab.py","data.py","environment.py"]
        if case["mode"] in ("op","layer"):
            inputs.append("layer_build.py")
        settings = {k:policy.SETTINGS[k] for k in ("warmup","port","timeout","prepare_missing")}
        return digest([physical,config,manifest,repeat,stop,settings,policy.SETTINGS.get("reference_only",False),
                       [file_hash(HERE/name) for name in inputs],file_hash(TF)])
    return digest([physical,config,manifest,repeat,stop,policy.SETTINGS,
                   [file_hash(p) for p in sorted(HERE.glob("*.py"))]+[file_hash(TF)]])

def artifact_hashes(folder):
    return {str(p.relative_to(folder)):file_hash(p) for p in folder.rglob("*")
            if p.is_file() and p.name!="result.json"}

def cached(root,key,run):
    path = root/key
    if records.exists(path):
        with records.unpack(path) as folder:
            record = load(folder/"result.json")
        require(record["key"]==key and digest(record["result"])==record["hash"],"corrupt result")
        return record["result"],path
    folder = Path(tempfile.mkdtemp(dir=root,prefix="attempt-"))
    try:
        result = run(folder)
        record = dict(key=key,result=result,hash=digest(result))
        if policy.SETTINGS.get("exhaustive"):
            record.update(artifacts=artifact_hashes(folder),run_id=policy.SETTINGS["run_id"],
                          reference_only=policy.SETTINGS.get("reference_only",False))
        write(folder/"result.json",record)
        folder.rename(path)
        return result,path
    except BaseException:
        (folder/"failure.txt").write_text(traceback.format_exc())
        if records.enabled(folder):
            records.pack(folder)
        raise

def native(config, mode, folder):
    capture = Path(config["capture"])
    require(file_hash(capture/"index")==config["capture_index_sha256"],"capture index")
    for line in (capture/"index").read_text().splitlines():
        name = line.split()[0]
        if name!="skip":
            require(file_hash(capture/name)==config["capture_files"][name],"capture payload")
    with (folder/"backend.log").open("x") as log:
        result = subprocess.run([config["micro"],"replay",str(capture)],timeout=policy.SETTINGS["timeout"]["probe"],env=dict(os.environ,LD_LIBRARY_PATH=config["libraries"]),stdout=subprocess.PIPE,
                                stderr=log,text=True,check=True)
        output = result.stdout
        if mode=="op" and policy.SETTINGS.get("smoke"):
            fixture = subprocess.run([config["micro"],"fixtures",str(folder)],timeout=policy.SETTINGS["timeout"]["probe"],
                    env=dict(os.environ,LD_LIBRARY_PATH=config["libraries"]),stdout=subprocess.PIPE,
                    stderr=log,text=True,check=True)
            output += fixture.stdout
    rows = []
    for line in output.splitlines():
        path,phase,layer,name,device,op,ms = line.split()
        require(0<float(ms)<float("inf"),"invalid micro timing")
        rows.append(dict(path=path,phase=phase,layer=int(layer),name=name,device=device,op=op,ms=float(ms),
                         source="fixture" if path.startswith("fixture-") else "capture"))
    attention_report = None
    if mode=="op" and policy.SETTINGS.get("smoke"):
        import attention
        path = folder/"fixture-0.bin"
        require(path.is_file() and (folder/"fixture-0.bin.gpu").is_file(),"missing attention outputs")
        prefix = folder/"upstream"
        env = dict(os.environ,LD_LIBRARY_PATH=config["upstream"]+":"+config["libraries"])
        with (folder/"backend.log").open("a") as log:
            subprocess.run([config["micro"],"attention",str(path),str(prefix)],env=env,stdout=log,stderr=log,
                           timeout=policy.SETTINGS["timeout"]["probe"],check=True)
        require(len({file_hash(folder/f"upstream.{i}") for i in range(3)})==1,"unstable upstream reference")
        links = subprocess.check_output(["ldd",config["micro"]],env=env,text=True)
        require(all(str(Path(config["upstream"])/name) in links for name in ("libggml.so.1","libggml-cuda.so.1")),
                "upstream backend not loaded")
        attention_report = attention.verify(path,folder/"fixture-0.bin.gpu",folder/"upstream.0",config["stages"])
        require(any(r["path"]==path.name and r["name"]=="Attention" for r in rows),"attention execution missing")
    transfers = []
    mismatches = []
    for line in (folder/"backend.log").read_text().splitlines():
        if line.startswith("mismatch "):
            mismatches.append(line)
        if line.startswith("strict_attention "):
            _,path,count = line.split()
            if Path(path).name!="fixture-0.bin" or not attention_report or int(count)!=len(attention_report["original"]["failed"]):
                mismatches.append(line)
        if line.startswith("transfer "):
            _,path,size,ms = line.split()
            transfers.append(dict(path=Path(path).name,bytes=int(size),ms=float(ms)))
    if policy.SETTINGS.get("smoke"):
        require(any(r["source"]=="capture" for r in rows) or mismatches,"missing real model operations")
        require(any(r["source"]=="capture" and r["name"]=="Attention" and r["phase"]=="prefill" for r in rows),
                "missing Prefill Attention capture")
        if not attention_report["passed"]:
            mismatches.append("independent attention check failed")
    coverage = {(r["phase"],r["name"]) for r in rows}
    coverage.update((r["phase"],"transfer") for r in rows for t in transfers if t["path"]==r["path"])
    if mode=="layer":
        coverage = {(r["phase"],r["layer"]) for r in rows}
    expected = {(p,k) for p in ("prefill","decode") for k in (policy.OPS if mode=="op" else policy.LAYERS)}
    return dict(rows=rows,transfers=transfers,missing=sorted(expected-coverage),
                attention=attention_report,mismatches=mismatches,isolated_nodes_only=True,passed=mode=="op" and not (expected-coverage) and not mismatches)

def layer_result(text):
    rows,steps,cache = [],[],[]
    phase = None
    for line in text.splitlines():
        kind,name,value = line.split()
        if kind=="phase":
            require(int(value)>0,"empty KV state")
            phase = name
            steps.append(dict(phase=phase,state_bytes=int(value),taps={}))
        elif kind=="layer":
            rows.append(dict(phase=phase,layer=int(name),us=int(value)))
        elif kind=="cache":
            cache.append(dict(phase=phase,groups=int(name),restored_slots=int(value)))
        elif kind=="learning":
            require(cache and cache[-1]["phase"]==phase and int(name)==cache[-1]["groups"]
                    and int(value)>=0 and "learning_bytes" not in cache[-1],"controller state")
            cache[-1]["learning_bytes"] = int(value)
        elif kind=="tap":
            taps = steps[-1]["taps"]
            require(name not in taps and value in ("0","1"),"invalid layer tap")
            taps[name] = value=="1"
        else:
            raise ValueError("unexpected layer output")
    require([s["phase"] for s in steps]==["prefill","decode"],"layer phases")
    require([c["phase"] for c in cache]==["prefill","decode"] and all(c["groups"]>0 for c in cache),"missing MoE restoration")
    expected = {(p,n) for p in ("prefill","decode") for n in policy.LAYERS}
    require(len(rows)==len(expected) and {(r["phase"],r["layer"]) for r in rows}==expected,"layer coverage")
    missing = []
    for step in steps:
        if "sequence" not in step["taps"]:
            missing.append(step["phase"]+"/sequence")
        for n in policy.LAYERS:
            for name in ("l_out","ffn_moe_topk","ffn_moe_slots"):
                tap = f"{name}-{n}"
                if tap not in step["taps"]:
                    missing.append(step["phase"]+"/"+tap)
    mismatches = [s["phase"]+"/"+k for s in steps for k,v in s["taps"].items() if not v]
    return dict(rows=rows,steps=steps,cache=cache,passed=not missing and not mismatches,
                missing=missing,mismatches=mismatches)

def micro(config, case, folder):
    mode = case["mode"]
    runner = config["micro"]
    if mode=="layer" and config.get("native_probe") and not config.get("layer_adapter"):
        if not config.get("layer_library"):
            return dict(passed=False,missing=["matching diagnostic library"])
        library = Path(config["layer_library"])
        require(file_hash(Path(config["capture"])/"ids")==config["layer_ids_sha256"],"changed layer IDs")
        require(file_hash(library)==config["artifacts"][str(library)],"layer binary changed")
        env = dict(os.environ,LD_LIBRARY_PATH=str(library.parent)+":"+config["libraries"],
                   NANO_LAYER_LIBRARY=str(library),
                   **config.get("features",{}),**config.get("probe_env",{}))
        with (folder/"backend.log").open("x") as log:
            result = subprocess.run([runner,"layers",config["model"],str(Path(config["capture"])/"ids"),str(folder)],
                                    env=env,stdout=subprocess.PIPE,stderr=log,text=True,check=True,
                                    timeout=policy.SETTINGS["timeout"]["probe"])
        report = layer_result(result.stdout)
        if config["features"] and "NANO_BALANCE_FIXED" not in config["features"]:
            require(all(c.get("learning_bytes",0)>0 for c in report["cache"]),"missing learning state")
        return dict(report,library_sha256=file_hash(library))
    if config.get("native_probe") and not (mode=='layer' and config.get('layer_adapter')):
        return native(config,mode,folder)
    if mode=="layer" and config.get("layer_adapter"):
        runner = config["layer_adapter"]
    spec = dict(mode=mode,phases=["prefill","decode"],ops=policy.OPS,layers=policy.LAYERS,
                capture=config["capture"],identity=config["model_sha256"])
    write(folder/"request.json",spec)
    start = time.monotonic()
    with (folder/"backend.log").open("x") as log:
        command = [runner,str(folder/"request.json"),str(folder/"response.json")]
        if config.get("mock"):
            command.insert(0,sys.executable)
        subprocess.run(command,timeout=policy.SETTINGS["timeout"]["probe"],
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

def restore_prefix(ids):
    # A hybrid sequence needs a non-empty suffix to preserve the restored recurrent state.
    require(len(ids)>34,"restore prefix length")
    return ids[:-34]


class Lab:
    def __init__(self, cfg):
        self.cfg = cfg
        self.data = Path(cfg["data"]).resolve()
        self.root = Path(cfg["results"]).resolve()
        self.manifest = load(self.data/"manifest.json")
        self.answers = load(self.data/"answers.json")
        require(digest(self.answers)==self.manifest["answers"],"answers")
        self.models = [cfg["baseline"],cfg["candidate"]]
        self.all_models = self.models + ([cfg["quality_reference"]] if cfg.get("quality_reference") else [])
        for model in self.all_models:
            require(model["model_sha256"]==self.manifest["tokenizer"],"tokenizer")
            for name in ("server","hook","model","libraries","slots"):
                require(Path(model[name]).is_absolute(),"absolute paths")
            require(model["model"] in model["args"],"model argument")
            require(model["args"].count("-m")==1 and model["args"][model["args"].index("-m")+1]==model["model"],"model selection")
            for name,path in model["artifacts"].items():
                if name!=model["model"] or not cfg.get("verified_model"):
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
            capture = getattr(self,"captures",{}).get(model["capture"])
            if capture is not None:
                model = dict(model,capture=str(capture))
            return micro(model,c,folder)
        def run(control):
            if mode not in ("work","quality","sequence") and not model.get("diagnostic") and not getattr(self,"smoke_control",None):
                control = None
            vocab = client.fetch("/v1/models")["data"][0]["meta"]["n_vocab"]
            require(vocab==model["vocab"],"vocab mismatch")
            if mode=="tool":
                return dict(passed=client.tool_check())
            if mode=="work":
                return client.replay(self.read("work"),count,control)
            name = f'{c["kind"]}-{n}'
            ids = self.read(name)["prompt"]
            require(len(ids)==n,"input length")
            if mode=="sequence":
                return client.prefill_sequence(ids,self.read("continuation"),control,stop)
            if mode=="quality":
                fixed = self.read("continuation")[:count] if "continuation" in self.manifest["files"] else self.read("work")[1]["fixed"][:count]
                require(len(fixed)==count,"continuation")
                result = client.quality(ids,fixed,control,folder,vocab,1 if n==256 else 8)
                return dict(result,logit_files={p.name:file_hash(p) for p in folder.glob("row-*.f32")})
            if mode=="function":
                text = client.function(ids,count)
                return dict(passed=policy.score(text,self.answers[name]))
            if mode=="cold":
                if count>1 and not model.get("diagnostic"):
                    size,warm = policy.SETTINGS["warmup"]
                    client.complete(ids[:size],warm,control=control)
                return client.complete(ids,count,stop=stop,control=control)[0]
            if mode=="restore":
                size,warm = policy.SETTINGS["warmup"]
                client.complete(ids[:size],warm,control=control)
                slots = Path(model["slots"])
                prefix = ids[:-extra] if extra else restore_prefix(ids)
                if policy.prepare_allowed(n):
                    key = digest(dict(identity=model,prefix=client.token_hash(prefix),format=1))
                    if not client.has_snapshot(slots,key):
                        client.complete(prefix,1,control=control)
                        client.snapshot(slots,prefix,model,True)
                state = client.snapshot(slots,prefix,model,False)
                result = client.complete(ids,count,len(prefix),stop=stop,control=control)[0]
                require(result["cached"]==len(prefix),"restore ineffective")
                result["restored_prefix"] = len(prefix)
                return dict(result,**state)
            require(mode in ("warm","partial","edited"),"mode")
            client.complete(ids,1,control=control)
            addition = ids[100:100+extra]
            prompt = ids+addition
            if mode=="edited":
                prompt[n//2] = (ids[n//2]+1)%vocab
            possible = client.common(ids,prompt)
            result = client.complete(prompt,count,possible,control=control)[0]
            require(result["cached"]>0,"warm cache absent")
            return result
        if getattr(self,"smoke_control",None):
            # Smoke only: reuse the private server, clearing the slot between cases.
            control = self.smoke_control
            client.fetch("/slots/0?action=erase",{})
            result = run(control)
            result["shared_server"] = True
            shutil.copyfile(control.parent/"telemetry.jsonl",folder/"telemetry.jsonl")
        else:
            result = client.isolated(model,folder,run,hook=mode in ('work','quality','sequence') or model.get('diagnostic',False))
        if model.get("features",{}).get("NANO_MOE_HOST_PROFILE") and mode in ("restore","cold"):
            import analysis
            rows = analysis.moe_host((folder/"server.log").read_text().splitlines())
            result["host_profile"] = rows
        result["telemetry_sha256"] = file_hash(folder/"telemetry.jsonl")
        result["telemetry"] = client.summarize_telemetry(folder/"telemetry.jsonl")
        return result

    def sample(self,c,index,repeat,stop=False):
        model = model_for(getattr(self,"cfg",None),self.models,c,index)
        key = key_for(c,model,self.manifest,repeat,stop)
        root = self.root
        if getattr(self,"smoke_control",None) and not records.exists(root/key):
            root = self.smoke_control.parent
        path = root/key
        if records.exists(path):
            try:
                with records.unpack(path) as folder:
                    return self.read_sample(folder,key,c),path
            except (KeyError,ValueError,OSError,subprocess.CalledProcessError) as error:
                if not policy.SETTINGS.get("exhaustive"):
                    raise
                old = records.archive_path(path) if records.archive_path(path).exists() else path
                old.rename(Path(tempfile.mkdtemp(dir=root,prefix="invalid-"))/old.name)
                policy.SETTINGS["invalidated"] = str(error)
        result,path = cached(root,key,lambda folder:self.execute(model,c,folder,stop))
        self.verify_sample(path,c,result)
        return result,path

    def read_sample(self,folder,key,c):
        record = load(folder/"result.json")
        require(record["hash"]==digest(record["result"]) and record["key"]==key,"record hash")
        if policy.SETTINGS.get("exhaustive"):
            require(record["artifacts"]==artifact_hashes(folder),"artifact hash")
            require(record["reference_only"]==policy.SETTINGS.get("reference_only",False),"reference scope")
        self.verify_sample(folder,c,record["result"])
        return record["result"]

    def verify_sample(self,path,c,result):
        if c["mode"] not in ("op","layer"):
            telemetry = path/"telemetry.jsonl"
            require(telemetry.stat().st_size>0,"missing telemetry")
            require(result["telemetry_sha256"]==file_hash(telemetry),"changed telemetry")
        if c["mode"]=="quality":
            require(result["logit_files"]=={p.name:file_hash(p) for p in path.glob("row-*.f32")},"logit cache")

    def diagnose(self,index):
        import analysis
        model = dict(self.models[index],diagnostic=True)
        c = policy.case("cold",8192,512,metric="decode")
        key = key_for(c,model,self.manifest,0,False)
        def run(folder):
            result = self.execute(model,c,folder,False)
            lines = (folder/"server.log").read_text().splitlines()
            if any(line.startswith("NANO_COUNT ") for line in lines):
                result["windows_by_layer"] = analysis.trial2(lines)
            else:
                result["missing"] = ["layer counters unavailable in binary"]
            return result
        result,path = cached(self.root,key,run)
        if path.is_dir() and records.enabled(path):
            records.pack(path)
        return result

    def prepare(self,index,n):
        model = self.models[index]
        ids = restore_prefix(self.read(f"archive-{n}")["prompt"])
        folder = Path(tempfile.mkdtemp(dir=self.root))
        def save(control):
            client.complete(ids,1,control=control)
            return client.snapshot(Path(model["slots"]),ids,model,True)
        return client.isolated(model,folder,save)

    def quality(self,c):
        if c["mode"] in ("function","tool"):
            results = [self.sample(c,i,0)[0]["passed"] for i in (0,1)]
            return dict(case=c,passed=all(results),functional=results)
        compare_files = runpy.run_path(str(TF))["compare"]
        def compare(a,b):
            with records.unpack(a) as left, records.unpack(b) as right:
                return compare_files(left,right)
        ref = self.sample(c,0,0)[1]
        scores = []
        for index in (0,1):
            first = ref if index==0 else self.sample(c,1,0)[1]
            repeat = self.sample(c,index,1)[1]
            scores.append(policy.quality_pass(compare(first,repeat)["rows"]))
            if not scores[-1]["passed"] and not policy.SETTINGS.get("exhaustive"):
                break
        if len(scores)==2 and (scores[-1]["passed"] or policy.SETTINGS.get("exhaustive")):
            scores.append(policy.quality_pass(compare(ref,first)["rows"]))
        return dict(case=c,passed=all(s["passed"] for s in scores),scores=scores,
                    inconclusive=not scores[0]["passed"],self_failure=len(scores)>1 and not scores[1]["passed"])

    def paired(self,c,level,stop):
        metric = c["metric"]
        samples = [[],[]]
        wall = [[],[]]
        raw = [[],[]]
        details = [[],[]]
        # A B B A A B. A fresh isolated process per sample controls cache history.
        for index in [i for pair in range(policy.SETTINGS["repeats"]) for i in ((0,1) if pair%2==0 else (1,0))]:
            result,path = self.sample(c,index,len(samples[index]),stop)
            raw[index].append(path.name)
            details[index].append(result)
            samples[index].append(result[metric])
            wall[index].append(result.get("e2e",result.get("work")))
            if not policy.SETTINGS.get("exhaustive") and index and level==4 and policy.SETTINGS["cutoff"]["impossible"] and policy.decision(c,samples[1])["impossible"]:
                break
        decision = policy.decision(c,samples[1])
        row = dict(case=c,artifacts=raw,wall_s=wall,details=details,**decision)
        if c["mode"]=="restore" and c["metric"]=="decode":
            row["budget_s"] = policy.BUDGET.get(c["n"]) if c["count"]<2048 else None
            row["budget_met"] = max(wall[1])<=row["budget_s"] if row["budget_s"] else None
        if len(samples[0])==len(samples[1])==policy.SETTINGS["repeats"]:
            row.update(policy.compare(metric,*samples))
            row["reference_samples"] = samples[0]
            row["minimum"],row["maximum"] = min(samples[1]),max(samples[1])
            if metric=="work":
                row["effective_tps"] = c["count"]/row["median"]
            if metric=="decode":
                row["ms_token"] = 1000/row["median"]
                row["gap_ms"] = row["ms_token"]-1000/policy.SETTINGS["goals"]["decode"]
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
                    if not isinstance(error,client.SlowDecode):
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
