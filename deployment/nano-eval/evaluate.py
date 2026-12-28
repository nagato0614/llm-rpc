"""Single entry point for isolated Nano evaluation. Production services are never stopped."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

from contextlib import ExitStack
import records
import client
import data
import environment
import lab
import policy

HERE = Path(__file__).resolve().parent
EXIT = {"PASSED":0,"FAILED":10,"QUALITY_FAILED":11,"CUTOFF":12,"INVALID":20,
        "INTERRUPTED":21,"INCONCLUSIVE":22,"BUSY":23}
MODES = ("quick","baseline","candidate","full")
TARGETS = ("all","decode","prefill","ttft","e2e","workload","quality")
PROFILES = ("stable","fastest","legacy","A","B","C","D")

def merge(base,changes):
    for key,value in changes.items():
        data.require(key in base,"unknown setting "+key)
        if isinstance(base[key],dict) and key not in ("calibration","profile_overrides"):
            merge(base[key],value)
        else:
            base[key] = value

def options(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acceptance",action="store_true",help="offline tests, isolated L0-L3 smoke and synthetic L4")
    parser.add_argument("--self-test",action="store_true",help="offline regression suite")
    parser.add_argument("--mode",choices=MODES)
    parser.add_argument("--through",choices=("L1","L2","L3"),help="quick only: stop after the specified stage")
    parser.add_argument("--target",choices=TARGETS)
    parser.add_argument("--profile",choices=PROFILES)
    parser.add_argument("--candidates",nargs="+",choices=("B","C","D"),help="evaluate profiles independently in order")
    parser.add_argument("--config",type=Path)
    parser.add_argument("--change",choices=policy.CHANGE)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--status",action="store_true")
    parser.add_argument("--explain",action="store_true",help="show planned cases, limits and gates in Japanese without running")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--mock",action="store_true",help="synthetic fixtures and local HTTP server")
    parser.add_argument("--foreground",action="store_true",help="run in this terminal")
    args = parser.parse_args(argv)
    if args.acceptance:
        data.require(not any((args.candidates,args.mock,args.resume,args.through,args.mode,args.target,args.profile,args.change,args.config)),
                     "acceptance uses its own fixed configuration")
        args.config = HERE/"acceptance.json"
    if args.candidates:
        data.require(args.mode=="candidate" and not args.profile and not args.resume and not args.status
                     and len(set(args.candidates))==len(args.candidates),"use --mode candidate with distinct profiles")
    if args.self_test:
        parser.error("--self-test must be used alone")
    if args.resume and not any(getattr(args,k) for k in ("mode","profile","target","change","through")):
        base = json.loads(json.dumps(policy.DEFAULT))
        if args.config:
            merge(base,lab.load(args.config))
        root = Path(base["root"]).expanduser()
        if args.mock:
            root = root/"mock"
        if (root/"status.json").exists():
            previous = lab.load(root/"status.json")["settings"]
            for k in ("mode","profile","target","change","through"):
                value = previous.get(k)
                setattr(args,k,"workload" if value=="work" else value)
    cfg = json.loads(json.dumps(policy.DEFAULT))
    if args.config:
        merge(cfg,lab.load(args.config))
    for field in ("mode","target","profile","change","through"):
        if getattr(args,field):
            cfg[field] = getattr(args,field)
    data.require(cfg["mode"] in MODES and cfg["target"] in TARGETS and cfg["profile"] in PROFILES,"settings")
    data.require(type(cfg["smoke"])==bool and (not cfg["smoke"] or cfg["mode"]=="quick"),"smoke requires quick")
    data.require(cfg["change"] in policy.CHANGE,"change")
    if cfg["through"] is not None:
        data.require(cfg["mode"]=="quick" and cfg["through"] in ("L1","L2","L3"),"through requires quick mode")
        data.require(cfg["target"]!="quality" or cfg["through"]=="L3","quality requires L3")
    data.require(type(cfg["repeats"])==int and cfg["repeats"]>=3 and cfg["repeats"]%2==1,"odd repeats >=3")
    data.require(all(type(v)==int and v>0 for v in cfg["short_counts"]+cfg["quality_counts"]+cfg["decode_counts"]),"counts")
    data.require(cfg["lengths"]==list(data.LENGTHS) or (cfg["change"]=="prefill100" and cfg["lengths"]==list(data.LENGTHS[:3])),"invalid lengths")
    data.require(all(n+k<=534528 for n,k in zip(cfg["lengths"],cfg["short_counts"])),"context")
    data.require(all(math.isfinite(x) and x>=0 for x in cfg["quality"].values()),"quality limits")
    data.require(type(cfg["retry"])==type(cfg["port"])==int,"integer retry and port")
    data.require(0<=cfg["retry"]<=3 and 1024<=cfg["port"]<=65535,"retry or port")
    data.require(all(v>0 and math.isfinite(v) for v in cfg["timeout"].values()),"timeouts")
    data.require(all(math.isfinite(v) and v>0 for v in cfg["goals"].values() if not isinstance(v,list)),"goals")
    data.require(math.isfinite(cfg["cutoff"]["slow_tps"]) and cfg["cutoff"]["slow_tps"]>0,"slow threshold")
    data.require(cfg["cutoff"]["windows"]>=1 and cfg["cutoff"]["window"]>=1,"windows")
    data.require(cfg["cutoff"]["noise_factor"]>=0 and cfg["cutoff"]["calibration_error"]>=0,"noise")
    data.require(len(cfg["lengths"])==len(cfg["quality_counts"])==len(cfg["short_counts"]),"length settings")
    cfg["target"] = "work" if cfg["target"]=="workload" else cfg["target"]
    cfg["selected"] = cfg["candidate"] or environment.PROFILE.get(cfg["profile"],cfg["profile"])
    for name,spec in cfg["profile_overrides"].items():
        data.require(name not in environment.PROFILE["config"] and set(spec)=={"cache","ubatch","base"}
                     and spec["base"] in "ABCD" and spec["cache"]>0 and spec["ubatch"]>0,"profile override")
    if cfg["change"]=="prefill100":
        data.require(cfg["quality"]==policy.DEFAULT["quality"] and cfg["cutoff"]==policy.DEFAULT["cutoff"],"fixed quality and cutoffs")
        data.require(cfg["mode"] in ("candidate","baseline") and cfg["target"]=="all"
                     and cfg["profile"]=="B" and cfg["selected"]=="B" and cfg["prepare_missing"]
                     and not cfg["diagnostics"],"prefill100 requires B, all, baseline or candidate")
        data.require(cfg["mode"]=="baseline" or cfg["build"] or args.mock or args.dry_run or args.explain,
                     "prefill100 candidate requires build")
        if cfg["build"] and "relink" in cfg["build"]:
            flags = cfg["build"]["relink"]
            data.require(set(flags)<={"NANO_PREFILL_SHORTCUT","NANO_MOE_HOST_PROFILE"} and
                         all(v=="1" for v in flags.values()),"prefill flags")
        data.require(cfg["goals"]["decode"]==40 and cfg["goals"]["prefill"]==250,"fixed prefill100 goals")
        cfg["reference"] = "B"
        cfg["lengths"] = cfg["lengths"][:3]
        cfg["quality_counts"] = [1024]*3
        cfg["short_counts"] = cfg["short_counts"][:3]
        cfg["goals"]["e2e"] = []
        cfg["root"] = str(Path(cfg["root"])/"prefill100")
    data.require(cfg["reference"]==("B" if cfg["change"]=="prefill100" else "A") and cfg["selected"] in (environment.PROFILE["config"].keys() | cfg["profile_overrides"].keys()),"profile")
    data.require(cfg["mode"]!="candidate" or cfg["selected"]!="A" or cfg["build"] or args.mock or args.status or args.dry_run or args.explain or args.candidates,
                 "candidate requires a distinct profile or build")
    cfg["mock"] = args.mock
    if args.mock:
        cfg["root"] = str(Path(cfg["root"])/"mock")
    policy.configure(cfg)
    return args,cfg

def replace(path,obj):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as stream:
        stream.write(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2).encode())
    Path(stream.name).replace(path)

def status(root):
    path = root/"status.json"
    if not path.exists():
        print("No evaluation")
        return
    state = lab.load(path)
    if state["status"]=="RUNNING":
        try:
            os.kill(state["pid"],0)
        except ProcessLookupError:
            state["status"] = "INTERRUPTED"
        state["elapsed_s"] = round(time.time()-state["start"],2)
    print(json.dumps(state,ensure_ascii=False,indent=2))

def rows_for(stages):
    return [dict(level=n,case=c,status="PENDING") for n,group in stages.items() for c in group]

class Session:
    def __init__(self,root,cfg,stages,identity,resume=False):
        self.root,self.cfg,self.stages = root,cfg,stages
        self.rows = rows_for(stages)
        self.started = time.time()
        self.reused = self.completed = 0
        self.identity = data.digest([cfg,identity])
        self.path = root/"runs"/self.identity
        previous = records.archive_path(self.path)
        if previous.exists():
            previous.rename(Path(tempfile.mkdtemp(dir=self.path.parent,prefix="previous-"))/previous.name)
        self.path.mkdir(parents=True,exist_ok=True)
        self.state = dict(status="RUNNING",pid=os.getpid(),start=self.started,identity=self.identity,
                          mode=cfg["mode"],mock=cfg["mock"],profile=cfg["selected"],target=cfg["target"],
                          source=identity,settings=cfg,report=str(self.path/"report.json"))
        self.resume = resume
        self.last_progress = 0
        self.current = None
        self.checkpoint()

    def checkpoint(self,current=None):
        finished = sum(r["status"] not in ("PENDING","RUNNING") for r in self.rows)
        remaining = len(self.rows)-finished
        elapsed = time.time()-self.started
        self.state.update(current=current,completed=finished,remaining=remaining,elapsed_s=round(elapsed,2),
                          eta_s=round(elapsed*remaining/finished,2) if finished else None,
                          reused=self.reused,attempts=self.completed)
        replace(self.path/"state.json",dict(**self.state,rows=self.rows))
        replace(self.root/"status.json",self.state)

    def progress(self,event):
        now = time.monotonic()
        if now-self.last_progress<2 or not self.current:
            return
        self.last_progress = now
        self.current.update(processed=event.get("prompt_progress",{}).get("processed"),
                            generated=event.get("tokens_predicted"))
        self.checkpoint(self.current)

    def sample(self,case,index,repeat,stop=False):
        model = lab.model_for(self.lab.cfg,self.lab.models,case,index) if self.cfg["change"]=="prefill100" else self.lab.models[index]
        key = lab.key_for(case,model,self.lab.manifest,repeat,stop)
        path = self.lab.root/key
        self.current = dict(case=case,side=index,repeat=repeat,cache_key=key)
        self.checkpoint(self.current)
        if self.cfg.get("exhaustive"):
            self.current["run_id"] = self.cfg["run_id"]
            self.current["started"] = time.time()
            self.current["action"] = "reuse" if records.exists(path) else "new"
        if records.exists(path):
            self.reused+=1
        for attempt in range(self.cfg["retry"]+1):
            try:
                value = self.original(case,index,repeat,stop)
                if self.cfg.get("exhaustive"):
                    with records.unpack(value[1]) as folder:
                        record = lab.load(folder/"result.json")
                        sha = data.file_hash(folder/"result.json")
                        acquired = (folder/"result.json").stat().st_mtime
                    self.current["origin"] = record["run_id"]
                    if self.cfg.get("invalidated"):
                        self.current.update(action="rerun",reason=self.cfg.pop("invalidated"))
                    self.current.update(ended=time.time(),sha256=sha,acquired=acquired)
                    self.state.setdefault("samples",[]).append(dict(self.current))
                if value[1].is_dir() and records.enabled(value[1]):
                    records.pack(value[1])
                self.completed+=1
                return value
            except (TimeoutError,ConnectionResetError,ConnectionRefusedError) as error:
                self.state.setdefault("retries",[]).append(dict(case=case,reason=str(error),attempt=attempt))
                if attempt==self.cfg["retry"]:
                    raise
                time.sleep(1)
        raise RuntimeError("retry limit")

    def attach(self,runner):
        self.lab = runner
        client._progress = self.progress
        self.original = runner.sample
        runner.sample = self.sample

    def measure(self,row):
        c,level = row["case"],row["level"]
        if level<2:
            if level==0 and any(m.get("capture_error") for m in self.lab.models):
                raise ValueError("capture failed: "+str(self.state["capture_errors"]))
            results = [self.lab.sample(c,i,0)[0] for i in (0,1)]
            return dict(passed=all(r["passed"] for r in results),details=results,
                        mismatches=[item for r in results for item in r.get("mismatches",[])],
                        missing=[item for r in results for item in r.get("missing",[])])
        if level==3:
            return self.lab.quality(c)
        stop = not self.cfg.get("exhaustive") and self.cfg["mode"]=="candidate" and c["metric"]=="decode"
        try:
            return self.lab.paired(c,level,stop)
        except client.SlowDecode as error:
            return dict(stopped=str(error),windows=error.windows,passed=False)

    def pipeline(self):
        if self.cfg["smoke"] and self.stages[2] and not self.cfg["mock"] and self.lab.models[0]==self.lab.models[1]:
            # Only the small diagnostic run shares a server. No formal samples use this path.
            for row in self.rows[:2]:
                row["status"] = "RUNNING"
                self.checkpoint(row["case"])
                started = time.monotonic()
                result = self.measure(row)
                row.update(result=result,duration_s=time.monotonic()-started,
                           status="PASSED" if result["passed"] else "FAILED" if result.get("mismatches") else "INCONCLUSIVE",
                           reason=None if result["passed"] else "micro mismatch or missing coverage")
                self.checkpoint()
            def run(control):
                self.lab.smoke_control = control
                try:
                    return dict(code=self.run_rows(stop_before_quality=True))
                finally:
                    self.lab.smoke_control = None
            with tempfile.TemporaryDirectory(dir=self.lab.root) as tmp:
                folder = Path(tmp)
                client.isolated(self.lab.models[0],folder,run)
                for path in folder.glob("*/result.json"):
                    path.parent.rename(self.lab.root/path.parent.name)
                return self.run_rows()
        return self.run_rows()

    def run_rows(self,stop_before_quality=False):
        cfg = self.cfg
        candidate = cfg["mode"]=="candidate"
        cutoff = cfg["cutoff"]
        stopped = {}
        quality = True
        micro = True
        eligible = set()
        evidence = []
        calibration = {k:policy.reliability(v) for k,v in cfg["calibration"].items()}
        self.state["calibration"] = calibration
        self.state["calibration_source"] = "configuration" if calibration else "missing"
        for row in self.rows:
            c,level = row["case"],row["level"]
            if stop_before_quality and level>=3:
                return "PENDING"
            if row["status"]!="PENDING":
                if level<2:
                    micro = micro and row["status"]=="PASSED"
                continue
            metric = c["metric"]
            reason = None
            if cfg["change"]=="prefill100" and level>=2:
                if not micro:
                    reason = "L0/L1 incomplete"
                elif stopped:
                    reason = "candidate cutoff"
                elif level>=3 and not quality:
                    reason = "quality gate"
                elif candidate and level>=3 and not eligible:
                    reason = "no improvement"
            if level==3 and candidate and metric is None and c["n"]==500000 and not eligible and cfg["target"]!="quality":
                reason = "no candidate series eligible"
            if level==3 and not quality and candidate and cutoff["quality"]:
                reason = "quality gate"
            if level==2 and metric in stopped:
                reason = stopped[metric]
            if level==4:
                if not micro:
                    reason = "L0/L1 incomplete"
                elif not quality and cutoff["quality"]:
                    reason = "quality gate"
                elif metric in stopped:
                    reason = stopped[metric]
                elif candidate and metric not in eligible:
                    reason = "no calibrated improvement"
            if level==4 and cfg.get("exhaustive"):
                row["reference_only"] = not (micro and quality)
                policy.SETTINGS["reference_only"] = row["reference_only"]
            if reason and not cfg.get("exhaustive"):
                row.update(status="SKIPPED",reason=reason)
                self.checkpoint()
                continue
            row["status"] = "RUNNING"
            self.checkpoint(c)
            started = time.monotonic()
            if level==0 and cfg["mode"]=="quick" and not cfg["smoke"] and not cfg["mock"]:
                result = dict(passed=False,missing=["quick mode excludes model capture"])
            elif c["mode"]=="restore" and not cfg["mock"] and not policy.prepare_allowed(c["n"]) and not self.snapshot_available(c):
                result = dict(passed=False,missing=["compatible KV"])
            else:
                try:
                    result = self.measure(row)
                except Exception as error:
                    if not cfg.get("exhaustive"):
                        raise
                    if "CUDA/OOM" in str(error):
                        raise
                    row.update(status="INVALID",reason=f"{type(error).__name__}: {error}")
                    if level<2:
                        micro = False
                    if level==3:
                        quality = False
                    self.checkpoint()
                    continue
            row.update(result=result,duration_s=time.monotonic()-started,status="PASSED")
            if (result.get("missing") or result.get("inconclusive")) and not result.get("mismatches"):
                row.update(status="INCONCLUSIVE",reason="missing evidence or unstable reference")
                if level<2:
                    micro = False
                    if cfg["mode"]=="quick" and level==0:
                        row.update(status="SKIPPED",reason="quick mode excludes model capture")
                elif level==3:
                    quality = False
                elif candidate and c["n"]==500000:
                    stopped[metric] = "missing compatible state"
            elif level<2 and not result["passed"]:
                micro = False
                row.update(status="FAILED",reason="layer or operation mismatch")
            elif level==3 and not result["passed"]:
                quality = False
                row.update(status="FAILED",reason="quality threshold")
            elif level in (2,4):
                if result.get("stopped"):
                    stopped[metric] = result["stopped"]
                    row.update(status="CUTOFF",reason=result["stopped"])
                elif level==4 and result["impossible"] and cutoff["impossible"] and len(result["samples"])<cfg["repeats"]:
                    stopped[metric] = "median target mathematically unreachable"
                    row.update(status="CUTOFF",reason=stopped[metric])
                elif level==4 and not result["passed"]:
                    if cfg["change"]=="prefill100":
                        stopped[metric] = "absolute target"
                    row.update(status="FAILED",reason="absolute target")
                elif level==2:
                    evidence.append(result)
                    if candidate and result.get("regression") and cutoff["regression"] and (cfg["change"]!="long" or c["n"]>=100000):
                        stopped[metric] = "regression beyond noise"
                    elif candidate and not result.get("improved") and cutoff["noise"] and cfg["change"]!="long" and c["n"]>=8192 and (metric!="decode" or c["n"]==500000):
                        stopped[metric] = "within measurement noise"
                    if metric in stopped:
                        row.update(status="CUTOFF",reason=stopped[metric])
                    if candidate:
                        if cfg["change"]=="prefill100":
                            if len(evidence)==len(self.stages[2]) and not stopped:
                                eligible = {"decode","prefill"}
                            self.checkpoint()
                            continue
                        measured = policy.measured_calibration(evidence)
                        if measured:
                            calibration.update(measured)
                            self.state["calibration_source"] = "L2 samples and configuration" if cfg["calibration"] else "L2 samples"
                    eligible = set(policy.promote(evidence,calibration))
            self.checkpoint()
        if cfg.get("exhaustive"):
            self.state["complete"] = all(r["status"] in ("PASSED","FAILED","CUTOFF","INCONCLUSIVE") for r in self.rows)
            self.state["reference_only"] = not (micro and quality)
        self.state.update(eligible=sorted(eligible),quality_passed=quality if self.stages[3] else None,micro_complete=micro,
                          performance={m:all(r["status"]=="PASSED" for r in self.rows if r["level"]==4 and r["case"]["metric"]==m)
                                       for m in {c["metric"] for c in self.stages[4]}},
                          formal=bool(self.stages[4]) and not self.state.get("reference_only"),adoption=False)
        self.state["adoption"] = bool(not cfg["mock"] and micro and quality and self.state["performance"]
                                     and all(self.state["performance"].values())
                                     and not any(r.get("result",{}).get("regression") for r in self.rows))
        if self.state.get("complete") is False:
            self.state["adoption"] = False
            return "INVALID"
        if any(r["level"]==3 and r["status"]=="INCONCLUSIVE" for r in self.rows):
            return "INCONCLUSIVE"
        if not quality:
            return "QUALITY_FAILED"
        if any(r["status"]=="FAILED" for r in self.rows):
            return "FAILED"
        if any(r["status"]=="CUTOFF" for r in self.rows):
            return "CUTOFF"
        if any(r["status"]=="INCONCLUSIVE" for r in self.rows):
            return "INCONCLUSIVE"
        if self.stages[4] and any(r["status"]=="SKIPPED" for r in self.rows):
            return "CUTOFF"
        return "PASSED"

    def snapshot_available(self,c):
        ids = lab.restore_prefix(self.lab.read(f"archive-{c['n']}")["prompt"])
        for m in self.lab.models:
            key = data.digest(dict(identity=m,prefix=data.token_hash(ids),format=1))
            if not client.has_snapshot(Path(m["slots"]),key):
                return False
        return True

    def finish(self,code,reason=None):
        for row in self.rows:
            if row["status"]=="RUNNING":
                row.update(status=code,reason=reason)
            elif row["status"]=="PENDING":
                row.update(status="SKIPPED",reason=reason or "not run")
        if not reason and code!="PASSED":
            reason = next((r.get("reason") for r in self.rows if r.get("reason")),None)
        self.state.update(status=code,reason=reason,exit=EXIT[code])
        self.state["measurement_type"] = "synthetic" if self.cfg["mock"] else "measured"
        self.state["thresholds"] = {k:self.cfg[k] for k in ("quality","goals","cutoff")}
        self.state["bottlenecks"] = []
        for row in self.rows:
            result = row.get("result",{})
            for trial in result.get("details",[[],[]])[1]:
                if "prefill_target_s" not in trial or not trial.get("e2e"):
                    continue
                pre = trial["prefill_s"]
                dec = trial["decode_s"]
                total = trial["e2e"]
                self.state["bottlenecks"].append(dict(case=row["case"],prefill_share=pre/total,
                    decode_share=dec/total,largest="prefill" if pre>dec else "decode",
                    prefill_gap_s=pre-trial["prefill_target_s"],
                    decode_gap_ms=trial["decode_gap_ms"],theoretical_limit_s=max(pre,dec)))
        self.state["unmeasured"] = [r["case"] for r in self.rows if r["status"] in ("SKIPPED","INCONCLUSIVE","INVALID","INTERRUPTED")]
        if not self.stages[4]:
            self.state["deferred"] = ["L4","500K"] if self.cfg["mode"] in ("quick","baseline") else []
            if self.cfg["change"]=="prefill100":
                self.state["deferred"] = ["L4"]
        if not self.stages[3]:
            self.state["deferred"].append("L3")
        self.checkpoint()
        report = dict(**self.state,rows=self.rows)
        replace(self.path/"report.json",report)
        columns = ["level","mode","metric","n","count","status","median","reference","minimum","maximum","spread",
                   "noise","target","gap","duration_s","reason"]
        with (self.path/"report.csv").open("w") as stream:
            writer = csv.DictWriter(stream,fieldnames=columns,extrasaction="ignore")
            writer.writeheader()
            for row in self.rows:
                writer.writerow({**row["case"],**row.get("result",{}),**row})
        lines = ["# Nano evaluation",f"{code} / {self.cfg['mode']} / {self.cfg['selected']}",
                 "Synthetic exercise" if self.cfg["mock"] else "Isolated measurements",
                 f"Elapsed {self.state['elapsed_s']} s / reused {self.reused}",
                 "|Stage|Case|Metric|Input|Output|Status|Median|Target|Gap|Reason|",
                 "|---|---|---|---:|---:|---|---:|---:|---:|---|"]
        for row in self.rows:
            c,r = row["case"],row.get("result",{})
            fields = [row["level"],c["mode"],c["metric"],c["n"],c["count"],row["status"],
                      r.get("median"),c["target"],r.get("gap"),row.get("reason")]
            lines.append("|"+"|".join("" if v is None else str(v) for v in fields)+"|")
        lines.extend(["","## Quality","|Input|Comparison|Mean KL|P99 KL|Top1|NLL delta|Pass|",
                      "|---:|---|---:|---:|---:|---:|---|"])
        for row in self.rows:
            for name,s in zip(("A repeat","candidate repeat","A vs candidate"),row.get("result",{}).get("scores",[])):
                fields = [row["case"]["n"],name,s["kl"],s["p99"],s["top1"],s["nll"],s["passed"]]
                lines.append("|"+"|".join(map(str,fields))+"|")
        lines.extend(["","## Decision",f"Quality {self.state.get('quality_passed')}",
                      f"Performance {self.state.get('performance')}",f"Adoption {self.state.get('adoption')}",
                      f"Deferred {self.state.get('deferred',[])}",f"Reason {reason or ''}"])
        (self.path/"report.md").write_text("\n".join(lines)+"\n")
        if records.enabled(self.path):
            records.pack(self.path)
            print(records.archive_path(self.path))
        else:
            print(self.path/"report.json")
        return EXIT[code]

def interrupted(*_):
    raise InterruptedError("signal")

def explain_requests(cfg, stages):
    """Group exactly the requests that share a cached sample in Lab.paired."""
    metrics = {"decode":"Decode速度","prefill":"Prefill速度","ttft":"TTFT","e2e":"E2E","work":"総時間"}
    tasks = {"search":"AX7の最新版と合計値を検索","agent":"修正対象・設定値・再テストを指定",
             "code":"C++の寿命・競合・デッドロック・型を診断","jp":"日本語仕様から期限・状態・排他・寿命を判定",
             "game":"ゲームの経過時間・保存版・乱数復元・照合方法を判定"}
    print("段階 | 試験 | 既存履歴 | 新規入力 | 生成 | 測定・合格条件")
    for level in (2,3,4):
        groups = {}
        for c in stages[level]:
            stop = cfg["mode"]=="candidate" and c["metric"]=="decode"
            key = (data.digest(lab.physical_case(c,cfg["mock"])),stop)
            groups.setdefault(key,[]).append(c)
        for cases in groups.values():
            c = cases[0]
            method,n,count,extra = (c[k] for k in ("mode","n","count","extra"))
            history,new,generated = 0,n,count
            label = {"cold":"新規","restore":"KV復元","warm":"履歴再利用","partial":"履歴再利用",
                     "edited":"履歴編集","sequence":"7連続","work":"固定ワークロード","quality":"固定列比較",
                     "function":c["kind"],"tool":"ツール呼出し"}[method]
            checks = []
            for item in cases:
                metric,goal = item["metric"],item["target"]
                if metric:
                    check = metrics[metric]
                    if goal is not None:
                        unit = " tok/s以上" if metric in ("decode","prefill") else "秒以内"
                        check += f" {goal}{unit}"
                    checks.append(check)
            if method=="restore":
                new = extra or 34
                history = n-new
            elif method in ("warm","partial","edited"):
                history,new = n,extra
                if method=="edited":
                    checks.append("履歴中央を1トークン変更")
            elif method=="sequence":
                history,new,generated = 60000,n-60000,"256×7"
                checks.append("7回の追加分を合算・各回の再利用数と固定生成IDを照合")
            elif method=="work":
                history,new = "引継ぎ","各ターン"
                checks.append("固定生成ID一致")
            elif method=="quality":
                checks.append("同じ生成IDを強制し、各構成の再現性と構成間の出力分布を比較")
            elif method=="function":
                generated = f"最大{count}"
                checks.append(tasks[c["kind"]]+"・正解JSONと一致")
            elif method=="tool":
                new,generated = "指示文",f"最大{count}"
                checks.append("check(path=loop.js)を1回呼ぶ")
            if len(cases)>1:
                checks.append("同じ試行を共有")
            print(f"L{level} | {label} | {history} | {new} | {generated} | {'、'.join(checks)}")

def explain(cfg, stages):
    mode = cfg["mode"]
    target = "workload" if cfg["target"]=="work" else cfg["target"]
    purpose = {"quick":"短い入力で速度・品質・機能を確認","baseline":"対照の測定値を記録",
               "candidate":"変更の効果を短縮試験で選別し、合格した条件を正式評価","full":"性能目標と品質を正式評価"}
    print(f"評価計画  {mode} / {target} / {cfg['profile']} → {cfg['selected']}（対照 {cfg['reference']}）")
    print(f"目的  {purpose[mode]}。")
    if cfg["change"]!="prefill100":
        comparison = "同一構成の再現性を確認" if cfg["reference"]==cfg["selected"] else f"{cfg['reference']}を基準に{cfg['selected']}を評価"
        print(f"比較  {comparison}。")
    print("表示のみ。サーバー起動・測定・状態変更なし。実行状況は --status で確認。")
    if cfg["mock"]:
        print("合成データで判定処理を検証。実機の性能・品質は測定しません。")
    else:
        print("実行時はLinuxの空きGPUを使い、試験専用サーバーを起動・終了。常用サーバーは自動停止しません。")
    if cfg["change"]=="prefill100":
        comparison = "Bの性能を記録" if mode=="baseline" else "性能はB対照、品質はA対照"
        print(f"入力上限100,000。{comparison}。復元時間は別計測。")
    if mode=="candidate" and not cfg["build"] and (cfg["selected"]=="A" or cfg["change"]=="prefill100"):
        print("候補ビルドが未指定です。実行には候補を指定してください。")
    if mode=="quick" and not cfg["mock"] and not cfg["smoke"]:
        print("L0・L4は省略。L1は256入力の末尾16トークンと次の1トークンを代表6層で再生。")
        if (stages[2] or stages[3]) and cfg["selected"]!=cfg["reference"]:
            physical = {data.digest(lab.physical_case(c)) for c in stages[2]}
            quality = sum(2 if c["mode"]=="quality" else 1 for c in stages[3])
            starts = 2*(len(physical)*cfg["repeats"]+quality)
            print(f"時間の目安  全試験を新規実行すると測定用サーバーを{starts}回起動。過去の起動約64秒/回なら起動だけで約{starts*64/60:.0f}分。準備・推論・層再生は別。")
        print("停止条件  L1の不一致は記録して後続を続行。異常終了・継続的なスワップなどは中断。")
        if cfg["through"]:
            print(f"{cfg['through']}まで実行。")
    else:
        print("L0は演算の入出力を照合。L1は代表層の出力・Expert選択・状態を照合。未捕捉は判定保留。")
        if cfg["change"]=="prefill100":
            print("停止条件  L0・L1の不合格や判定保留でL2以降を省略。")
            if mode=="candidate":
                print("L2で性能劣化または改善が測定誤差内なら打ち切り。L3の品質不合格で正式評価を停止。")
        elif mode=="candidate":
            print("停止条件  L2は指標別に劣化・測定ノイズ・校正を判定。品質不合格なら正式評価を停止。")
        elif mode=="full":
            print("停止条件  L0・L1や品質が不合格でも短縮測定を続行。正式評価は合格時のみ。")
        elif mode=="baseline":
            print("L0・L1や品質が不合格でも測定を続行。L4は省略。")
    if mode=="candidate" and cfg["cutoff"]["slow"] and any(
            c["metric"]=="decode" for level in (2,4) for c in stages[level]):
        cutoff = cfg["cutoff"]
        print(f"Decodeは{cutoff['window']}生成ごとの速度が{cutoff['windows']}回連続で{cutoff['slow_tps']} tok/s未満なら停止。")
    if stages[4]:
        print("L4 はL0・L1と品質の合格が必要。目標中央値に届かないことが確定した指標は打ち切ります。")
    if stages[3]:
        q = cfg["quality"]
        print(f"品質基準  平均KL≤{q['kl']}、P99 KL≤{q['p99']}、Top1≥{q['top1']:.1%}、NLL差≤{q['nll']}。")
    if stages[2] or stages[3] or stages[4]:
        print("単位はトークン。履歴再利用は先に履歴を処理して追加分を送信。実際の再利用数も記録します。")
        explain_requests(cfg, stages)
    if stages[2] or stages[4]:
        print(f"性能は各構成{cfg['repeats']}回の中央値。目標のない行は比較用。")
        if any(c["metric"] in ("ttft","e2e") for level in (2,4) for c in stages[level]):
            print("TTFTは初回出力まで、E2Eは応答完了までの時間。")
    print("結果は JSON・CSV・Markdown に保存。")

def batch(argv,profiles):
    start = argv.index("--candidates")
    flags = argv[:start]+argv[start+len(profiles)+1:]
    outcomes = {}
    for profile in profiles:
        code = main(flags+["--profile",profile])
        outcomes[profile] = code
        if code not in (0,10,11,12,22):
            break
    print(json.dumps(dict(candidates=outcomes)))
    return next((code for code in reversed(outcomes.values()) if code),0)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(arg in argv for arg in ("--full","--analyze-session","--monitor","--replay","--agent-bench","--verify-isolation","--compare")):
        import full
        return full.main(argv)
    if argv==["--self-test"]:
        import selftest
        return selftest.run()
    args,cfg = options(argv)
    root = Path(cfg["root"]).expanduser().resolve()
    if args.candidates:
        data.require(not cfg["candidate"] and not cfg["build"],"batch requires profile candidates")
        if args.mock or args.foreground or args.dry_run or args.explain:
            return batch(argv,args.candidates)
    if args.explain:
        explain(cfg,policy.stages(cfg))
        return 0
    if args.status:
        if not args.mock:
            import storage
            if storage.volume() and root.is_relative_to(storage.STATE/"nano-eval"):
                root = storage.ROOT/"standalone"/root.relative_to(storage.STATE/"nano-eval")
        if args.acceptance:
            runs = sorted(root.glob("accept-*/status.json"),key=lambda p:p.stat().st_mtime)
            if runs:
                root = runs[-1].parent
        status(root)
        return 0
    stages = policy.stages(cfg)
    if os.getenv("NANO_FULL_ID"):
        cfg.update(exhaustive=True,run_id=os.environ["NANO_FULL_ID"],retry=2)
        policy.configure(cfg)
    if args.dry_run:
        notes = []
        if cfg["mode"]=="candidate" and cfg["selected"]=="A" and not cfg["build"]:
            notes.append("Choose a candidate profile or source before execution")
        if not cfg["layer_adapter"]:
            notes.append("Native L1 requires a matching private diagnostic build")
        print(json.dumps(dict(settings=cfg,stages=stages,source=environment.source(),notes=notes),indent=2,ensure_ascii=False))
        return 0
    if not args.mock and not args.foreground:
        data.require(sys.platform=="linux","use Linux or Mac SSH launcher")
        subprocess.run(["systemd-run","--user","--collect","--unit=nano-evaluate","--property=KillMode=mixed","--property=TimeoutStopSec=60",
                        "--working-directory="+str(Path.cwd()),sys.executable,str(Path(__file__).resolve()),
                        *argv,"--foreground"],check=True)
        return 0
    if not args.mock:
        import storage
        if storage.volume() and root.is_relative_to(storage.STATE/"nano-eval"):
            root = storage.ROOT/"standalone"/root.relative_to(storage.STATE/"nano-eval")
            cfg["root"] = str(root)
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    if args.acceptance:
        root = Path(tempfile.mkdtemp(dir=root,prefix="accept-"))
        cfg["root"] = str(root)
        print("Acceptance directory",root,flush=True)
    if not args.mock:
        storage.route_evaluation(root,args.acceptance)
    lock = (root/"evaluation.lock").open("a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return EXIT["BUSY"]
    identity = environment.source()
    if args.resume and not (root/"status.json").exists():
        lock.close()
        raise ValueError("no evaluation to resume")
    if args.resume and (root/"status.json").exists():
        previous = lab.load(root/"status.json")
        if previous["identity"]!=data.digest([cfg,identity]):
            lock.close()
            raise ValueError("resume identity changed")
    session = Session(root,cfg,stages,identity,args.resume)
    session.state["profile_definition"] = cfg["profile_overrides"].get(cfg["selected"],environment.PROFILE["config"].get(cfg["selected"]))
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,interrupted)
    stack = ExitStack()
    try:
        if args.acceptance and not os.getenv("NANO_FULL_ACCEPTANCE"):
            session.checkpoint(dict(phase="self-test"))
            result = subprocess.run([sys.executable,str(HERE/"evaluate.py"),"--self-test"],capture_output=True,text=True,
                                    timeout=cfg["timeout"]["probe"])
            (root/"self-test.jsonl").write_text(result.stdout)
            cases = [json.loads(line) for line in result.stdout.splitlines()]
            session.state["regression"] = dict(count=len(cases),exit=result.returncode)
            data.require(result.returncode==0 and len(cases)>=48 and all(c["status"]=="PASS" for c in cases),
                         "offline regression failure: "+result.stderr)
        if args.mock:
            import simulation
            runner = simulation.prepare(session)
        else:
            session.checkpoint(dict(phase="preflight, build and inputs"))
            hw,config = environment.prepare(cfg,root,stages,identity,stack)
            captures = {}
            session.state["hardware"] = hw
            config["verified_model"] = True
            for key in ("baseline","candidate"):
                if cfg["mode"]!="quick" or cfg["smoke"]:
                    session.checkpoint(dict(phase="capture",side=key))
                    try:
                        name = config[key]["capture"]
                        if name in captures:
                            config[key].update({k:v for k,v in config["baseline"].items()
                                                if k in ("capture_index_sha256","capture_files","layer_ids_sha256")})
                        else:
                            captures[name] = environment.capture(config[key],root,Path(cfg["archive"]).expanduser(),stack)
                    except Exception as error:
                        if not cfg.get("exhaustive"):
                            raise
                        session.state.setdefault("capture_errors",{})[key] = str(error)
                        config[key]["capture_error"] = str(error)
                        import struct
                        ids = data.archive(Path(cfg["archive"]).expanduser(),8192)[0]
                        folder = Path(config[key]["capture"]).parent/"layer-input"
                        folder.mkdir(exist_ok=True)
                        (folder/"ids").write_bytes(struct.pack("<8193I",*ids,ids[-1]))
                        config[key].update(capture=str(folder),layer_ids_sha256=data.file_hash(folder/"ids"))
            session.state["models"] = {key:config[key] for key in ("baseline","candidate")}
            if config.get("quality_reference"):
                session.state["models"]["quality_reference"] = config["quality_reference"]
            runner = lab.Lab(config)
            runner.captures = captures
        session.attach(runner)
        code = session.pipeline()
        if args.acceptance:
            session.checkpoint(dict(phase="synthetic L4"))
            mock = root/"synthetic.json"
            data.write(mock,dict(root=str(root/"control"),mode="candidate",profile="B",
                                 calibration={m:[[40,40],[35,35]] for m in policy.METRICS}))
            subprocess.run([sys.executable,str(HERE/"evaluate.py"),"--mock","--config",str(mock)],
                           timeout=cfg["timeout"]["probe"],check=True)
            summary = lab.load(root/"control/mock/status.json")
            with records.unpack(Path(summary["report"]).parent) as folder:
                rows = lab.load(folder/"report.json")["rows"]
            formal = [r for r in rows if r["level"]==4]
            data.require(summary["mock"] and formal and all(r["status"]=="PASSED" for r in formal),"synthetic L4")
            session.state["synthetic_l4"] = dict(count=len(formal),report=summary["report"],status=summary["status"])
            data.require(environment.source()==identity,"source changed during acceptance")
            data.require(all(data.file_hash(p)==v for model in runner.all_models for p,v in model["artifacts"].items()
                             if p!=model["model"]),"build changed during acceptance")
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                probe.bind(("127.0.0.1",cfg["port"]))
            data.require(not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"]).strip(),
                         "GPU process still active")
            session.state["recovery"] = "GPU idle, loopback port released"
        if cfg["diagnostics"] and not cfg["mock"] and cfg["mode"]!="quick":
            session.state["diagnostics"] = [runner.diagnose(i) for i in (0,1)]
        return session.finish(code)
    except (InterruptedError,KeyboardInterrupt) as error:
        return session.finish("INTERRUPTED",str(error))
    except Exception as error:
        return session.finish("INVALID",f"{type(error).__name__}: {error}")
    finally:
        client._progress = None
        try:
            stack.close()
        finally:
            lock.close()

if __name__=="__main__":
    try:
        sys.exit(main())
    except (ValueError,TypeError,KeyError,OSError,subprocess.SubprocessError) as error:
        print(error,file=sys.stderr)
        sys.exit(EXIT["INVALID"])
