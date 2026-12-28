"""Exhaustive evaluation. Failures are recorded per stage and never used as stop gates."""
import argparse
import csv
import html
import fcntl
import json
import os
from pathlib import Path
import subprocess
import socket
import sys
import time
import uuid

import data
import environment
import evaluate
import history
import lab
import lighthouse
import policy
import replay
import reporting
import stages
import storage
import records
import trial

HERE = Path(__file__).resolve().parent
ROOT = Path.home()/".local/state/nano-full"
OPTIONS = ["--mode","candidate","--change","prefill100","--profile","B","--foreground"]
CONFIG = dict(build={"relink":{"NANO_PREFILL_SHORTCUT":"1"}},root=str(ROOT/"formal"))
NAMES = ("self-test","L5-A","isolation","acceptance","L5-C","L5-B","L0-L4")


def export_session(session_id=None):
    source = history.find(session_id)
    record = history.extract(source)
    return dict(session=record,replay=replay.material(source))


def hashes(*names):
    return {name:data.file_hash(HERE/name) for name in names}


def history_run(root):
    source = lab.load(root/"history.json")
    timing = history.journal(source["start"],source["end"])
    result = history.aggregate(source,timing)
    evaluate.replace(root/"history-report.json",result)
    return result


def plan(args):
    _,cfg = evaluate.options(OPTIONS+["--dry-run"])
    cases = policy.stages(cfg)
    print(json.dumps(dict(scope="full",force=args.force,stages=NAMES,cases=cases,
               reason="force" if args.force else "validate per-sample dependency keys and hashes before reuse",
               limits={"input":100000,"repeats":3,"repairs":5,"tokens":200000,"seconds":10800}),indent=2))
    return 0


class Run:
    def __init__(self,args):
        self.args = args
        self.id = uuid.uuid4().hex
        self.root = ROOT/"runs"/self.id
        self.root.mkdir(parents=True)
        self.store = stages.Store(ROOT/"objects",self.id,args.force)
        self.source = environment.source()
        self.summary = dict(id=self.id,start=time.time(),commit=self.source["commit"],source=self.source,
                            path=str(self.root),command="./evaluate-nano.sh --full",stages={},complete=False,
                            decision="未完了")
        self.config = dict(CONFIG)
        if args.force:
            self.config["root"] = str(storage.prepare_force(self.id) if storage.volume() else self.root/"formal")
        evaluate.replace(self.root/"config.json",self.config)
        self.publish()

    def publish(self):
        self.summary["end"] = time.time()
        mount = storage.volume()
        if mount:
            self.summary["path"] = str(self.root.resolve())
            self.summary["storage"] = str(mount)
            live = Path(self.config["root"])/"prefill100/status.json"
            if live.exists():
                status = lab.load(live)
                if status.get("settings",{}).get("run_id")==self.id:
                    evaluate.replace(self.root/"formal-status.json",status)
        evaluate.replace(self.root/"summary.json",self.summary)
        text = reporting.render(lab.load(self.root/"summary.json"))
        path = self.root/"CHAT_REPORT.md"
        temp = self.root/"report.tmp"
        temp.write_text(text)
        temp.replace(path)
        html_tmp = self.root/"report-html.tmp"
        html_tmp.write_text('<!doctype html><html lang="ja"><meta charset="utf-8"><title>Nano評価</title>'
                            '<style>body{max-width:80ch;margin:auto;font:16px/1.65 system-ui}pre{white-space:pre-wrap}</style>'
                            '<pre>'+html.escape(text)+'</pre></html>')
        html_tmp.replace(self.root/"report.html")
        evaluate.replace(ROOT/"latest.json",dict(run=self.id,path=str(self.root)))
        with (self.root/"stages.tmp").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(("stage","status","action","start","end","exit","origin","key","reason"))
            for name,row in self.summary["stages"].items():
                writer.writerow([name]+[row.get(k) for k in ("status","action","start","end","exit","origin","key","reason")])
        (self.root/"stages.tmp").replace(self.root/"stages.csv")

    def stage(self,name,fn):
        row = self.summary["stages"][name] = dict(start=time.time(),status="RUNNING",action="new")
        self.publish()
        print(name,"start",flush=True)
        try:
            if name in ("acceptance","L0-L4","L5-B","L5-C"):
                self.wait_gpu()
            exit_code = fn(row)
            row.update(exit=exit_code,status="PASS" if exit_code==0 else "FAIL")
        except Exception as error:
            row.update(status="計測FAIL",exit=20,reason=type(error).__name__)
            (self.root/(name+".error")).write_text(str(error))
        finally:
            row["end"] = time.time()
            self.publish()
            print(name,row["status"],flush=True)

    def wait_gpu(self):
        deadline = time.monotonic()+10800
        while True:
            busy = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],timeout=20)
            if not busy.strip():
                return
            data.require(time.monotonic()<deadline,"GPU wait limit")
            time.sleep(30)

    def command(self,row,flags,formal=False):
        env = dict(os.environ,NANO_FULL_ACCEPTANCE="1")
        if formal:
            env["NANO_FULL_ID"] = self.id
        row["command"] = flags
        with (self.root/(flags[0][2:]+".log")).open("w") as stream:
            result = subprocess.run([sys.executable,str(HERE/"evaluate.py"),*flags],env=env,
                                    stdout=stream,stderr=subprocess.STDOUT)
        return result.returncode

    def acceptance(self,row):
        names = ["acceptance.json","evaluate.py","client.py","policy.py","data.py","environment.py","lab.py",
                 "attention.py","attention.cu","layer_build.py","probe.cpp","sampler.cpp","simulation.py"]
        inputs = [hashes(*names),self.source["profiles"]]
        def run(folder):
            code = self.command(row,["--acceptance","--foreground"])
            log = (self.root/"acceptance.log").read_text()
            line = next(line for line in log.splitlines() if line.startswith("Acceptance directory "))
            root = Path(line.split(" ",2)[2])
            status = lab.load(root/"status.json")
            report = Path(status["report"])
            data.require(status.get("recovery") and records.exists(report.parent),"incomplete acceptance")
            return dict(exit=code,report=str(report),hash=records.report_hash(report))
        value,metadata,_ = self.store.get("acceptance",inputs,run)
        data.require(records.report_hash(Path(value["report"]))==value["hash"],"acceptance changed")
        row.update(metadata)
        return value["exit"]

    def history(self,row):
        record = history_run(ROOT)
        if self.args.analyze_session not in (None,"auto"):
            data.require(record["id"]==self.args.analyze_session,"session mismatch")
        if self.args.since or self.args.until:
            start = history.timestamp(self.args.since) if self.args.since else record["start"]
            end = history.timestamp(self.args.until) if self.args.until else record["end"]
            record = history.window(record,start,end)
        self.summary["history"] = record["summary"]
        self.summary["history_id"] = record["id"]
        self.summary["history_start"] = record["start"]
        self.summary["history_end"] = record["end"]
        evaluate.replace(self.root/"history.json",record)
        with (self.root/"requests.tmp").open("w") as stream:
            writer = csv.DictWriter(stream,fieldnames=record["requests"][0].keys())
            writer.writeheader()
            writer.writerows(record["requests"])
        (self.root/"requests.tmp").replace(self.root/"requests.csv")
        return 0

    def isolation(self,row):
        info = lighthouse.verify()
        folder = storage.runtime_dir() if storage.volume() else self.root/"probe"
        marker = lighthouse.isolate(folder)
        info["probe"] = data.digest(marker)
        evaluate.replace(self.root/"isolation.json",info)
        return 0

    def formal(self,row):
        code = self.command(row,OPTIONS+["--config",str(self.root/"config.json")],True)
        status = lab.load(Path(self.config["root"])/"prefill100/status.json")
        data.require(status["settings"]["run_id"]==self.id,"wrong run")
        with records.unpack(Path(status["report"]).parent) as folder:
            report = lab.load(folder/"report.json")
        self.summary.update(rows=report["rows"],samples=report.get("samples",[]),
                            formal_complete=report.get("complete",False),adoption=report.get("adoption",False))
        for sample in self.summary["samples"]:
            path = Path(self.config["root"])/"prefill100/results"/sample["cache_key"]
            with records.unpack(path) as folder:
                data.require(data.file_hash(folder/"result.json")==sample["sha256"],"sample changed after collection")
        if not self.summary["formal_complete"]:
            row["reason"] = "計測未完了"
        return code

    def setup_model(self):
        _,cfg = evaluate.options(OPTIONS+["--config",str(self.root/"config.json")])
        cfg.update(exhaustive=True,run_id=self.id,retry=2)
        policy.configure(cfg)
        root = Path(self.config["root"])/"development"
        root.mkdir(parents=True,exist_ok=True)
        hardware = environment.preflight(cfg,root)
        identity = dict(profiles=self.source["profiles"],driver=hardware["driver"],gpu=hardware["gpu"],
                        code=hashes("sampler.cpp","probe.cpp","layer_build.py","layer.h","layer_cache.inc","layer_context.inc"))
        return environment.model(cfg,root,"B",identity,False)

    def replay(self,row):
        model = self.setup_model()
        inputs = ROOT/"replay-input.json"
        dependencies = [model,data.file_hash(inputs),hashes("replay.py","client.py")]
        _,info,source = self.store.get("ids",dependencies,lambda path:replay.create(path,model,inputs))
        with records.unpack(source) as folder:
            results,info,_ = self.store.get("replay",[info["key"],data.file_hash(folder/"ids.json")],
                                           lambda path:replay.benchmark(path,model,folder))
        row.update(info)
        evaluate.replace(self.root/"replay.json",results)
        return 0

    def agent(self,row):
        model = self.setup_model()
        dependencies = [model,lighthouse.verify(),hashes("lighthouse.py","client.py")]
        if not self.args.force:
            prior = trial.reusable(ROOT,self.source,model)
            if prior:
                self.summary["agent"] = prior
                row.update(origin=prior["origin"],key=data.digest(prior["files"]),action="reuse",
                           reason="生成上限の計数を再集計、ST参考")
                return 1
        result,info,_ = self.store.get("lighthouse",dependencies,lambda path:storage.collect_agent(path,lambda work:lighthouse.develop(work,model)))
        row.update(info)
        self.summary["agent"] = result
        if result.get("limit"):
            row["reason"] = "打ち切り "+result["limit"]
        return int(not result["passed"])

    def recovery(self,row):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            probe.bind(("127.0.0.1",policy.DEFAULT["port"]))
        return 0

    def execute(self):
        tasks = {"self-test":lambda row:self.command(row,["--self-test"]),
                 "acceptance":self.acceptance,
                 "L5-A":self.history,"isolation":self.isolation,"L0-L4":self.formal,
                 "L5-B":self.replay,"L5-C":self.agent}
        selected = NAMES if self.args.full else [name for name,enabled in
                    (("L5-A",self.args.analyze_session),("isolation",self.args.verify_isolation),
                     ("L5-B",self.args.replay),("L5-C",self.args.agent_bench)) if enabled]
        for name in selected:
            self.stage(name,tasks[name])
        states = self.summary["stages"]
        if self.args.full:
            self.stage("recovery",self.recovery)
        self.summary["complete"] = all(s["status"]!="計測FAIL" for s in states.values()) and (
            not self.args.full or self.summary.get("formal_complete",False))
        passed = self.summary["complete"] and all(s["exit"]==0 for s in states.values())
        self.summary["decision"] = "PASS" if passed else "FAIL"
        self.publish()
        if records.enabled(self.root):
            records.pack(self.root)
            print(records.archive_path(self.root),flush=True)
        else:
            print(self.root/"CHAT_REPORT.md",flush=True)
        return int(not passed)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--force",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--analyze-session",nargs="?",const="auto")
    parser.add_argument("--monitor",action="store_true")
    parser.add_argument("--since")
    parser.add_argument("--until")
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--agent-bench",choices=["lighthouse"])
    parser.add_argument("--verify-isolation",action="store_true")
    parser.add_argument("--compare",nargs=2)
    parser.add_argument("--receive-history",action="store_true",help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.dry_run:
        return plan(args)
    if args.resume:
        args.full = True
    if args.monitor:
        storage.validate()
        folder = Path(lab.load(ROOT/"latest.json")["path"])
        with records.unpack(folder) as path:
            print((path/"CHAT_REPORT.md").read_text())
            summary = lab.load(path/"summary.json")
            status = Path(lab.load(path/"config.json")["root"])/"prefill100/status.json"
        if status.is_file():
            state = lab.load(status)
            if state["settings"].get("run_id")==summary["id"]:
                print(json.dumps({k:state.get(k) for k in ("current","completed","remaining","elapsed_s")},ensure_ascii=False))
        return 0
    if args.compare:
        for run in args.compare:
            data.require(uuid.UUID(run).hex==run,"run ID")
            with records.unpack(ROOT/"runs"/run) as folder:
                record = lab.load(folder/"summary.json")
            print(json.dumps({k:record.get(k) for k in ("id","decision","history","agent")},ensure_ascii=False))
        return 0
    if sys.platform!="linux":
        parser.error("Linux required")
    os.umask(0o077)
    ROOT.mkdir(parents=True,exist_ok=True)
    lock = (ROOT/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    storage.validate()
    if args.receive_history:
        archive = json.load(sys.stdin)
        evaluate.replace(ROOT/"history.json",archive["session"])
        evaluate.replace(ROOT/"replay-input.json",archive["replay"])
    return Run(args).execute()
