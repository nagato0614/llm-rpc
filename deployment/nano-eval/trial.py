"""Recalculate a generation-limited trial from retained evidence without inference."""
import json
import sys
import subprocess
from pathlib import Path
import evaluate
import re

import data
import lighthouse


def audit(folder):
    rows = json.loads((folder/"usage.json").read_text())
    ids = set()
    data.require(rows and rows[0]["cached"]==0,"initial cache")
    for row in rows:
        data.require(row["id"] not in ids and row["input"]+row["generated"]<=100000,
                     "duplicate request or context limit")
        ids.add(row["id"])
        timing = row["timings"]
        data.require(timing["cache_n"]==row["cached"] and timing["prompt_n"]+row["cached"]==row["input"]
                     and timing["predicted_n"]==row["generated"] and row["e2e"]>0
                     and 0<row["ttft"]<=row["e2e"],"request timing")
    data.require(sum(r["generated"] for r in rows)==lighthouse.LIMIT,"generation total")
    events = [json.loads(line) for line in (folder/"v0/events.jsonl").read_text().splitlines()]
    data.require(sum(e["type"]=="thread.started" for e in events)==1 and
                 events[-1]["type"]=="turn.failed" and any("max_output_tokens" in e.get("message","") for e in events),
                 "limit evidence")
    source = (folder/"server.log").read_text()
    timings = re.findall(r"task (\d+) \|\s*(prompt eval|eval) time\s*=\s*([\d.]+) ms /\s*(\d+) tokens",source)
    data.require(len(timings)==2*len(rows),"server request count")
    seen = set()
    for index,row in enumerate(rows):
        pre,dec = timings[2*index:2*index+2]
        data.require(pre[0]==dec[0] and pre[0] not in seen and pre[1]=="prompt eval" and dec[1]=="eval",
                     "server ID")
        seen.add(pre[0])
        timing = row["timings"]
        data.require(int(pre[3])==timing["prompt_n"] and int(dec[3])==row["generated"] and
                     abs(float(pre[2])-timing["prompt_ms"])<.02 and abs(float(dec[2])-timing["predicted_ms"])<.02,
                     "server totals")
    evidence = json.loads((folder/"isolation.json").read_text())
    current = lighthouse.verify()
    data.require(all(evidence[k]==v for k,v in current.items()),"changed assets")
    for file in ("REQUIREMENTS.md","index.html"):
        data.require(data.file_hash(folder/"work"/file)==current["assets"][file],"changed inputs")
    source = folder/"v0/interrupted-index.js"
    data.require(data.file_hash(source)==data.file_hash(folder/"work/index.js"),"submission hash")
    grade = folder/"interrupted"
    saved = json.loads((grade/"grade.json").read_text())
    st = json.loads((grade/"st.json").read_text())
    data.require(saved["sha256"]==data.file_hash(source)==data.file_hash(grade/"index.js") and
                 saved["st_sha256"]==data.file_hash(grade/"st.json") and st["count"]==len(st["results"])==32
                 and saved["passed"]==sum(r["ok"] for r in st["results"]),"ST evidence")
    return dict(requests=rows,versions=[],passed=False,limit="200000",partial_st=saved["passed"],
                submitted=False,request_elapsed=sum(r["e2e"] for r in rows),files={name:data.file_hash(folder/name)
                for name in ("isolation.json","usage.json","server.log","v0/events.jsonl","v0/interrupted-index.js",
                             "interrupted/grade.json","interrupted/st.json")})


def recount(run,folder):
    summary = json.loads((run/"summary.json").read_text())
    event = summary["stages"]["L5-C"]
    data.require(event["status"]=="計測FAIL" and (run/"L5-C.error").read_text()=="Codex exit 1","original status")
    result = audit(folder)
    result["elapsed"] = event["end"]-event["start"]
    result["scope"] = "stage including setup and cleanup"
    result["origin"] = summary["id"]
    result["source"] = summary["source"]
    result["original_stage"] = event
    evaluate.replace(run/"L5-C-audit.json",result)
    return result


def git_source(commit,name):
    repo = Path(__file__).resolve().parents[2]
    return subprocess.check_output(["git","-C",str(repo),"show",commit+":deployment/nano-eval/"+name])


def reusable(root,source,model):
    for path in sorted((root/"runs").glob("*/L5-C-audit.json"),reverse=True):
        prior = json.loads(path.read_text())
        old = prior["source"]
        if old["profiles"]!=source["profiles"] or old["status"] or source["status"]:
            continue
        names = ("client.py","data.py","policy.py","sampler.cpp","probe.cpp","layer_build.py")
        if any(old["code"][n]!=source["code"][n] for n in names):
            continue
        previous_setup = git_source(old["commit"],"environment.py")
        setup = Path(__file__).with_name("environment.py").read_bytes()
        if previous_setup.split(b"def prepare(",1)[0]!=setup.split(b"def prepare(",1)[0]:
            continue
        # Only the handling of the already-completed turn may have changed.
        code = git_source(old["commit"],"lighthouse.py")
        current = Path(lighthouse.__file__).read_bytes()
        cutoff = b"                data.require(not server.error and code==0 and server.rows"
        if cutoff not in code or cutoff not in current:
            continue
        pre = current.split(b"                generated = sum(r[",1)[0]
        if pre!=code.split(cutoff,1)[0].replace(b"                        break\n                if server.error",b"                        code = 124\n                if server.error"):
            continue
        if code.split(cutoff,1)[1]!=current.split(cutoff,1)[1]:
            continue
        for folder in (root/"objects").glob("partial-*"):
            if not (folder/"interrupted/grade.json").exists() or not (folder/"usage.json").exists():
                continue
            if data.file_hash(folder/"usage.json")!=prior["files"]["usage.json"]:
                continue
            audited = audit(folder)
            if audited["files"]!=prior["files"]:
                continue
            loaded = json.loads((folder/"loaded.json").read_text())
            if any(str(Path(name).resolve()) not in loaded for name in model["expected"]):
                continue
            return prior
    return None


if __name__=="__main__":
    result = recount(Path(sys.argv[1]),Path(sys.argv[2]))
    print(json.dumps({key:result[key] for key in ("origin","limit","partial_st","elapsed","request_elapsed")}))
