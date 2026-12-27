"""Retain counts and provenance only. Never export conversation text or reasoning."""
from datetime import datetime
import json
import re
from pathlib import Path
import subprocess
import sys
import statistics

import data


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z","+00:00")).timestamp()


def find(session_id=None):
    base = Path.home()/".codex/sessions"
    matches = []
    for path in base.rglob("rollout-*.jsonl"):
        if session_id and not path.stem.endswith(session_id):
            continue
        with path.open() as stream:
            meta = json.loads(next(stream))["payload"]
        if meta.get("model_provider")=="lan_llm" and (session_id or Path(meta["cwd"]).name=="toudai"):
            matches.append(path)
    if len(matches)>1 and not session_id:
        matches = [path for path in matches if len(extract(path)["rows"])>1]
    if len(matches)!=1:
        raise ValueError(f"session candidates: {len(matches)}")
    return matches[0]


def extract(path):
    rows, commands, seen, intervals = [], [], set(), []
    pending = []
    totals = [0,0,0]
    start = end = None
    with path.open() as stream:
        for raw in stream:
            event = json.loads(raw)
            payload = event["payload"]
            kind = payload.get("type")
            if event["type"]=="session_meta":
                session = payload["id"]
                start = timestamp(payload["timestamp"])
            elif kind=="task_complete":
                end = timestamp(event["timestamp"])
            elif kind=="item_completed":
                item = payload["item"]
                if item["type"]!="CommandExecution":
                    continue
                command = " ".join(item["command"]) if isinstance(item["command"], list) else item["command"]
                output = item.get("aggregated_output","")
                read = bool(re.search(r"\b(cat|sed|rg|head|tail|wc)\b",command))
                write = bool(re.search(r"apply_patch|writeFile|write_text|\b(cp|mv|tee)\b|>\s*index.js|sed -i",command))
                test = bool(re.search(r"\b(node|playwright|test|run_st)\b",command))
                phase = "edit" if write else "test" if test else "read" if read else "other"
                sha = data.digest(output) if read and output else None
                repeated = sha in seen
                if sha:
                    seen.add(sha)
                begin, finish = payload["started_at_ms"]/1000,payload["completed_at_ms"]/1000
                data.require(begin<=finish,"negative duration")
                intervals.append((begin,finish))
                commands.append(dict(id=item["id"],start=begin,end=finish,exit=item.get("exit_code"),
                                     read=read,write=write,test=test,repeated=repeated,phase=phase,
                                     output_hash=sha,command_bytes=len(command.encode())))
                pending.append(phase)
            elif kind=="token_count" and payload.get("info"):
                info = payload["info"]
                last = info["last_token_usage"]
                total = info["total_token_usage"]
                keys = ("input_tokens","cached_input_tokens","output_tokens")
                values = [last[k] for k in keys]
                current = [total[k] for k in keys]
                if current==totals:
                    continue
                data.require([a+b for a,b in zip(totals,values)]==current,"missing token event")
                totals = current
                inp, cached, generated = values
                data.require(0<=cached<=inp and generated>0,"invalid usage")
                reasoning = last.get("reasoning_output_tokens",0)
                data.require(0<=reasoning<=generated,"reasoning usage")
                request_end = commands[-len(pending)]["start"] if pending else timestamp(event["timestamp"])
                rows.append(dict(index=len(rows),end=request_end,input=inp,cached=cached,
                                 generated=generated,reasoning=reasoning,unknown=generated-reasoning,
                                 phase=pending[-1] if pending else "answer",commands=len(pending)))
                pending.clear()
    data.require(rows and start and end and start<end and not pending,"incomplete session")
    duration, previous = 0, start
    for begin, finish in sorted(intervals):
        duration += max(0,finish-max(previous,begin))
        previous = max(previous,finish)
    return dict(id=session,sha256=data.file_hash(path),start=start,end=end,rows=rows,commands=commands,
                tool_s=duration)


def journal(start,end):
    args = ["journalctl","--user","-u","nano-fast.service","--since",f"@{int(start)}",
            "--until",f"@{int(end)+1}","-o","json","--no-pager"]
    events = subprocess.check_output(args,timeout=90).splitlines()
    tasks = {}
    for raw in events:
        event = json.loads(raw)
        match = re.search(r"task (\d+) \|\s*(prompt eval|eval) time\s*=\s*([\d.]+) ms /\s*(\d+) tokens",event["MESSAGE"])
        if not match:
            continue
        task, kind, ms, tokens = match.groups()
        key = event["_PID"]+":"+task
        record = tasks.setdefault(key,dict(task=key))
        field = "prefill" if kind=="prompt eval" else "decode"
        data.require(field not in record,"duplicate server timing")
        record[field] = float(ms)/1000
        record[field+"_tokens"] = int(tokens)
        record["end"] = int(event["__REALTIME_TIMESTAMP"])/1e6
    return list(tasks.values())


def aggregate(session, timings):
    rows = session["rows"]
    data.require(len(rows)==len(timings),"server request count mismatch")
    data.require(len({t["task"] for t in timings})==len(rows),"duplicate task")
    samples = []
    previous = session["start"]
    for row,timing in zip(rows,timings):
        data.require(timing["decode_tokens"]==row["generated"] and abs(row["end"]-timing["end"])<3,"time/token alignment")
        data.require(timing["prefill"]>0 and timing["decode"]>0,"invalid durations")
        data.require(timing["end"]>previous and timing["end"]<=session["end"]+3,"timing order")
        previous = timing["end"]
        sample = dict(row,**timing)
        sample["codex_end"] = row["end"]
        sample.update(new=row["input"]-row["cached"],prefill_tps=timing["prefill_tokens"]/timing["prefill"],
                      decode_tps=row["generated"]/timing["decode"],server_s=timing["prefill"]+timing["decode"])
        samples.append(sample)
    totals = {k:sum(r[k] for r in samples) for k in ("input","cached","new","generated","unknown","reasoning","prefill","decode","prefill_tokens")}
    data.require(totals["new"]==totals["prefill_tokens"],"prefill token mismatch")
    totals["largest"] = max(r["generated"] for r in samples)
    totals["largest_edit"] = max((r["generated"] for r in samples if r["phase"]=="edit"),default=0)
    total = totals["generated"]
    elapsed = session["end"]-session["start"]
    totals.update(elapsed=elapsed,efficiency=total/elapsed,decode_tps=total/totals["decode"],
                  prefill_tps=totals["prefill_tokens"]/totals["prefill"],reuse=totals["cached"]/totals["input"],
                  tool_s=session["tool_s"],requests=len(rows),tools=len(session["commands"]))
    for key in ("read","write","test","repeated"):
        totals[key] = sum(c[key] for c in session["commands"])
    totals["failed"] = sum(c["exit"] not in (0,None) for c in session["commands"])
    totals["test_failed"] = sum(c["test"] and c["exit"] not in (0,None) for c in session["commands"])
    totals["phases"] = {p:sum(r["generated"] for r in samples if r["phase"]==p) for p in set(r["phase"] for r in samples)}
    for field in ("prefill_tps","decode_tps","prefill","decode","server_s"):
        values = sorted(s[field] for s in samples)
        quantiles = statistics.quantiles(values,n=100,method="inclusive") if len(values)>1 else values*99
        totals[field+"_stats"] = dict(n=len(values),p50=quantiles[49],p95=quantiles[94],p99=quantiles[98],maximum=values[-1])
    return dict(summary=totals,requests=samples,id=session["id"],start=session["start"],end=session["end"],
                source=session["sha256"],commands=session["commands"])


def window(record,start,end):
    data.require(record["start"]<=start<end<=record["end"],"outside session")
    rows = [dict(r,end=r.get("codex_end",r["end"])) for r in record["requests"]
            if start<=r.get("codex_end",r["end"])<=end]
    data.require(rows,"empty period")
    commands = [c for c in record["commands"] if start<=c["start"] and c["end"]<=end]
    previous = start
    duration = 0
    for command in sorted(commands,key=lambda c:c["start"]):
        duration += max(0,command["end"]-max(previous,command["start"]))
        previous = max(previous,command["end"])
    source = dict(id=record["id"],sha256=record["source"],start=start,end=end,
                  rows=rows,commands=commands,tool_s=duration)
    selected = {r["task"] for r in rows}
    timings = [{k:r[k] for k in ("task","end","prefill","decode","prefill_tokens","decode_tokens")}
               for r in record["requests"] if r["task"] in selected]
    return aggregate(source,timings)


if __name__=="__main__":
    path = find(sys.argv[1] if len(sys.argv)>1 else None)
    print(json.dumps(extract(path),allow_nan=False))
