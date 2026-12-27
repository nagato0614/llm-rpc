"""Re-tokenize recorded, non-reasoning material and fix the selected token IDs."""
import json
import re
from pathlib import Path
import statistics

import client
import data
import evaluate
import lab

CASES = {"request":(2048,128),"inspect":(4096,128),"implement":(512,512),
         "test":(512,128),"repair":(1024,256),"long":(1024,256)}


def material(path):
    inputs, outputs = [], []
    for line in path.open():
        event = json.loads(line)
        if event["type"]!="response_item":
            continue
        payload = event["payload"]
        if payload.get("type")=="message" and payload.get("role")=="user":
            inputs.extend(p["text"] for p in payload["content"] if p["type"]=="input_text")
        elif payload.get("type")=="function_call":
            outputs.append(json.loads(payload["arguments"]).get("cmd",""))
        elif payload.get("type")=="function_call_output":
            inputs.append(payload["output"])
    # Exclude diagnostic dumps and credentials from the replay corpus.
    sensitive = re.compile(r"(?i)bearer\s|sk-|api_key|password|token=|BEGIN .*KEY")
    inputs = [text for text in inputs if not sensitive.search(text)]
    outputs = [text for text in outputs if not sensitive.search(text)]
    return inputs,outputs


def create(folder,model,session):
    inputs, outputs = lab.load(session)
    def tokenize(text):
        return client.fetch("/tokenize",dict(content=text,add_special=False,parse_special=False))["tokens"]
    def collect(control):
        corpus = tokenize("\n".join(inputs+outputs))
        actions = tokenize("\n".join(outputs))
        data.require(len(corpus)>=61024 and len(actions)>=1536,"insufficient recorded material")
        cases = {}
        for i,(name,(n,count)) in enumerate(CASES.items()):
            offset = 0 if name=="long" else i*4096
            prefix = 60000 if name=="long" else 0
            prompt = corpus[offset:offset+prefix+n]
            fixed = actions[i*256:i*256+count]
            data.require(len(prompt)==prefix+n and len(fixed)==count,"replay lengths")
            cases[name] = dict(prompt=prompt,fixed=fixed,prefix=prefix)
        evaluate.replace(folder/"ids.json",cases)
        return {"ids_sha256":data.file_hash(folder/"ids.json")}
    return client.isolated(model,folder,collect,hook=False)


def run(folder,model,case,kind):
    ids, fixed, prefix = case["prompt"],case["fixed"],case["prefix"]
    def measure(control):
        hook = control if kind=="fixed" else None
        client.complete(ids[:40],128,control=hook)
        restored = {}
        if prefix:
            state = Path(model["slots"])
            previous = ids[:prefix]
            key = data.digest(dict(identity=model,prefix=client.token_hash(previous),format=1))
            if not (state/(key+".json")).exists():
                client.complete(previous,1,control=hook)
                client.snapshot(state,previous,model,True)
            restored = client.snapshot(state,previous,model,False)
        if kind=="fixed":
            result,tokens = client.complete(ids,len(fixed),prefix,fixed,control)
        else:
            result,tokens = client.complete(ids,len(fixed),prefix)
        data.require(result["cached"]==prefix,"replay cache")
        result.update(restored,matching_prefix=client.common(tokens,fixed))
        return result
    return client.isolated(model,folder,measure,hook=kind=="fixed")


def benchmark(folder,model,source):
    ids = lab.load(source/"ids.json")
    data.require(set(ids)==set(CASES),"replay cases")
    for name, case in ids.items():
        length, count = CASES[name]
        data.require(len(case["prompt"])==length+case["prefix"] and len(case["fixed"])==count,"replay count")
    results = {}
    for name,case in ids.items():
        for kind in ("fixed","natural"):
            values = []
            for i in range(3):
                key = data.digest([model,case,kind,i,data.file_hash(Path(__file__)),data.file_hash(Path(client.__file__))])
                for attempt in range(3):
                    try:
                        trial, _ = lab.cached(folder,key,lambda path:run(path,model,case,kind))
                    except (OSError,TimeoutError) as error:
                        if attempt==2:
                            results[name+"-"+kind] = dict(error=str(error),samples=values)
                            break
                    except (ValueError,RuntimeError) as error:
                        results[name+"-"+kind] = dict(error=str(error),samples=values)
                        break
                    else:
                        values.append(trial)
                        break
                if len(values)!=i+1:
                    break
            if len(values)!=3:
                evaluate.replace(folder/"results.json",results)
                continue
            results[name+"-"+kind] = dict(samples=values,median={k:statistics.median(v[k] for v in values)
                for k in ("prefill","decode","ttft","e2e","cached","matching_prefix")})
            evaluate.replace(folder/"results.json",results)
    data.require(all("error" not in item for item in results.values()),"incomplete replay measurements")
    return results
