"""Deterministic small-scale exercise of the real controller, cache and comparison code."""
import json
from pathlib import Path
import struct
import tempfile

import client
import data
import lab
import policy

HERE = Path(__file__).resolve().parent

def prepare(session):
    cfg = session.cfg
    root = session.root/"results"
    root.mkdir(exist_ok=True)
    runner = lab.Lab.__new__(lab.Lab)
    runner.root = root
    runner.manifest = {"source":"synthetic","version":1}
    runner.models = [dict(mock=True,profile=side,server="mock",args=[],libraries="",slots=str(root),
                          model_sha256="0"*64,capture="synthetic",micro=str(HERE/"mock_server.py"),
                          vocab=32,hook="mock") for side in ("reference","candidate")]
    runner.answers = {f"{kind}-{n}":value[2] for kind,value in data.CASES.items() for n in (256,8192)}
    runner.read = lambda name: [1]*512 if name=="continuation" else dict(prompt=[1]*int(name.split("-")[-1]))
    runner.manifest["files"] = {"continuation":"mock"}
    with tempfile.TemporaryDirectory(dir=root) as temp:
        def exercise(control):
            result,_ = client.complete([1,2,3],8,control=control)
            return result
        session.state["loopback_check"] = client.isolated(runner.models[0],Path(temp),exercise)
    def execute(model,c,folder,stop):
        if c["mode"] in ("layer","op"):
            return lab.micro(model,c,folder)
        if c["mode"]=="quality" and c["n"]==256:
            return lab.Lab.execute(runner,model,c,folder,stop)
        if c["mode"]=="tool":
            return lab.Lab.execute(runner,model,c,folder,stop)
        if c["mode"]=="function":
            return dict(passed=policy.score(json.dumps(runner.answers[f"{c['kind']}-{c['n']}"]),
                                            runner.answers[f"{c['kind']}-{c['n']}"]))
        if c["mode"]=="quality":
            positions = [0,1]
            data.write(folder/"manifest.json",dict(vocab_size=32,positions=positions,fixed=positions))
            for i in positions:
                (folder/f"row-{i}.f32").write_bytes(struct.pack("<32f",*range(32)))
            return dict(logit_files={p.name:data.file_hash(p) for p in folder.glob("row-*.f32")})
        metric = c["metric"]
        goal = cfg["goals"].get(metric,10) if metric!="e2e" else 10
        if metric=="ttft":
            goal = c["target"] or 1
        if c["target"] is not None:
            goal = c["target"]
        multiplier = 1+.1*policy.direction(metric) if model["profile"]=="candidate" else 1-.1*policy.direction(metric)
        sample = {metric:goal*multiplier,"e2e":1 if metric!="e2e" else goal*multiplier,
                  "synthetic":True}
        if metric=="decode" and c["count"]==2048:
            sample["windows"] = [dict(tps=sample[metric]) for _ in range(2)]
        return sample
    def sample(c,index,repeat,stop=False):
        model = runner.models[index]
        key = lab.key_for(c,model,runner.manifest,repeat,stop)
        return lab.cached(root,key,lambda folder:execute(model,c,folder,stop))
    runner.sample = sample
    return runner
