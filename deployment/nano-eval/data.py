"""Offline fixtures. Only the explicit build command calls the isolated tokenizer."""
import argparse
import hashlib
import json
import random
import struct
from pathlib import Path

LENGTHS = (256, 8192, 100000, 250000, 500000)
SEED = 42
SAMPLING = dict(temperature=0, seed=SEED, ignore_eos=True)
SYSTEM = "影踏みの開発担当。最新仕様とテスト結果に基づいて修正する。"
TOOLS = [{"name": "check", "parameters": {"path": "string"}}]
# Aggregate response lengths only, in historical order.
COUNTS = [163,20933,152,764,474,7176,12177,3522,21507,542,6357,195,158,156,152,124,161,144,119,308,169,153,206,125,66,209,97,202,30,237,498,304,143,2897,362,174,108,2426,189,404,277,143,270,300,120,286,295,1974,476,553,152,188,261,302,277,1556,1839,149,4779,293,484,1007,939,512,154,435,1880]

def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()

def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()

def file_hash(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()

def token_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def archive(folder, n):
    raw = (folder/"prompt.u32le").read_bytes()
    meta = json.loads((folder/"prompt.json").read_text())
    require(len(raw)==2000000 and hashlib.sha256(raw).hexdigest()==meta["sha256"], "archive")
    ids = list(struct.unpack("<500000I", raw))
    tail = meta["suffix_tokens"]
    require(0 < tail < n, "suffix")
    return ids[:n-tail]+ids[-tail:], meta

CASES = {
    "code": ("""C++17 async: std::thread([&buf]{send(buf);}).detach(); return; // local buf
CUDA: kernel<<<1,32,0,s>>>(p); release_to_pool(p);
Python: counts[id]+=1 # two writers
A locks x then y; B locks y then x.
CMake: add_library(net net.cpp)
proto: int64 id=1;
diff: -send(int64_t) +send(int)
build: undefined reference send(long)
test: id=4294967296 got 0""", "寿命、競合、デッドロック、APIの原因を英語のキーでJSON回答。キー lifetime,race,deadlock,api の値は順に危険な変数、共有表、最初のロック組(xy)、狭い型。",
             dict(lifetime="buf",race="counts",deadlock="xy",api="int")),
    "jp": ("""要求R1 車載ECUは異常時停止。基本設計は排他必須。詳細設計は無施錠。APIは10msで失効。
@startuml
Ready --> Stop : fault
@enduml
状態表 fault→Ready。議事録でR1維持。変更履歴v2で期限を20msに改訂。試験は10ms期待。コールバックに局所参照を渡す。""",
           "最新の期限ms、異常遷移、必要な排他、参照の危険をJSONで ms,state,lock,risk に回答。lockは真偽、riskは寿命を英語1語。",
           dict(ms=20,state="Stop",lock=True,risk="lifetime")),
    "agent": ("""user: 旧仕様はtick=30。assistant: edit loop.js
diff -tick=20 +tick=30
tool build: missing export step
assistant: export step
tool test: expected 60 got 30
user: 新仕様は60。loop.jsだけ修正して再テスト。""",
              "次のツール呼出しをJSONで tool,path,tick,after に回答。toolはedit、afterはtest。",
              dict(tool="edit",path="loop.js",tick=60,after="test")),
    "game": ("""影踏み。固定30Hz、着地時に通過IDごとに加点。リプレイはseedと入力列を保存。巻戻しでNPC乱数と得点を復元。編集したステージのhashを照合。旧save v1はNPCなし。変更: 60Hz、v2でNPC追加。自動テストは再生と巻戻し後のhash一致。""",
             "120tickの秒数、保存版、乱数復元の要否、比較対象をJSONで seconds,version,rng,check に回答。rngは真偽。",
             dict(seconds=2,version=2,rng=True,check="hash")),
    "mixed": ("切替診断", "JSONで mode を mixed と回答", dict(mode="mixed")),
    "local": ("同一キューの追跡", "JSONで mode を local と回答", dict(mode="local")),
}
SEARCH = ["AX7 v1 rate=3", "AX7 v2 rate=5", "AXI7 v9 rate=90", "AX7 count=12", "AX7 v3 rate=7"]
CASES["search"] = ("", "AX7 JSON version,total=rate*count", dict(version=3,total=84))

def record(rng, i, kind):
    x, y = rng.sample(range(1, 65536), 2)
    lines = [f"auto shard_{i} = dispatch({x}, {y}); // epoch {i}",
             f"試験{i}で車速{x}、電圧{y}を検出。異常時は再起動。",
             f"Ledger {i}: shipment {x} arrived at berth {y}.",
             json.dumps({"job":i,"port":x,"retry":y}),
             f"{i} {x/17:.4f} {y**2}",
             f"Field note {i}: plot {x} has {y} seedlings.",
             f"queue[7] event {i}: offset={x} block={y}"]
    if kind=="local":
        return lines[-1]
    if kind=="mixed":
        return lines[i%6]
    return lines[rng.choice({"code":[0,0,3,2],"jp":[1,1,1,3],"game":[0,1,3],"agent":[0,2,3],"search":[1,2,4]}[kind])]

def fixture(kind, n, tokenize):
    body, task, answer = CASES[kind]
    rng = random.Random(SEED)
    ids = tokenize(body+"\n", True)
    tail = tokenize("\n"+task+"\n", False)
    marks = [tokenize("\n"+s+"\n", False) for s in SEARCH] if kind=="search" else []
    end = n-len(tail)
    positions = [len(ids),n//4,n//2,3*n//4,end-len(marks[-1])] if marks else []
    if marks:
        # Preserve the last marker and task even with a byte-level tokenizer.
        positions[3] = min(positions[3],positions[4]-len(marks[3]))
    index = 0
    for pos, marker in [*zip(positions,marks),(end,tail)]:
        require(len(ids)<=pos,"fixture too short")
        while len(ids)<pos:
            block = tokenize("\n".join(record(rng,i,kind) for i in range(index,index+32))+"\n",False)
            require(block,"empty block")
            index += 32
            ids.extend(block[:pos-len(ids)])
        ids.extend(marker)
    require(len(ids)==n,"length")
    return dict(prompt=ids,positions=positions,task=task,token_sha256=token_hash(ids)), answer

def response_sizes():
    sizes = [n*100000//sum(COUNTS) for n in COUNTS]
    for i in range(100000-sum(sizes)):
        sizes[i]+=1
    return sizes

def workload(tokenize,smoke=False):
    sizes = [64,64] if smoke else response_sizes()
    history = tokenize(SYSTEM+"\n"+encode(TOOLS).decode()+"\n",True)
    root = history[:]
    turns = []
    rng = random.Random(SEED)
    offset = 0
    for i,size in enumerate(sizes):
        change = "compress" if i in (28,51) else "edit" if i==17 else "append"
        if change=="compress":
            history = root+tokenize("要約: v2、60Hz、NPC、旧save移行。\n",False)
        elif change=="edit":
            history = history[:-128]+tokenize("訂正: 60Hzに変更。\n",False)
        call = {"name":"check","path":f"stage{i}.js"}
        result = f"test {i}: "+("FAIL seed mismatch" if i%4==0 else "OK")
        history.extend(tokenize(f"\nuser: replay {i}\nassistant: {encode(call).decode()}\ntool: {result}\nassistant:",False))
        # Synthetic source and tool observations extend the evolving history.
        target = (256+256*i) if smoke else min(119317,3871+1800*i)
        if change=="compress":
            target = len(history)+4096
        while len(history)<target:
            block = tokenize("\n".join(record(rng,j,"game") for j in range(offset,offset+64))+"\n",False)
            require(block,"empty history")
            history.extend(block[:target-len(history)])
            offset+=64
        output = []
        while len(output)<size:
            block = tokenize("\n".join(record(rng,j,"game") for j in range(offset,offset+64))+"\n",False)
            require(block,"empty continuation")
            output.extend(block[:size-len(output)])
            offset+=64
        turns.append(dict(prompt=history[:],fixed=output,change=change,call=call,result=result,
                          input_sha256=token_hash(history),fixed_sha256=token_hash(output)))
        history.extend(output)
    return turns

def prefix(turns, limit):
    require(limit in (128,1000,4000,16000,100000),"workload size")
    for turn in turns:
        if not limit:
            break
        part = turn["fixed"][:limit]
        limit -= len(part)
        yield dict(turn,fixed=part,fixed_sha256=token_hash(part))
    require(limit==0,"incomplete workload")

def write(path, obj):
    with path.open("xb") as stream:
        stream.write(encode(obj))

def build(out, source, tokenize, identity, lengths=LENGTHS, kinds=None, work=True, smoke=False):
    out.mkdir(mode=0o700)
    answers = {}
    manifest = {}
    for kind in kinds or ("archive",*CASES):
        for n in lengths:
            name = f"{kind}-{n}"
            if kind=="archive":
                ids,meta = archive(source,n)
                case = dict(prompt=ids,source=meta,token_sha256=token_hash(ids))
                answers[name] = "OCHRE-782"
            else:
                case,answers[name] = fixture(kind,n,tokenize)
            manifest[name] = digest(case)
            write(out/(name+".json"),case)
    if work:
        turns = workload(tokenize,smoke)
        manifest["work"] = digest(turns)
        require(sum(len(t["fixed"]) for t in turns)==(128 if smoke else 100000),"workload length")
        write(out/"work.json",turns)
    write(out/"answers.json",answers)
    write(out/"manifest.json",dict(seed=SEED,system=SYSTEM,tools=TOOLS,sampling=SAMPLING,
          initial="empty",source="synthetic + benchmark-long.py + requests.json counts",
          tokenizer=identity,generator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          files=manifest,answers=digest(answers)))

if __name__=="__main__":
    from client import fetch
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("archive",type=Path)
    parser.add_argument("--model-sha256",required=True)
    parser.add_argument("--kind",choices=["all","archive"],default="all")
    args = parser.parse_args()
    require(len(args.model_sha256)==64,"model hash")
    if args.kind=="archive":
        ids,meta = archive(args.archive,500000)
        write(args.out,dict(prompt=ids,source=meta))
        raise SystemExit
    require(__import__("sys").platform=="linux","Linux only")
    build(args.out,args.archive,lambda s,b:fetch("/tokenize",dict(content=s,add_special=b,parse_special=False))["tokens"],args.model_sha256)
