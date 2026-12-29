"""Install verified overlays and check the live Linux Nano process."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent/"nano-mac-rpc"
DATA = json.loads(Path(__file__).with_suffix(".json").read_text())
BASE = ROOT/"fast-runtime/bin"
OUT = ROOT/"profiles"
FILES = DATA["artifacts"]
LAYERS = {"A": [], "B": ["overlap-libs","trial2"], "C": ["overlap-libs","trial2"],
          "D": ["overlap-mask","overlap-libs","overlap-score"]}
LAYERS["F"] = LAYERS["B"]


# FS and FSM1 use the verified F binaries and table, with a separate service and prompt cache key.
def runtime_key(key):
    return "F" if key in ("FS", "FSM1") else key


def features(key):
    values = dict(DATA["features"]) if key!="A" else {}
    if key in ("FS", "FSM1", "L2M1"):
        values["NANO_PREFILL_SHORTCUT"] = "1"
    if key == "L2M1":
        values.update(NANO_LW="1", NANO_LW_GPU="1", LW_FACES="1")
    if runtime_key(key) in ("F", "L2M1"):
        values.update(GGML_OP_OFFLOAD_MIN_BATCH="33",NANO_FID_TABLE=str(OUT/runtime_key(key)/"table"))
    return values


def mapping(key):
    if key == "L2M1":
        files = mapping("F")
        overlay = {Path(p).name: p for p in FILES if p.startswith("../nano-short-v1/")}
        if set(overlay) != {"libllama.so.1", "libllama-server-impl.so"}:
            raise SystemExit("Incomplete L2 overlay")
        return {**files, **overlay}
    key = runtime_key(key)
    files = {}
    for layer in ["fast-runtime/bin", *("logs/moe-screen-dec27/"+x for x in reversed(LAYERS[key]))]:
        files.update({Path(path).name:path for path in FILES if Path(path).parent==Path(layer)})
    if key=="F":
        files.update({Path(path).name:path for path in FILES if Path(path).parent==Path("fiddler")})
    return files

def check(path, source):
    with path.open("rb") as stream:
        actual = hashlib.sha256(stream.read()).hexdigest()
    if actual != FILES[source]:
        raise SystemExit("SHA-256 mismatch: "+str(path))

def install(key, experiment=None):
    key = runtime_key(key)
    if key=="A":
        return
    OUT.mkdir(exist_ok=True)
    dest = OUT/key
    if dest.exists():
        raise SystemExit("Already installed: "+str(dest))
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        new = Path(temp)/key
        new.mkdir()
        for name,source in mapping(key).items():
            origin = ROOT/source
            if key == "L2M1" and not source.startswith("../nano-short-v1/"):
                origin = OUT/"F"/name
            if key=="F" and experiment and source.startswith("fiddler/"):
                run = Path(experiment)
                origin = run/"table" if name=="table" else run/"layer-builds"/json.loads(
                    (run/"identity.json").read_text())["library"]/name
            shutil.copy2(origin,new/name)
            check(new/name,source)
        new.rename(dest)

def draft_args(key):
    if key not in ("FSM1", "L2M1"):
        return []
    model = ROOT.parent / "models" / DATA["draft"]["file"]
    return [
        "--spec-type", "draft-mtp", "-md", str(model), "--spec-draft-n-max", "1",
        "-ctkd", "q8_0", "-ctvd", "q8_0", "-ngld", "99", "-td", "8",
        "-cmoed", "-otd", "token_embd.*=CPU",
    ]


def verify_draft(key):
    if not draft_args(key):
        return
    model = ROOT.parent / "models" / DATA["draft"]["file"]
    digest = hashlib.sha256()
    with model.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != DATA["draft"]["sha256"]:
        raise SystemExit("Draft SHA-256 mismatch: " + str(model))


def verify_speculation(key, args, slots):
    expected = draft_args(key)
    if expected:
        if args[-len(expected):] != expected or any(args.count(flag) != 1 for flag in expected if flag.startswith("-")):
            raise SystemExit("Unexpected MTP arguments")
    elif "--spec-type" in args or "-md" in args:
        raise SystemExit("Unexpected draft model")
    if len(slots) != 1 or slots[0].get("speculative") is not bool(expected):
        raise SystemExit("Unexpected speculative slot state")


def verify(key, pid=None):
    verify_draft(key)
    runtime = BASE if key=="A" else OUT/runtime_key(key)
    files = mapping(key)
    for name,source in files.items():
        check(runtime/name,source)
    if not pid:
        return
    proc = Path("/proc")/pid
    args = (proc/"cmdline").read_bytes().decode().split("\0")
    env = dict(p.split("=",1) for p in (proc/"environ").read_bytes().decode().split("\0") if "=" in p)
    settings = DATA["config"][key]
    common = DATA["common"]
    actual = {flag:args[args.index(flag)+1] for flag in
              ("-c","-np","-t","-tb","-b","-ub","-fa","-ctk","-ctv","--load-mode","--moe-cache-mib",
               "--moe-cache-cpu-share","--host","--port","--alias")}
    expected = {"-c":common["ctx"],"-np":common["slots"],"-t":common["threads"],"-tb":8,
                "-b":settings.get("batch",common["batch"]),"-ub":settings["ubatch"],
                "-fa":common["flash"],"-ctk":common["kv"],"-ctv":common["kv"],"--load-mode":common["load"],"--moe-cache-mib":settings["cache"],
                "--moe-cache-cpu-share":common["share"],"--host":"127.0.0.1","--port":8080,"--alias":"nano-local"}
    model = ROOT.parent/"models"/"NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
    if Path(args[args.index("-m")+1]).resolve()!=model.resolve():
        raise SystemExit("Unexpected model file")
    if actual != {k:str(v) for k,v in expected.items()} or not {"--cpu-moe","--no-repack"}<=set(args):
        raise SystemExit("Server arguments differ")
    expected_features = features(key)
    checked = set(features("L2M1")) | {"LW_CHECK","NANO_LW_THRESHOLD","NANO_LW_TRACE"} | {"NANO_FID_PROFILE","NANO_FID_JOIN"}
    if {k:env[k] for k in checked if k in env}!=expected_features or "LD_PRELOAD" in env:
        raise SystemExit("Server environment differs")
    loaded = {line.split()[-1] for line in (proc/"maps").read_text().splitlines() if "/" in line}
    if (proc/"exe").resolve()!=(runtime/"llama-server").resolve() or any(
            str((runtime/name).resolve()) not in loaded for name in files if name not in ("llama-server","table")):
        raise SystemExit("Unexpected executable or loaded libraries")
    api = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with api.open("http://127.0.0.1:8080/v1/models",timeout=5) as response:
        ids = [item["id"] for item in json.load(response)["data"]]
    if ids!=["nano-local"]:
        raise SystemExit("Unexpected model ID")
    with api.open("http://127.0.0.1:8080/slots",timeout=5) as response:
        verify_speculation(key, args[:-1], json.load(response))
    if draft_args(key):
        expected_cache = ROOT / "cache" / f"fast-prompts-{common['ctx']}-{key}"
        if Path(args[args.index("--cache-disk")+1]) != expected_cache:
            raise SystemExit("Unexpected MTP prompt cache")
        print("verified MTP-1", draft_args(key))
    print("pid",pid,"model",ids[0],Path(args[args.index("-m")+1]).name)
    print("verified",actual,expected_features)
    print("build",DATA["build"],DATA["sources"][key],{name:FILES[path][:12] for name,path in files.items()})

def main():
    mode = sys.argv[1]
    if mode=="list":
        for name in ("stable","fastest","legacy"):
            key = DATA[name]
            print(name,key,DATA["config"][key])
        return
    key = sys.argv[2]
    if mode=="install":
        install(key,*sys.argv[3:])
    elif mode=="verify":
        verify(key,*sys.argv[3:])
    elif mode=="draft-args":
        for arg in draft_args(key):
            print(arg)
    elif mode=="features":
        for name,value in features(key).items():
            print("--setenv="+name+"="+value)
    elif mode=="settings":
        cfg = DATA["config"][key]
        common = DATA["common"]
        print(cfg["cache"],cfg["ubatch"],BASE if key=="A" else OUT/runtime_key(key),
              common["ctx"],common["threads"],common["load"],common["share"])
    elif mode=="resolve":
        print(DATA[key])
    elif mode=="describe":
        print(key,DATA["config"][key],DATA["sources"][key])
    else:
        raise SystemExit("Unknown mode")

if __name__=="__main__":
    main()
