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

def mapping(key):
    files = {}
    for layer in ["fast-runtime/bin", *("logs/moe-screen-dec27/"+x for x in reversed(LAYERS[key]))]:
        files.update({Path(path).name:path for path in FILES if Path(path).parent==Path(layer)})
    return files

def check(path, source):
    with path.open("rb") as stream:
        actual = hashlib.sha256(stream.read()).hexdigest()
    if actual != FILES[source]:
        raise SystemExit("SHA-256 mismatch: "+str(path))

def install(key):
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
            shutil.copy2(ROOT/source,new/name)
            check(new/name,source)
        new.rename(dest)

def verify(key, pid=None):
    runtime = BASE if key=="A" else OUT/key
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
                "-b":common["batch"],"-ub":settings["ubatch"],
                "-fa":common["flash"],"-ctk":common["kv"],"-ctv":common["kv"],"--load-mode":common["load"],"--moe-cache-mib":settings["cache"],
                "--moe-cache-cpu-share":common["share"],"--host":"127.0.0.1","--port":8080,"--alias":"nano-local"}
    model = ROOT.parent/"models"/"NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
    if Path(args[args.index("-m")+1]).resolve()!=model.resolve():
        raise SystemExit("Unexpected model file")
    if actual != {k:str(v) for k,v in expected.items()} or not {"--cpu-moe","--no-repack"}<=set(args):
        raise SystemExit("Server arguments differ")
    features = DATA["features"] if key!="A" else {}
    if {k:env[k] for k in DATA["features"] if k in env}!=features or "LD_PRELOAD" in env:
        raise SystemExit("Server environment differs")
    loaded = {line.split()[-1] for line in (proc/"maps").read_text().splitlines() if "/" in line}
    if (proc/"exe").resolve()!=(runtime/"llama-server").resolve() or any(
            str((runtime/name).resolve()) not in loaded for name in files if name!="llama-server"):
        raise SystemExit("Unexpected executable or loaded libraries")
    api = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with api.open("http://127.0.0.1:8080/v1/models",timeout=5) as response:
        ids = [item["id"] for item in json.load(response)["data"]]
    if ids!=["nano-local"]:
        raise SystemExit("Unexpected model ID")
    print("pid",pid,"model",ids[0],Path(args[args.index("-m")+1]).name)
    print("verified",actual,features)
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
        install(key)
    elif mode=="verify":
        verify(key,*sys.argv[3:])
    elif mode=="features":
        for name,value in (DATA["features"] if key!="A" else {}).items():
            print("--setenv="+name+"="+value)
    elif mode=="settings":
        cfg = DATA["config"][key]
        common = DATA["common"]
        print(cfg["cache"],cfg["ubatch"],BASE if key=="A" else OUT/key,
              common["ctx"],common["threads"],common["load"],common["share"])
    elif mode=="resolve":
        print(DATA[key])
    elif mode=="describe":
        print(key,DATA["config"][key],DATA["sources"][key])
    else:
        raise SystemExit("Unknown mode")

if __name__=="__main__":
    main()
