"""Private build and input preparation for the unified evaluation command."""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

import client
import data
import lab
import policy
import records

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEPLOY = HERE.parent
PROFILE = lab.load(DEPLOY/"nano-profiles.json")
ROOT = Path.home()/"project/llm/nano-mac-rpc"

def source():
    def git(*args):
        return subprocess.check_output(["git","-C",str(REPO),*args])
    return dict(commit=git("rev-parse","HEAD").decode().strip(),
                diff=data.digest(git("diff","--binary","HEAD").hex()),
                status=git("status","--porcelain").decode().splitlines(),
                code={p.name:data.file_hash(p) for p in sorted(HERE.iterdir())
                      if p.suffix in (".cpp",".py",".json",".sh",".inc",".h",".cu") and p.name!="baseline-results.json"},
                profiles=data.file_hash(DEPLOY/"nano-profiles.json"))

def command(args, timeout, **kw):
    return subprocess.run(args,check=True,timeout=timeout,**kw)

def preflight(cfg, root):
    data.require(sys.platform=="linux" and sys.version_info>=(3,10),"Linux / Python 3.10+ required")
    for name in ("c++","git","nvidia-smi","ldd","systemctl"):
        data.require(shutil.which(name),name+" unavailable")
    cmake = Path(cfg["cmake"]).expanduser()
    data.require(cmake.is_file() or shutil.which("cmake"),"CMake unavailable")
    data.require(shutil.disk_usage(root).free>=cfg["free_gib"]*2**30,"disk space")
    import socket
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        sock.bind(("127.0.0.1",cfg["port"]))
    def output(*args):
        return subprocess.check_output(args,text=True,timeout=20).strip()
    gpu = output("nvidia-smi","--query-gpu=name,memory.free,driver_version","--format=csv,noheader,nounits")
    name,free,driver = gpu.split(",")
    data.require("A4000" in name and int(free)>=cfg["minimum_gpu_free_mib"],"incompatible GPU or insufficient VRAM")
    data.require(not output("nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"),"GPU busy")
    data.require(not output("systemctl","--user","list-units","--no-legend","--state=active,activating",
                            "nano-fast.service","nano-baseline-*.service","nano-long-*.service"),"running service")
    ram = {line.split(":")[0]:int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
           if line.startswith(("MemAvailable:","MemTotal:"))}
    data.require(ram["MemAvailable"]>=cfg["minimum_ram_kib"],"insufficient RAM")
    model = Path(cfg["model"]).expanduser().resolve()
    data.require(model.is_file() and "MXFP4" in model.name and data.file_hash(model)==cfg["sha256"],"model mismatch")
    with model.open("rb") as stream:
        data.require(stream.read(4)==b"GGUF","model format")
    return dict(cpu=output("lscpu"),gpu=name,free_mib=int(free),driver=driver,ram=ram,
                compiler=output("c++","--version").splitlines()[0],python=sys.version,
                cmake=output(str(cmake) if cmake.exists() else "cmake","--version").splitlines()[0],
                cuda=output("nvidia-smi").splitlines()[2])

def atomic_folder(dest, builder):
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            path = Path(temp)/"out"
            builder(path)
            path.rename(dest)
    return dest

def binaries(cfg, root, key, identity, candidate):
    if candidate and cfg["build"]:
        build = cfg["build"]
        source_dir = Path(build["source"]).expanduser().resolve()
        data.require(source_dir.is_dir() and (source_dir/"CMakeLists.txt").exists(),"source")
        untracked = subprocess.check_output(["git","-C",str(source_dir),"ls-files","--others","--exclude-standard","-z"]).decode().split("\0")
        extra = {path:data.file_hash(source_dir/path) for path in untracked if path and (source_dir/path).is_file()}
        build_id = data.digest([identity,build,extra,subprocess.check_output(["git","-C",str(source_dir),"rev-parse","HEAD"]).decode(),
                                subprocess.check_output(["git","-C",str(source_dir),"diff","--binary","HEAD"]).hex()])
        dest = root/"builds"/build_id
        dest.mkdir(parents=True,exist_ok=True)
        cmake = str(Path(cfg["cmake"]).expanduser())
        if not Path(cmake).exists():
            cmake = "cmake"
        timeout = cfg["timeout"]["build"]
        with (dest/"build.log").open("a") as log:
            command([cmake,"-S",str(source_dir),"-B",str(dest),"-DCMAKE_BUILD_TYPE=Release",
                     "-DGGML_CUDA=ON","-DCMAKE_CUDA_ARCHITECTURES=86","-DBUILD_SHARED_LIBS=ON",
                     *build.get("options",[])],timeout,stdout=log,stderr=log)
            command([cmake,"--build",str(dest),"--target","llama-server","-j",str(build.get("jobs",4))],
                    timeout,stdout=log,stderr=log)
        return dest/"bin"
    module = runpy.run_path(str(DEPLOY/"nano-profiles.py"))
    module["verify"].__globals__.update(ROOT=ROOT,BASE=ROOT/"fast-runtime/bin",OUT=ROOT/"profiles")
    try:
        if key!="A" and not (ROOT/"profiles"/key).exists():
            # Install only into the private evaluation directory.
            module["verify"].__globals__["OUT"] = root/"profiles"
            if not (root/"profiles"/key).exists():
                module["install"](key)
            module["verify"](key)
            return root/"profiles"/key
        module["verify"](key)
    except SystemExit as error:
        raise ValueError(str(error)) from error
    return ROOT/"fast-runtime/bin" if key=="A" else ROOT/"profiles"/key

def upstream(root,cfg):
    """Build the pinned upstream GGML in a private directory, never in the runtime tree."""
    base = "cf11ccf42ac683a251039bb1353d98f52855d5b3"
    data.require(subprocess.check_output(["git","-C",str(REPO),"rev-parse","nano-rpc-base"],text=True).strip()==base,"upstream tag")
    dest = Path.home()/".local/state/nano-acceptance/reference"/base
    cmake = str(Path(cfg["cmake"]).expanduser())
    compiler = Path("/usr/local/cuda/bin/nvcc")
    data.require(compiler.is_file(),"CUDA compiler")
    env = dict(os.environ,PATH=str(compiler.parent)+":"+os.environ["PATH"])
    timeout = cfg["timeout"]["build"]
    def build(path):
        path.mkdir()
        with (path/"build.log").open("w") as log:
            archive = path/"source.tar"
            with archive.open("wb") as stream:
                command(["git","-C",str(REPO),"archive",base],timeout,stdout=stream)
            command(["tar","-xf",str(archive),"-C",str(path)],timeout)
            archive.unlink()
            flags = ["-DCMAKE_BUILD_TYPE=Release","-DGGML_CUDA=ON","-DCMAKE_CUDA_ARCHITECTURES=86",
                     "-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_BUILD_EXAMPLES=OFF","-DLLAMA_BUILD_TOOLS=OFF","-DBUILD_SHARED_LIBS=ON"]
            command([cmake,"-S",str(path),"-B",str(path/"full"),*flags],timeout,env=env,stdout=log,stderr=log)
            command([cmake,"--build",str(path/"full"),"-j","6","--target","ggml"],timeout,env=env,stdout=log,stderr=log)
        data.write(path/"manifest.json",{"base":base,"files":{p.name:data.file_hash(p) for p in (path/"full/bin").glob("libggml*.so.*")}})
    if not records.exists(dest):
        atomic_folder(dest,build)
    dest = stack.enter_context(records.working(dest))
    manifest = lab.load(dest/"manifest.json")
    lib = dest/"full/bin"
    data.require(manifest["base"]==base and manifest["files"]=={p.name:data.file_hash(p) for p in lib.glob("libggml*.so.*")}
                 and (lib/"libggml-cuda.so.1").is_file(),"upstream library mismatch")
    return lib


def helpers(cfg, root, binary, identity):
    includes = ["-I"+str(REPO/"include"),"-I"+str(REPO/"ggml/include")]
    files = [HERE/"probe.cpp",HERE/"sampler.cpp",DEPLOY/"design-study/evidence/fixed-logits.cpp.txt"]
    if cfg["smoke"]:
        files.append(HERE/"attention.cu")
    name = data.digest([identity,[data.file_hash(p) for p in files],data.file_hash(binary/"libllama.so.1"),cfg["smoke"]])
    def build(path):
        path.mkdir()
        base = ["c++","-std=c++17","-O2",*includes]
        command([*base,"-shared","-fPIC",str(files[1]),"-ldl","-o",str(path/"hook.so")],cfg["timeout"]["build"])
        command([*base,str(files[0]),"-L"+str(binary),"-Wl,-rpath-link,"+str(binary),
                 "-l:libllama.so.1","-l:libggml.so.1","-l:libggml-base.so.1","-l:libggml-cpu.so.1","-ldl",
                 "-o",str(path/"probe")],cfg["timeout"]["build"])
        if cfg["smoke"]:
            command(["/usr/local/cuda/bin/nvcc","-O2","-arch=sm_86",str(HERE/"attention.cu"),"-o",str(path/"stages")],cfg["timeout"]["build"])
        data.write(path/"hashes.json",{p.name:data.file_hash(p) for p in path.iterdir()})
    path = atomic_folder(root/"helpers"/name,build)
    for file,sha in lab.load(path/"hashes.json").items():
        data.require(data.file_hash(path/file)==sha,"changed helper")
    return path

def model(cfg, root, key, identity, candidate):
    override = cfg["profile_overrides"].get(key)
    base = override["base"] if override else key
    variant = candidate and cfg["change"]=="prefill100" and cfg["build"] and "relink" in cfg["build"]
    binary = binaries(cfg,root,base,identity,candidate and not variant)
    if variant:
        import layer_build
        layer = layer_build.build(root,ROOT,base,cfg["timeout"]["build"],prefill=True,replay=False)
        def link_runtime(path):
            path.mkdir()
            for file in [binary/"llama-server",*binary.glob("*.so*")]:
                (path/file.name).symlink_to(layer/"libllama.so.1" if file.name=="libllama.so.1" else file)
        dest = root/"variants"/layer.name
        atomic_folder(dest,link_runtime)
        data.require((dest/"libllama.so.1").resolve()==(layer/"libllama.so.1").resolve(),"unexpected relink")
        binary = dest
    helpers_dir = helpers(cfg,root,binary,identity)
    model = Path(cfg["model"]).expanduser().resolve()
    spec = override or PROFILE["config"][key]
    settings = PROFILE["common"]
    args = ["-m",str(model),"--alias",settings["model"],"-t",str(settings["threads"]),"-tb",str(settings["threads"]),
            "-b",str(settings["batch"]),"-ub",str(spec["ubatch"]),"-fa",settings["flash"],"-ctk",settings["kv"],
            "-ctv",settings["kv"],"--load-mode",settings["load"],"--reasoning-effort","low","--predict","-1",
            "--cache-ram","0","--fit","off","-ngl","99","--cpu-moe","--no-repack",
            "--moe-cache-mib",str(spec["cache"]),"--moe-cache-cpu-share",settings["share"],"--metrics"]
    env = dict(os.environ,LD_LIBRARY_PATH=str(binary))
    links = subprocess.check_output(["ldd",str(binary/"llama-server")],env=env,text=True)
    data.require("not found" not in links,"unresolved library")
    expected = [str(binary/n) for n in ("libllama.so.1","libggml-cpu.so.1","libggml-cuda.so.1",
                                       "libggml-base.so.1","libllama-common.so.1","libllama-server-impl.so")]
    data.require(all(Path(path).is_file() for path in expected),"missing required library")
    artifacts = [model,binary/"llama-server",helpers_dir/"hook.so",helpers_dir/"probe",*binary.glob("*.so*")]
    hashes = {str(p):data.file_hash(p) for p in artifacts if p!=model}
    hashes[str(model)] = cfg["sha256"]
    features = dict(PROFILE["features"]) if base!="A" else {}
    if variant:
        features.update(cfg["build"]["relink"])
    slot = root/"slots"/data.digest([hashes,args,features,identity])
    slot.mkdir(parents=True,exist_ok=True)
    result = dict(server=str(binary/"llama-server"),libraries=str(binary),expected=expected,args=args,
                  model=str(model),model_sha256=cfg["sha256"],vocab=cfg["vocab"],slots=str(slot),
                  hook=str(helpers_dir/"hook.so"),micro=str(helpers_dir/"probe"),native_probe=True,
                  artifacts=hashes,features=features,identity=identity,profile=key,
                  probe_env=dict(NANO_PROBE_CACHE_MIB=str(spec["cache"]),NANO_PROBE_UBATCH=str(spec["ubatch"])))
    if cfg["smoke"]:
        ref = upstream(root,cfg)
        result["upstream"] = str(ref)
        result["stages"] = str(helpers_dir/"stages")
        hashes[result["stages"]] = data.file_hash(result["stages"])
        hashes.update({str(p):data.file_hash(p) for p in ref.glob("libggml*.so.*")})
    if not cfg["layer_adapter"] and (variant or not (candidate and cfg["build"])):
        import layer_build
        layer = layer_build.build(root,ROOT,base,cfg["timeout"]["build"],prefill=bool(variant))
        result["layer_library"] = str(layer/"libllama.so.1")
        hashes[result["layer_library"]] = data.file_hash(layer/"libllama.so.1")
    if cfg["layer_adapter"]:
        adapter = Path(cfg["layer_adapter"]).expanduser().resolve()
        result["layer_adapter"] = str(adapter)
        hashes[str(adapter)] = data.file_hash(adapter)
    return result

def prepare(cfg,root,stages,identity,stack):
    if records.enabled(root/"capture"):
        data.require(shutil.which("pigz"),"SSD archives require pigz")
    hw = preflight(cfg,root)
    if cfg.get("exhaustive"):
        identity = dict(profiles=identity["profiles"],hardware={k:hw[k] for k in ("gpu","driver","compiler","python","cmake","cuda")},
                        code={k:v for k,v in identity["code"].items() if k in ("sampler.cpp","probe.cpp","layer_build.py","layer.h","layer_cache.inc","layer_context.inc")})
    models = [model(cfg,root,k,identity,i==1) for i,k in enumerate((cfg["reference"],cfg["selected"]))]
    quality_reference = model(cfg,root,"A",identity,False) if cfg["change"]=="prefill100" and cfg["mode"]=="candidate" else None
    lengths = sorted({c["n"] for level in stages.values() for c in level if c["n"]})
    kinds = sorted({c["kind"] for level in stages.values() for c in level if c["n"]})
    if cfg["diagnostics"] and cfg["mode"]!="quick" and 8192 not in lengths:
        lengths.append(8192)
    if not lengths and cfg["mode"]=="quick":
        lengths,kinds = [256],["archive"]
    work = any(c["mode"]=="work" for level in stages.values() for c in level)
    archive = Path(cfg["archive"]).expanduser()
    key = data.digest([cfg["sha256"],data.file_hash(archive/"prompt.u32le"),data.file_hash(archive/"prompt.json"),
                       data.file_hash(HERE/"data.py"),lengths,kinds,work,cfg["smoke"],cfg.get("exhaustive",False)])
    def build(path):
        if kinds==["archive"] and not work and not stages[3]:
            data.build(path,archive,None,cfg["sha256"],lengths,kinds,False)
            return
        def tokenize(control):
            tokenize_ids = lambda s,b:client.fetch("/tokenize",dict(content=s,add_special=b,
                       parse_special=False))["tokens"]
            if cfg.get("exhaustive"):
                build_full_inputs(path,archive,tokenize_ids,cfg["sha256"],lengths,stages[3])
            else:
                data.build(path,archive,tokenize_ids,cfg["sha256"],lengths,kinds,work,cfg["smoke"])
            fixed = data.archive(archive,20000)[0][17623:17623+max(cfg["quality_counts"])]
            data.write(path/"continuation.json",fixed)
            manifest = lab.load(path/"manifest.json")
            manifest["files"]["continuation"] = data.digest(fixed)
            (path/"manifest.json").write_bytes(data.encode(manifest))
            return {}
        with tempfile.TemporaryDirectory(dir=root) as temp:
            client.isolated(models[0],Path(temp),tokenize,hook=False)
    inputs = root/"inputs"/key
    if not records.exists(inputs):
        atomic_folder(inputs,build)
    inputs = stack.enter_context(records.working(inputs))
    for entry in models:
        entry["capture"] = str(root/"capture"/data.digest([entry,key]))
        length = 256 if cfg["mode"]=="quick" else 8192
        entry["probe_env"]["NANO_PROBE_LENGTH"] = str(length)
        if cfg["change"]=="prefill100":
            entry["probe_env"]["NANO_PREFILL_PROBE"] = "1"
        if cfg["smoke"]:
            entry["probe_env"]["NANO_PROBE_SMOKE"] = "1"
        if cfg["mode"]=="quick" and not cfg["smoke"]:
            import struct
            ids = data.archive(archive,length)[0]
            path = Path(entry["capture"])
            path.mkdir(parents=True,exist_ok=True)
            payload = struct.pack(f"<{length+1}I",*ids,ids[-1])
            if not (path/"ids").exists():
                (path/"ids").write_bytes(payload)
            data.require((path/"ids").read_bytes()==payload,"layer IDs changed")
            entry["layer_ids_sha256"] = data.file_hash(path/"ids")
    return hw,dict(baseline=models[0],candidate=models[1],quality_reference=quality_reference,data=str(inputs),results=str(root/"results"),
                   calibration=cfg["calibration"])

def capture(model,root,archive,stack):
    dest = Path(model["capture"])
    def build(path):
        path.mkdir()
        length = int(model["probe_env"]["NANO_PROBE_LENGTH"])
        ids = data.archive(archive,length)[0]
        raw = path/"ids"
        import struct
        raw.write_bytes(struct.pack(f"<{length+1}I",*ids,ids[-1]))
        env = dict(os.environ,LD_LIBRARY_PATH=model["libraries"],**model["features"],**model["probe_env"])
        with (path/"capture.log").open("w") as log:
            command([model["micro"],"capture",model["model"],str(raw),str(path)],
                    policy.SETTINGS["timeout"]["probe"],env=env,stdout=log,stderr=log)
        data.write(path/"hashes.json",{p.name:data.file_hash(p) for p in [path/"index",path/"ids",*path.glob("*.bin")]})
    if policy.SETTINGS.get("exhaustive") and not records.exists(dest):
        data.require(shutil.disk_usage(root).free >= 100*1024**3,"capture requires 100 GiB free")
    if not records.exists(dest):
        atomic_folder(dest,build)
    dest = stack.enter_context(records.working(dest))
    hashes = lab.load(dest/"hashes.json")
    data.require(data.file_hash(dest/"ids")==hashes.pop("ids"),"capture IDs changed")
    model["layer_ids_sha256"] = data.file_hash(dest/"ids")
    model["capture_index_sha256"] = hashes.pop("index")
    model["capture_files"] = hashes
    return dest


def build_full_inputs(path,archive,tokenize_ids,model_hash,lengths,quality):
    data.build(path,archive,tokenize_ids,model_hash,lengths,["archive"],False)
    manifest = lab.load(path/"manifest.json")
    answers = lab.load(path/"answers.json")
    for c in quality:
        if c["mode"]=="function":
            name = f'{c["kind"]}-{c["n"]}'
            case,answers[name] = data.fixture(c["kind"],c["n"],tokenize_ids)
            data.write(path/(name+".json"),case)
            manifest["files"][name] = data.digest(case)
    manifest["answers"] = data.digest(answers)
    (path/"answers.json").write_bytes(data.encode(answers))
    (path/"manifest.json").write_bytes(data.encode(manifest))
