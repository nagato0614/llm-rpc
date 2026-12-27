"""Build the isolated Nano candidate with the saved trial2 objects on Linux.

Run from logs/moe-screen-dec27. The saved release build trees must be present.
No installed library or source checkout is overwritten.
"""
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

with_depth = sys.argv[2:] == ["--depth"]
if len(sys.argv) != 2 and not with_depth:
    raise SystemExit("build-nano-overlap.py OUTPUT_DIR [--depth]")
root = Path.cwd()
checkout = root.parents[1] / "src-cache"
trial = root / "trial2"
base = "3e303fd951cc5edc16b69d996ad9f90cccbc319d"
out = root / sys.argv[1]
if out.parent != root:
    raise ValueError("Supply a new directory name only")
out.mkdir()
llama = root.parent / "long-context-500k-1640/fork-bound-build"
cpu = Path.home() / "project/llm/llama.cpp/build-cuda"

def depth_object(component):
    expected = {
        "mask": "c775dbff65e5f35f177e549e5d1cf6d49f78cfa3d8b026ca8dfee057396065cb",
        "score": "9f9086f9bc9a8fd556becd75d621253161275c7c4519ee15de9919001b590309",
    }
    obj = root.parent / "depth40-p0rnwsv5" / component / "trial.o"
    if hashlib.sha256(obj.read_bytes()).hexdigest() != expected[component]:
        raise ValueError("Unexpected depth object " + str(obj))
    return obj

def build(path, files, target, name):
    entries = json.loads((path / "compile_commands.json").read_text())
    link = shlex.split((path / target / "link.txt").read_text())
    for filename, src in files.items():
        entry = next(e for e in entries if e["file"].endswith("/" + filename))
        original = Path(entry["file"])
        command = shlex.split(entry["command"])
        obj = out / (filename + ".o")
        command[command.index(str(original))] = str(src)
        command[command.index("-o") + 1] = str(obj)
        includes = ["-I", str(original.parent), "-I", str(llama.parent / "fork-bound-src/src/models")]
        subprocess.run(command + includes, cwd=entry["directory"], check=True)
        relative = Path(entry["output"]).relative_to(Path(target).parents[1])
        link[link.index(str(relative))] = str(obj)
    if with_depth and name == "libllama.so.1":
        link[link.index("CMakeFiles/llama.dir/llama-kv-cache.cpp.o")] = str(depth_object("mask"))
    link[link.index("-o") + 1] = str(out / name)
    subprocess.run(link, cwd=path / Path(target).parents[1], check=True)

for name in ("src/models/nemochonk.cpp", "src/models/models.h", "src/llama-moe-cache.h",
             "ggml/src/ggml-cpu/ggml-cpu.c"):
    shutil.copyfile(checkout / name, out / Path(name).name)
for name in ("llama-moe-cache.cpp", "nano-balance.h"):
    shutil.copyfile(trial / name, out / name)
delta = subprocess.check_output(["git", "-C", str(checkout), "diff", base, "--", "src/llama-moe-cache.cpp"])
subprocess.run(["patch", "--batch", "llama-moe-cache.cpp"], input=delta, cwd=out, check=True)
build(cpu, {"ggml-cpu.c": out / "ggml-cpu.c"}, "ggml/src/CMakeFiles/ggml-cpu.dir", "libggml-cpu.so.1")
unity = "unity_8_cxx.cxx"
source = (llama / "src/CMakeFiles/llama.dir/Unity" / unity).read_text()
for line in source.splitlines():
    if line.startswith("#include "):
        path = Path(line.split('"')[1])
        if path.name != "nemochonk.cpp":
            shutil.copyfile(path, out / path.name)
        source = source.replace(str(path), str(out / path.name))
(out / unity).write_text(source)
build(llama, {unity: out / unity, "llama-moe-cache.cpp": out / "llama-moe-cache.cpp"},
      "src/CMakeFiles/llama.dir", "libllama.so.1")
if with_depth:
    cuda = cpu / "ggml/src/ggml-cuda"
    target = cuda / "CMakeFiles/ggml-cuda.dir"
    rsp = target / "objects1.rsp"
    objects = shlex.split(rsp.read_text())
    for name, obj in [("internal-ops", trial / "internal-ops.cu.o"), ("lightning-indexer", depth_object("score"))]:
        entry = next(x for x in objects if x.endswith("/" + name + ".cu.o"))
        objects[objects.index(entry)] = str(obj)
    (out / "objects.rsp").write_text(shlex.join(objects))
    link = shlex.split((target / "link.txt").read_text())
    link[link.index("@" + str(rsp.relative_to(cuda)))] = "@" + str(out / "objects.rsp")
    link[link.index("-o") + 1] = str(out / "libggml-cuda.so.1")
    subprocess.run(link, cwd=cuda, check=True)
print("TRIAL_LIB=" + str(out) + ":" + str(trial))
