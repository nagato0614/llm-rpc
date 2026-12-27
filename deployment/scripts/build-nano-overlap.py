"""Build the isolated Nano candidate with the saved trial2 objects on Linux.

Run from logs/moe-screen-dec27. The saved release build trees must be present.
No installed library or source checkout is overwritten.
"""
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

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
print("TRIAL_LIB=" + str(out) + ":" + str(trial))
