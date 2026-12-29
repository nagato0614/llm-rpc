"""Reproduce the saved one-bank B, with no diagnostic interposer."""

from pathlib import Path
import hashlib, json, shlex, subprocess, shutil

root = Path.home() / "project/llm/nano-mac-rpc"
record = root / "long-lw-292233-l2"
tree = root / "logs/long-context-500k-1640/fork-bound-build"
key = "e2f8b3eb1d314860db3509c6a6c977b164a671c410b29bfc89219eac70405f2e"
src = record / "source-record" / key
old = record / "layer-builds" / key
out = Path.cwd() / key
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest = json.loads((src / "manifest.json").read_text())
assert manifest["identity"] == key and manifest["key"] == "B"
for p, h in manifest["inputs"].items():
    assert sha(p) == h, p
shutil.copytree(src, out, dirs_exist_ok=True)
unity = out / "unity_8_cxx.cxx"
unity.write_text(unity.read_text().replace(str(old), str(out)))
entries = {
    Path(e["file"]).name: e
    for e in json.loads((tree / "compile_commands.json").read_text())
}
for server in (False, True):
    folder = tree / ("tools/server" if server else "src")
    name = "llama-server-impl" if server else "llama"
    link = shlex.split((folder / f"CMakeFiles/{name}.dir/link.txt").read_text())
    for file in (
        ["server-context.cpp"]
        if server
        else [
            "llama-context.cpp",
            "llama-kv-cache.cpp",
            "llama-memory-hybrid.cpp",
            "llama-memory-recurrent.cpp",
            "llama-memory-hybrid-idx.cpp",
            "llama-moe-cache.cpp",
            unity.name,
        ]
    ):
        e = entries[file]
        cmd = shlex.split(e["command"])
        obj = str(out / (file + ".o"))
        cmd[cmd.index(e["file"])] = str(out / file)
        cmd[cmd.index("-o") + 1] = obj
        cmd.append(f"-ffile-prefix-map={out}={old}")
        if server:
            cmd += ["-I" + str(Path(e["file"]).parent)]
            link.insert(link.index("libserver-context.a"), obj)
        else:
            cmd += [
                "-I/usr/local/cuda/include",
                "-I" + str(record / "deployment/nano-eval"),
                "-I" + str(tree.parent / "fork-bound-src/src/models"),
            ]
            link[link.index(str(Path(e["output"]).relative_to("src")))] = obj
        subprocess.run(cmd, cwd=e["directory"], check=True)
    lib = out / ("libllama-server-impl.so" if server else "libllama.so.1")
    link[link.index("-o") + 1] = str(lib)
    if not server:
        link += [
            "-L/usr/local/cuda/lib64",
            "-lcudart",
            "-Wl,-rpath,/usr/local/cuda/lib64",
        ]
    subprocess.run(link, cwd=folder, check=True)
    expected = (
        json.loads((src / "server.json").read_text())["sha256"]
        if server
        else manifest["library"]
    )
    print(lib, sha(lib), expected, flush=True)
    assert sha(lib) == expected
