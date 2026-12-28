"""Build only the private release-B variant. Keep the normal evaluation entry points independent."""
import json
import os
from pathlib import Path
import subprocess
import layer_build
from data import file_hash, digest, require, write

HERE = Path(__file__).resolve().parent
ROOT = Path.home()/"project/llm/nano-mac-rpc"
BASE = ROOT/"fast-runtime/bin"
HIST = ROOT/"logs/moe-screen-dec27"
SRC = ROOT/"logs/long-context-500k-1640/fork-bound-src"
MODEL = ROOT.parent/"models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
LIBS = [HIST/"overlap-libs", HIST/"trial2", BASE]
replace = layer_build.replace

def inject(out):
    path = out/"llama-moe-cache.cpp"
    s = path.read_text()
    s = replace(s, 'namespace {', '#include "fiddler.h"\nnamespace {')
    s = replace(s, "size_t & n_hit) {","size_t & n_hit, fid_policy & fid) {")
    s = replace(s, "std::min(n_cpu(misses.size()), misses.size());",
                "fid.table ? fid.select(misses) : std::min(n_cpu(misses.size()), misses.size());")
    s = replace(s, "std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b)",
                "if (!fid.table) std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b)")
    s = replace(s, "        if (!g.lru.plan(", """        static thread_local fid_policy fid;
        const bool cost = n_tokens > 1 && !fid.tables.empty();
        GGML_ASSERT(!cost || has_cpu);
        fid.begin(l.experts.front(), ids, g.lru.slot_map[pil], g.lru.n_slots, n_used, cost);
        if (!g.lru.plan(""")
    s = replace(s, "fills, cpu, n_hit))", "fills, cpu, n_hit, fid))")
    s = replace(s, "        if (profile) {\n            const int64_t submitted_us", """        if (fid.diagnostic) {
            fid.report(n_tokens, n_hit, cpu, fills, fills.size() - (g.lru.n_filled - occupied), bytes);
        }
        if (profile) {
            const int64_t submitted_us""")
    path.write_text(s)

def prepare(root):
    build = layer_build.build(root,ROOT,"B",300,prefill=True,replay=False,variant=inject,
                              inputs_extra=[HERE/"fiddler.h", Path(__file__)])
    libs = ":".join(map(str,[build,*LIBS]))
    cc = ["g++","-std=c++17","-O3","-I"+str(SRC/"ggml/include"),"-I"+str(SRC/"include")]
    hook = replace((HERE/"sampler.cpp").read_text(),"step==32 || step==480","step==0 || step+1==count")
    (root/"fid-sampler.inc").write_text(hook)
    subprocess.run([*cc,"-I"+str(root),"-I"+str(HERE),"-shared","-fPIC",HERE/"fiddler-hook.cpp","-ldl","-o",root/"hook.so"],check=True)
    env = dict(os.environ,LD_LIBRARY_PATH=libs,GGML_CPU_NANO_FUSE="1")
    files = [BASE/"llama-server", build/"libllama.so.1",LIBS[0]/"libggml-cpu.so.1",
             LIBS[1]/"libggml-cuda.so.1",BASE/"libggml-base.so.1",HERE/"fiddler-cal.cpp"]
    key = dict(hashes={p.name:file_hash(p) for p in files},model=[MODEL.stat().st_size,MODEL.stat().st_mtime_ns],
               cpu=subprocess.check_output(["lscpu"],text=True).split("CPU(s) scaling")[0].split("CPU MHz")[0],
               gpu=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,driver_version","--format=csv"],text=True),
               threads=8)
    cache = root/("cal-"+digest(key)+".json")
    if not cache.exists():
        subprocess.run([*cc,HERE/"fiddler-cal.cpp","-L"+str(BASE),"-lggml","-lggml-cpu","-lggml-base","-o",root/"cal"],env=env,check=True)
        raw = subprocess.check_output([root/"cal",MODEL],env=env,text=True)
        write(cache,calibrate(raw))
    cal = json.loads(cache.read_text())
    (root/"table").write_text("".join(f"{k} {v['mask']}\n" for k,v in cal.items()))
    return build,libs,key,cal

def calibrate(raw):
    shapes = {}
    for line in raw.splitlines():
        d,f,n,size,c,a,g,t,both = map(float,line.split())
        require(min(c,a,g,t,both)>0 and max(c,a,g,t,both)<1e6,"bad calibration")
        rows = shapes.setdefault(f"{int(d)} {int(f)}",dict(bytes=int(size),rows={}))["rows"]
        rows[int(n)] = dict(cpu=c,activation=a,gpu=g,transfer=t,predicted_gpu=g+t,observed_gpu=both,
                            delta=c+a-g-t)
    require(shapes,"no experts")
    for obj in shapes.values():
        rows = obj["rows"]
        require(sorted(rows)==[1,2,4,8,16,32],"missing calibration")
        mask = ""
        for n in range(1,33):
            a = max(i for i in rows if i<=n)
            b = min(i for i in rows if i>=n)
            delta = rows[a]["delta"] if a==b else ((b-n)*rows[a]["delta"]+(n-a)*rows[b]["delta"])/(b-a)
            mask += "1" if delta<=0 else "0"
        obj["mask"] = mask
    return shapes
