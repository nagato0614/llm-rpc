"""Relink a private copy using the original release objects and exact profile sources."""
import json
from pathlib import Path
import shlex
import shutil
import subprocess

from data import digest, file_hash, require

HERE = Path(__file__).resolve().parent

def replace(text, key, value):
    require(text.count(key)==1,"unexpected release source: "+key)
    return text.replace(key,value)

def prefill_sources(out):
    # Preserve B's private balance state and only replace the two reviewed regions.
    src = HERE.parents[1]/"src"
    for name,relative,old_start,start,end in (
            ("llama-moe-cache.cpp","llama-moe-cache.cpp","        ids.resize(ggml_nelements(sel));",
             "        // Observe the host path","        return true;\n    }"),
            ("nemochonk.cpp","models/nemochonk.cpp","        const bool early_fill =",
             "        const bool early_fill =","            llama_moe_overlap overlap{")):
        target = out/name
        old = target.read_text()
        new = (src/relative).read_text()
        old_pos = old.index(old_start)
        new_pos = new.index(start)
        old_part = old[old_pos:old.index(end,old_pos)]
        new_part = new[new_pos:new.index(end,new_pos)]
        target.write_text(replace(old,old_part,new_part))

def build(root, runtime, key, timeout, prefill=False, replay=True, variant=None, inputs_extra=()):
    require(key in ("A","B","C","D"),"unknown replay profile")
    base = runtime/"logs/long-context-500k-1640"
    original = base/"fork-bound-src/src"
    tree = base/"fork-bound-build"
    overlap = runtime/"logs/moe-screen-dec27/overlap-libs"
    source = original if key=="A" else overlap
    files = [original/"llama-context.cpp",source/"llama-moe-cache.cpp",source/"llama-moe-cache.h",
             (original/"models" if key=="A" else source)/"nemochonk.cpp"]
    unity = "unity_8_cxx.cxx"
    target = tree/"src/CMakeFiles/llama.dir"
    link = shlex.split((target/"link.txt").read_text())
    entries = json.loads((tree/"compile_commands.json").read_text())
    commands = {Path(e["file"]).name:e for e in entries}
    inputs = [*files, HERE/"layer.h",HERE/"layer_cache.inc",HERE/"layer_context.inc",Path(__file__),
              target/"Unity"/unity, target/"link.txt",tree/"compile_commands.json"]
    inputs.extend(tree/"src"/obj for obj in link if obj.endswith(".o"))
    for line in (target/"Unity"/unity).read_text().splitlines():
        if line.startswith("#include "):
            inputs.append(Path(line.split(chr(34))[1]))
    mask = runtime/"logs/depth40-p0rnwsv5/mask/trial.o"
    if key!="A":
        inputs.extend([source/"nano-balance.h",source/"models.h"])
    if key=="D":
        inputs.append(mask)
    if prefill:
        require(key=="B","prefill relink requires B")
        inputs.extend([HERE.parents[1]/"src"/name for name in ("llama-moe-cache.cpp","models/nemochonk.cpp")])
    inputs.extend(inputs_extra)
    identifier = digest([key,prefill,replay,[file_hash(p) for p in inputs]])
    out = root/"layer-builds"/identifier
    if (out/"manifest.json").exists():
        require(file_hash(out/"libllama.so.1")==json.loads((out/"manifest.json").read_text())["library"],"changed replay binary")
        return out
    out.mkdir(parents=True,exist_ok=True)
    for f in files:
        if f.name!="llama-moe-cache.h" or key!="A":
            shutil.copyfile(f,out/f.name)
    if key!="A":
        shutil.copyfile(source/"nano-balance.h",out/"nano-balance.h")
        shutil.copyfile(source/"models.h",out/"models.h")
    if prefill:
        prefill_sources(out)
    if variant:
        variant(out)
    if replay:
        cache = out/"llama-moe-cache.cpp"
        s = replace(cache.read_text(),"struct llama_moe_cache::impl {",
                    '#include "layer.h"\nstruct llama_moe_cache::impl {')
        s = replace(s,"    void warmup() {",'    #include "layer_cache.inc"\n    void warmup() {')
        s = replace(s, "pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {",
                    """pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
        if (!no_alloc) nano_l1::checkpoint = [this] { return pimpl->checkpoint(); };""")
        cache.write_text(s)
        context = out/"llama-context.cpp"
        s = replace(context.read_text(),"llm_graph_result * llama_context::process_ubatch(",
                    '''#include "layer.h"
    thread_local nano_l1::state nano_l1::run;
    thread_local std::function<std::function<void()>()> nano_l1::checkpoint;
    extern "C" void nano_layer_stage(int stage);
    extern "C" void nano_layer_stage(int stage) {
        nano_l1::run.stage = stage;
        if (!stage) nano_l1::run = {};
    }
    llm_graph_result * llama_context::process_ubatch(''')
        s = replace(s,"    const auto gparams = graph_params(res, ubatch, mctx, gtype);",
                    '    const auto gparams = graph_params(res, ubatch, mctx, gtype);\n    #include "layer_context.inc"')
        s = replace(s,"    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);",
                    '''    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
        if (trial.stage==1 && status==GGML_STATUS_SUCCESS) {
            ggml_backend_sched_synchronize(sched.get());
            for (const auto & item : trial.taps) trial.reference[item.first] = nano_l1::read(item.second);
        }''')
        s = replace(s,'            ggml_format_name(cur, "%s-%d", name, il);',
                    '            ggml_format_name(cur, "%s-%d", name, il);\n            nano_l1::tap(cur,name,il);')
        context.write_text(s.replace('#include "llama-moe-cache.h"',''))
        model = out/"nemochonk.cpp"
        s = '#include "layer.h"\n'+model.read_text()
        s = replace(s,"    auto * ids = build_inp_out_ids();\n    auto * x = draft ? build_mtp(inp) : build_trunk(inp);",
                    '''    if (nano_l1::run.layer>=0 && nano_l1::run.layer+1<n_layer) {
            res->t_embd = build_trunk(inp);
            ggml_build_forward_expand(gf,res->t_embd);
            return;
        }
        auto * ids = build_inp_out_ids();
        auto * x = draft ? build_mtp(inp) : build_trunk(inp);''')
        s = replace(s,"    auto * x = build_inp_embd(model.tok_embd);",
                    "    auto * x = nano_l1::run.layer>0 ? nullptr : build_inp_embd(model.tok_embd);")
        s = replace(s,"    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);",
                    '''    ggml_tensor * streams;
        if (x) {
            streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
        } else {
            streams = ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,n_stream,n_embd*n_tokens);
            ggml_set_input(streams);
            nano_l1::run.input = streams;
        }''')
        s = replace(s,"    for (int il = 0; il < n_layer; ++il) {",
                    '''    for (int il = 0; il < n_layer; ++il) {
            if (nano_l1::run.layer>=0 && nano_l1::run.layer!=il) continue;''')
        s = replace(s,'        cb(streams, "l_out", il);','''        cb(streams, "l_out", il);
            if (nano_l1::run.layer>=0 && il+1<n_layer) return streams;''')
        model.write_text(s)
    source_text = (target/"Unity"/unity).read_text()
    for line in source_text.splitlines():
        if line.startswith("#include "):
            path = Path(line.split(chr(34))[1])
            if path.name!="nemochonk.cpp":
                shutil.copyfile(path,out/path.name)
            source_text = source_text.replace(str(path),str(out/path.name))
    (out/unity).write_text(source_text)
    for filename in (("llama-context.cpp",) if replay else ()) + ("llama-moe-cache.cpp",unity):
        entry = commands[filename]
        cmd = shlex.split(entry["command"])
        obj = out/(filename+".o")
        cmd[cmd.index(entry["file"])] = str(out/filename)
        cmd[cmd.index("-o")+1] = str(obj)
        cmd.extend(["-I"+str(HERE),"-I"+str(original/"models")])
        subprocess.run(cmd,cwd=entry["directory"],check=True,timeout=timeout)
        link[link.index(str(Path(entry["output"]).relative_to("src")))] = str(obj)
    if key=="D":
        link[link.index("CMakeFiles/llama.dir/llama-kv-cache.cpp.o")] = str(mask)
    link[link.index("-o")+1] = str(out/"libllama.so.1")
    subprocess.run(link,cwd=tree/"src",check=True,timeout=timeout)
    manifest = dict(library=file_hash(out/"libllama.so.1"),key=key,identity=identifier,
                    inputs={str(p):file_hash(p) for p in inputs})
    (out/"manifest.json").write_text(json.dumps(manifest))
    return out
