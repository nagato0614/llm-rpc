"""Private L2 comparison. Run from long-lw-*/deployment/nano-eval."""
import json
import os
import sys
import threading
import time
from pathlib import Path



def state_diff(root, dest, records):
    import csv
    import hashlib
    def read(name):
        return json.loads((root/(name+".json")).read_text())
    if not (root/"S-route.json").exists(): return
    def state(tag,end,step):
        row=read(tag)
        suffix=f"-{end}-{step}.state"
        matches=[name for name in row["files"] if name.endswith(suffix)]
        if not matches: return None
        name=max(matches,key=lambda name:(root/name).stat().st_size)
        raw=(root/name).read_bytes()
        if len(raw)<100000: return None  # draft only
        if hashlib.sha256(raw).hexdigest()!=row["files"][name]:
            raise ValueError(name)
        log=(root/(row["session"]+".log")).read_text().splitlines()
        size=next(int(x.split()[-1]) for x in log if x.startswith("L2STATE ") and x.split()[-2].endswith(name[:-6]))
        if len(raw)!=8*((size+4095)//4096): raise ValueError("state length")
        return size,raw
    states=[]
    for end,step in ((220,0),(252,0),(256,0),(258,1),(259,2),(261,4)):
        ref=state("S-route" if not step else "S-fixed-256",end,step)
        if not ref: continue
        size,a=ref
        # Single stream, 12 bytes per cell; 8 attention layers, Q8_0 K/V and index keys.
        kv=24+12*end+16*(12+272*end)
        idx=24+12*end+8*(12+136*end)
        if size-kv-idx!=65902112: raise ValueError("unexpected recurrent layout")
        for rec in records:
            if rec["kind"]!="fixed" or rec["n"]!=256: continue
            mode=rec["mode"]
            obj=state(mode+"-fixed-256",end,step)
            if not obj or obj[0]!=size: continue
            b=obj[1]
            for section,left,right in (("KV",0,kv),("recurrent",kv,size-idx),("indexer",size-idx,size)):
                pages=range((left+4095)//4096,right//4096)
                diff=[i for i in pages if a[i*8:i*8+8]!=b[i*8:i*8+8]]
                states.append(dict(mode=mode,end=end,step=step,section=section,start=left,stop=right,
                                   pages=len(pages),changed=len(diff),first_page=diff[0] if diff else None))
    if states:
        with (dest/"L2-state.csv").open("w") as out:
            writer=csv.DictWriter(out,fieldnames=list(states[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(states)

def report(root, dest):
    """Offline audit of saved per-position scores, no Linux launches or model access."""
    import csv
    import hashlib
    import math
    import statistics as st

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    def read(path):
        return json.loads(path.read_text())

    def digest(path):
        h=hashlib.sha256()
        with path.open("rb") as src:
            for block in iter(lambda:src.read(1<<20), b""):
                h.update(block)
        return h.hexdigest()

    records=[]
    for file in sorted(root.glob("*-fixed-*.json"))+sorted(root.glob("*-mixed-*.json")):
        row=read(file)
        if "metrics" not in row or row.get("tag")!=file.stem:
            continue
        mode,kind,n=row["tag"].split("-")
        ref=f"S-{kind}-{n}"
        base=read(root/(ref+".json"))
        k=row["k"]
        for key in ("k","n","kind","shape","dtype","sampling","input_sha256","predicted_positions"):
            require(row[key]==base[key],key)
        require(row["shape"]==[k,262144] and row["dtype"]=="float32-le","logits")
        for obj in (row,base):
            for ext in (".input",".ids",".bin"):
                name=obj["tag"]+ext
                if ext!=".bin" or (root/name).exists():
                    require(digest(root/name)==obj["files"][name],name)
        for ext in (".ids",".input"):
            require(row["files"][file.stem+ext]==base["files"][ref+ext],ext)
        require(row["reference_sha256"]==base["files"][ref+".bin"],ref)
        m=row["metrics"]
        require(len(m["rows"])==k and all(math.isfinite(v) for r in m["rows"] for v in r),"coverage")
        kl,d,t,five,mx=zip(*m["rows"])
        a=sorted(kl)
        q=(len(a)-1)*0.99
        i=int(q)
        p99=a[i]+(a[i+1]-a[i])*(q-i)
        expected=dict(kl=st.mean(kl),p99=p99,nll=st.mean(d),ppl_ratio=math.exp(st.mean(d)),
                      top1=st.mean(t),top5=st.mean(five),max_logits=max(mx),max_kl=max(a))
        require(all(math.isclose(m[x],v,rel_tol=1e-13) for x,v in expected.items()),file.stem)
        mismatch=[j for j,v in enumerate(t) if not v]
        ok=st.mean(kl)<=.001 and p99<=.01 and st.mean(t)>=.99 and abs(st.mean(d))<=.01
        require(m["passed"]==ok and mismatch==m["mismatch"],"gate")
        role="candidate"
        if mode in ("Probe6","Probe7"):
            role="diagnostic"
        elif mode in ("G","Clear","Stage","Up"):
            role="excluded"
        elif mode in ("G0","Clear0","Stage0","Same","Copy"):
            role="control"
        elif mode=="B":
            role="baseline"
        records.append(dict(mode=mode,role=role,kind=kind,n=int(n),k=k,**expected,passed=ok,
                            mismatch=mismatch,peak_index=kl.index(max(kl)),ref_sha256=row["reference_sha256"],
                            logits_sha256=row["files"][file.stem+".bin"],key=row["key"]))
    require(records,"no results")
    units={path.stem:read(path) for path in sorted(root.glob("*-summary.json"))
           if path.stem.startswith(("expert-","scale"))}
    sweep=Path(__file__).parent/"SWEEP.csv"
    with sweep.open() as src:
        history=[r for r in csv.DictReader(src) if r["config"] in ("S","B8192")]
    require(sum(r["config"]=="S" for r in history)==12,"S archive")
    dest.mkdir(exist_ok=True,parents=True)
    for data_file,output in (("route-diff.json","L2-routes.json"),("controls.json","L2-controls.json")):
        if (root/data_file).exists():
            (dest/output).write_text(json.dumps(read(root/data_file),indent=2,allow_nan=False)+"\n")
    state_diff(root,dest,records)
    import array
    boundaries=[]
    for row in records:
        if row["role"]=="excluded" or row["kind"]!="fixed" or row["n"]!=256:
            continue
        tag=row["mode"]+"-fixed-256"
        for p in sorted(root.glob("S-fixed-256-*.f32")):
            suffix="-".join(p.stem.split("-")[-3:])
            others=list(root.glob(tag+"*-"+suffix+".f32"))
            if not others: continue
            require(len(others)==1,"ambiguous MTP observation")
            other=others[0]
            for f,key in ((p,"S-fixed-256"),(other,tag)):
                require(digest(f)==read(root/(key+".json"))["files"][f.name],"feature integrity")
            a,b=(array.array("f",f.read_bytes()) for f in (p,other))
            if sys.byteorder!="little":
                a.byteswap()
                b.byteswap()
            require(len(a)==len(b) and all(math.isfinite(v) for data in (a,b) for v in data),"MTP")
            mx,i=max((abs(x-y),i) for i,(x,y) in enumerate(zip(a,b)))
            boundaries.append(dict(mode=row["mode"],end_step_pos=suffix,width=len(a),
                                   max_abs=mx,index=i,S=a[i],candidate=b[i],
                                   S_sha256=digest(p),candidate_sha256=digest(other)))
    if boundaries:
        with (dest/"L2-features.csv").open("w") as out:
            writer=csv.DictWriter(out,fieldnames=list(boundaries[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(boundaries)
    for name,rows in (("quality",records),("performance",history)):
        with (dest/f"L2-{name}.csv").open("w") as out:
            writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (dest/f"L2-{name}.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    (dest/"L2-units.json").write_text(json.dumps(units,indent=2,allow_nan=False)+"\n")
    print("audited",len(records),"comparisons",len(units),"units",len(history),"archived speed rows")


if __name__=="__main__" and sys.argv[1:2]==["report"]:
    report(Path(sys.argv[2]),Path(sys.argv[3]))
    sys.exit(0)

import lws as s

p, W, H = s.p, s.W, s.H
p.port = p.policy.SETTINGS["port"] = 19633
check, sha, read = s.check, s.sha, s.read
cases = [(256, 128, "fixed"), (8192, 256, "fixed"), (8192, 256, "mixed")]

# Observe existing calls only. Never split an input batch or request extra graph outputs.
observer = r"""
static int length;
static int seen[3];
static int decision;
static void boundary(llama_context * ctx, int before) {
    if (llama_model_n_layer(llama_get_model(ctx)) < 40) return;
    int end = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
    int at = target ? step : 0;
    if (!target && !std::ifstream(dir+"length").good()) return;
    if (!target) {
        std::ifstream(dir+"length") >> length;
        decision = 0;
        for (auto & i : seen) i = 0;
    }
    if (end < length-36 || (target && (ctx != target || seen[decision]))) return;
    if (target) seen[decision] = 1;
    fprintf(stderr,"L2EDGE %p %d %d %d %d %d\n",(void*)ctx,length,before,end,at,decision);
    std::string path;
    std::ifstream(dir+"capture") >> path;
    if (path.empty()) return;
    path = dir + path + "-" + std::to_string((uintptr_t)ctx) + "-" + std::to_string(end) + "-" + std::to_string(at);
    int width = llama_model_n_embd_nextn(llama_get_model(ctx));
    if (width>0) {
        std::vector<float> f(width);
        for (int pos : {length-36,length-4,length,end}) {
            if (pos<=before || pos>end) continue;
            if (llama_get_embeddings_nextn_rows(ctx,pos-before-1,1,f.data())) {
                std::ofstream(path+"-"+std::to_string(pos)+".f32",std::ios::binary)
                    .write((char*)f.data(),width*sizeof(float));
            }
        }
    }
    size_t n=llama_state_seq_get_size(ctx,0);
    if (!n || n>size_t(1024)*1024*1024) return;
    std::vector<uint8_t> bytes(n);
    size_t got=llama_state_seq_get_data(ctx,bytes.data(),n,0);
    if (got && got<=n) {
        std::ofstream file(path+".state",std::ios::binary);
        for (size_t i=0;i<got;i+=4096) {
            uint64_t h=14695981039346656037ULL;
            for (size_t j=i;j<std::min(i+4096,got);++j) h=(h^bytes[j])*1099511628211ULL;
            file.write((char*)&h,sizeof(h));
        }
        fprintf(stderr,"L2STATE %s %zu\n",path.c_str(),got);
    }
}
"""


route_code=r"""
#include "ggml-backend.h"
static thread_local int32_t stable_ids[320];
static thread_local size_t pending_n;
static thread_local bool ready_ids;
static thread_local llama_context *route_context;
static thread_local bool routing;

extern "C" void ggml_backend_tensor_get_async(ggml_backend_t b,const ggml_tensor *t,void *d,size_t o,size_t n){
    static auto get=next<decltype(&ggml_backend_tensor_get_async)>("ggml_backend_tensor_get_async");
    get(b,t,d,o,n);
    if(routing && t->type==GGML_TYPE_I32 && !o && n>40 && n<=1280 && n%40==0 &&
       n==ggml_nbytes(t)){
        ggml_backend_synchronize(b);
        pending_n=n/4;
        for(size_t i=0;i<pending_n;i++) stable_ids[i]=((const int32_t*)d)[i];
        ready_ids=true;
    }
}
extern "C" void ggml_backend_tensor_set_async(ggml_backend_t b,ggml_tensor *t,const void *d,size_t o,size_t n){
    static auto set=next<decltype(&ggml_backend_tensor_set_async)>("ggml_backend_tensor_set_async");
    if(routing && ready_ids && t->type==GGML_TYPE_I32 && !o && n==2048){
        auto *map=(const int32_t*)d;
        std::string out="L2SLOT "+std::to_string(pending_n/10)+" "+t->name;
        for(size_t j=0;j<pending_n;j++) {
            int e=stable_ids[j];
            if(e<0 || e>=512) { ready_ids=false; set(b,t,d,o,n); return; }
            out+=" "+std::to_string(e)+","+std::to_string(map[e]);
        }
        fprintf(stderr,"%s\n",out.c_str());
        ready_ids=false;
    }
    set(b,t,d,o,n);
}
"""

def missing_routes():
    # Only the missing CPU/GPU assignments and main state at 220,252,256.
    p.verify_environment()
    ref=read(W/"S-fixed-256.json")
    check(all(sha(W/x)==h for x,h in ref["files"].items()),"S drift")
    case="S-route"
    target=W/(case+".json")
    key=p.data.digest([ref["key"],sha(H/"mtp_hook.cpp"),route_code,observer,sha(p.F/"libllama.so.1")])
    if target.exists():
        row=read(target)
        check(row["count"]==8*28 and len(row["edges"])==3,"coverage")
        check(key==row["key"] and all(sha(W/x)==h for x,h in row["files"].items()),"route drift")
        return
    check(not list(W.glob("S-route*.log")),"inspect prior route capture")
    src=p.fiddler_build.SRC
    code=(H/"mtp_hook.cpp").read_text()
    subset=observer[:observer.index("    int width =")] + observer[observer.index("    size_t n=llama_state"):]
    code=s.replace(code,"int32_t llama_process(",route_code+subset+"\nint32_t llama_process(")
    code=s.replace(code,"int         rc      = process(ctx, type, batch);",r"""
    bool observe=type==LLAMA_PROCESS_TYPE_DECODE && std::ifstream(dir+"length").good();
    if(observe && !route_context) route_context=ctx;
    routing=observe && ctx==route_context;
    ready_ids=false;
    int before=routing ? llama_memory_seq_pos_max(llama_get_memory(ctx),0)+1 : 0;
    int rc=process(ctx,type,batch);
    if (routing && !rc) boundary(ctx,before);
    routing=false;""")
    (W/"routes.cpp").write_text(code)
    p.sp.run(["g++","-O3","-std=c++17","-shared","-fPIC",
              *["-I"+str(src/x) for x in ("include","common","ggml/include")],
              W/"routes.cpp","-ldl","-o",W/"routes.so"],check=True)
    session=case+"-"+str(time.time_ns())
    with s.launch(session,p.F,256,dict(LD_PRELOAD=str(W/"routes.so"),MTP_DIR=str(W))):
        args=read(W/(session+".args.json"))
        check(args["libs"][str(p.F/"libllama.so.1")]==sha(p.F/"libllama.so.1"),"S library")
        ids=read(W/"S-fixed-256.input")
        check(ids==s.payload(256,"fixed"),"inputs")
        check(not (W/"request").exists(),"pending request")
        (W/"length").write_text("256")
        (W/"capture").write_text(case)
        try:
            reply=p.client.fetch("/completion",dict(prompt=ids,n_predict=1,cache_prompt=False,
                                return_tokens=True,**p.data.SAMPLING))
            check(not reply["timings"]["cache_n"] and not reply["truncated"],"history")
        finally:
            (W/"length").unlink()
            (W/"capture").unlink()
    log=(W/(session+".log")).read_text()
    rows=[x for x in log.splitlines() if x.startswith("L2SLOT ")]
    edges=[x for x in log.splitlines() if x.startswith("L2EDGE ")]
    files={x.name:sha(x) for x in W.glob(case+"*.state")}
    files[session+".log"]=sha(W/(session+".log"))
    p.save(target,dict(session=session,key=key,edges=edges,files=files,count=len(rows)))
    print("route coverage",len(rows),edges,flush=True)
    check(len(rows)==8*28 and len(edges)==3,"inspect coverage")
    p.verify_environment()


def route_diff():
    # Analysis only. These records are never an input to inference or to placement.
    ref=read(W/"S-route.json")
    check(all(sha(W/x)==h for x,h in ref["files"].items()),"route source")
    def log(row):
        return (W/(row["session"]+".log")).read_text().splitlines()
    lines=[x.split() for x in log(ref) if x.startswith("L2SLOT ")]
    check(len(lines)==224,"host coverage")
    base=read(W/"Stage0-fixed-256.json")
    layers=sorted({int(x.split()[2]) for x in log(base) if x.startswith("L2ROUTE 1 ")})
    check(len(layers)==28,"layers")
    source={}
    cursor=0
    for block in range(8):
        for index,i in enumerate(layers):
            r=lines[block*28+index]
            size=int(r[1])
            check(size==(28 if block==6 else 32) and len(r)==size*10+3 and r[2].endswith("-"+str(i)),"order")
            row=[list(map(int,x.split(","))) for x in r[-size*10:]]
            for j,(e,slot) in enumerate(row):
                source[i,cursor+j//10,j%10]=(e,int(slot>=1595),slot)
        cursor+=size
    check(cursor==252 and len(source)==70560,"S coverage")
    results={}
    for tag in ("G0","Stage0","Clear0","Same","Keep","Restore4","Aligned4","Project5","Compact5","Exact6","Probe6","Pressure7","Carry7","Probe7","Rank8","Mean9"):
        file=W/(tag+"-fixed-256.json")
        if not file.exists():
            continue
        cursor={i:0 for i in layers}
        diffs={}
        for row in log(read(file)):
            if not row.startswith("L2ROUTE "):
                continue
            _,scan,i,n,*pairs=row.split()
            i,n=int(i),int(n)
            if cursor[i]>=252:
                continue
            check(len(pairs)==n*10 and int(scan)==int(cursor[i]<220),"window")
            for j,item in enumerate(pairs):
                e,slot,cpu=map(int,item.split(","))
                pos=cursor[i]+j//10
                entry=source[i,pos,j%10]
                section="lw" if pos<220 else "tail"
                for name,idx,value in (("expert",0,e),("cpu",1,cpu),("slot",2,slot)):
                    r=diffs.setdefault(section+"_"+name,dict(count=0,first=None))
                    if value!=entry[idx]:
                        r["count"]+=1
                        key=[pos//32 if pos<220 else 7,i,pos,j%10]
                        if not r["first"] or key<r["first"][:4]:
                            r["first"]=key+[list(entry),[e,cpu,slot]]
            cursor[i]+=n
        check(set(cursor.values())=={252},"candidate coverage")
        results[tag]=diffs
    p.save(W/"route-diff.json",results)
    print("S route differences",results,flush=True)

def instrument():
    src = p.fiddler_build.SRC
    code = (H/"mtp_hook.cpp").read_text()
    code = s.replace(code, "int32_t llama_process(", observer+"\nint32_t llama_process(")
    code = s.replace(code, "int         rc      = process(ctx, type, batch);",
                     """int before = llama_memory_seq_pos_max(llama_get_memory(ctx),0)+1;
    int rc = process(ctx,type,batch);
    if (!rc && type==LLAMA_PROCESS_TYPE_DECODE) boundary(ctx,before);""")
    code = s.replace(code, 'record("accept",', 'decision = r.size()>1 ? 1 : 2;\n    record("accept",')
    (W/"observe2.cpp").write_text(code)
    p.sp.run(["g++","-O3","-std=c++17","-shared","-fPIC",
              *["-I"+str(src/x) for x in ("include","common","ggml/include")],
              W/"observe2.cpp","-ldl","-o",W/"separate.so"],check=True)


def compare(ref, tag, k):
    metrics = p.compare(ref,tag,k)
    lines = p.out("env",f"PP_ROWS={k}",W/"compare",W/(ref+".bin"),W/(tag+".bin"),W/(ref+".ids"))
    rows = [list(map(float,line.split())) for line in lines.splitlines()]
    metrics["mismatch"] = [i for i,r in enumerate(rows) if not r[2]]
    metrics["columns"] = ["kl","delta_nll","top1","top5","max_abs"]
    metrics["rows"] = rows
    return metrics



def replay(bits=0,lib=None):
    import collections
    p.free()
    base=H/"fiddler-cal.cpp"
    src=base.read_text().split("template<class F>")[0]+r"""
#include "ggml-cuda.h"
#include <cstring>
int main(int argc,char **argv){
    GGML_ASSERT(argc==3);
    auto file=gguf_init_from_file(argv[1],{true,nullptr});
    GGML_ASSERT(file);
    std::ifstream in(argv[1],std::ios::binary);
    auto cpu=ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu,8);
    auto gpu=ggml_backend_cuda_init(0);
    GGML_ASSERT(cpu && gpu);
    const int d=768,f=4096;
    std::vector<float> input(32*d);
    GGML_ASSERT(std::ifstream(argv[2],std::ios::binary).read((char*)input.data(),input.size()*4));

    std::vector<int> ids(320),host(320);
    for(int j=0;j<320;j++) GGML_ASSERT(std::cin>>ids[j]>>host[j]);
    auto load=[&](const char *name,int nx,int ny){
        int i=gguf_find_tensor(file,name);
        GGML_ASSERT(i>=0 && gguf_get_tensor_type(file,i)==GGML_TYPE_MXFP4);
        auto ne=gguf_get_tensor_ne(file,i);
        GGML_ASSERT(ne[0]==nx && ne[1]==ny && ne[2]==512);
        std::vector<char> v(ggml_row_size(GGML_TYPE_MXFP4,nx)*ny*512);
        in.seekg(gguf_get_data_offset(file)+gguf_get_tensor_offset(file,i));
        GGML_ASSERT(in.read(v.data(),v.size()));
        return v;
    };
    auto up=load("blk.3.ffn_up_exps.weight",d,f), down=load("blk.3.ffn_down_exps.weight",f,d);
    std::vector<float> weights(320),route(32*d);
    auto fetch=[&](std::string name,std::vector<float> &x){
        auto path=std::string(argv[2]);
        std::ifstream raw(path.substr(0,path.rfind('/')+1)+name+".raw",std::ios::binary);
        GGML_ASSERT(raw.read((char*)x.data(),x.size()*4));
    };
    fetch("ffn_moe_weights_scaled",weights);
    fetch("route",route);
    std::vector<std::vector<float>> results;
    for(auto be:{cpu,gpu}){
        auto ctx=ggml_init({4<<20,nullptr,true});
        auto u=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,d,f,512);
        auto w=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,f,d,512);
        auto id=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,10,32);
        auto x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,d,1,32);
        auto a=ggml_mul_mat_id(ctx,u,x,id);
        auto b=ggml_sqr(ctx,ggml_relu(ctx,ggml_scale(ctx,ggml_tanh(ctx,ggml_scale(ctx,a,1.f/16)),16.f)));
        auto c=ggml_mul_mat_id(ctx,w,b,id);
        auto graph=ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,c);
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);
        GGML_ASSERT(buf);
        ggml_backend_tensor_set(u,up.data(),0,up.size());
        ggml_backend_tensor_set(w,down.data(),0,down.size());
        ggml_backend_tensor_set(x,input.data(),0,input.size()*4);
        ggml_backend_tensor_set(id,ids.data(),0,ids.size()*4);
        GGML_ASSERT(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
        for(auto t:{a,b,c}){
            std::vector<float> y(ggml_nelements(t));
            ggml_backend_tensor_get(t,y.data(),0,y.size()*4);
            for(float v:y) GGML_ASSERT(std::isfinite(v));
            results.push_back(std::move(y));
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    auto show=[](const char *label,int pos,int rank,int expert,const float *a,const float *b,int n){
        int first=-1,at=0,neq=0;
        float mx=0;
        for(int j=0;j<n;j++) {
            if(a[j]!=b[j]){ if(first<0)first=j; ++neq; }
            if(fabsf(a[j]-b[j])>mx){mx=fabsf(a[j]-b[j]);at=j;}
        }
        printf("%s %d %d %d %d %d %.10g %d %.10g %.10g\n",label,pos,rank,expert,first,neq,mx,at,a[at],b[at]);
    };
    auto quant=[](const float *x,int n,bool device){
        std::vector<float> y(n+n/32);
        for(int k=0;k<n;k+=32){
            float mx=0;
            for(int l=0;l<32;l++) mx=std::max(mx,fabsf(x[k+l]));
            float inv=mx?127.f/mx:0.f;
            for(int l=0;l<32;l++){
                float t=x[k+l]*inv;
                y[k+l]=device?roundf(t):nearbyintf(t);
            }
            y[n+k/32]=device?(mx?1.f/inv:0.f):ggml_fp16_to_fp32(ggml_fp32_to_fp16(mx/127.f));
        }
        return y;
    };

    auto refdot=[](const std::vector<char> &mat,int e,int m,int n,const std::vector<float> &q){
        const int values[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
        std::vector<float> answer(m);
        for(int row=0;row<m;row++){
            double sum=0;
            auto *p=(const unsigned char*)mat.data()+size_t(e*m+row)*(n/32)*17;
            for(int k=0;k<n;k+=32,p+=17){
                int dot=0;
                for(int i=0;i<16;i++){
                    dot+=values[p[1+i]&15]*int(q[k+i])+values[p[1+i]>>4]*int(q[k+i+16]);
                }
                sum+=std::ldexp(double(dot)*q[n+k/32],int(*p)-128);
            }
            answer[row]=float(sum);
        }
        return answer;
    };
    for(int t=0;t<32;t++){
        std::vector<float> mixed(d),full(d);
        auto qa=quant(&input[t*d],d,false),qb=quant(&input[t*d],d,true);
        show("input_q_model",t,-1,-1,qa.data(),qb.data(),d);
        show("input_scale_model",t,-1,-1,qa.data()+d,qb.data()+d,d/32);
        for(int rank=0;rank<10;rank++){
            int j=t*10+rank;
            if(host[j]){
                auto cpu_ref=refdot(up,ids[j],f,d,qa),gpu_ref=refdot(up,ids[j],f,d,qb);
                show("cpu_up_vs_fp16scale",t,rank,ids[j],&results[0][j*f],cpu_ref.data(),f);
                show("gpu_up_vs_fp32scale",t,rank,ids[j],&results[3][j*f],gpu_ref.data(),f);
                show("gpu_up_vs_fp16scale",t,rank,ids[j],&results[3][j*f],cpu_ref.data(),f);
                show("up",t,rank,ids[j],&results[0][j*f],&results[3][j*f],f);
                show("activation",t,rank,ids[j],&results[1][j*f],&results[4][j*f],f);
                auto a=quant(&results[1][j*f],f,false),b=quant(&results[4][j*f],f,true);
                show("down_q_model",t,rank,ids[j],a.data(),b.data(),f);
                show("down_scale_model",t,rank,ids[j],a.data()+f,b.data()+f,f/32);
                show("down",t,rank,ids[j],&results[2][j*d],&results[5][j*d],d);
            }
            for(int k=0;k<d;k++) {
                mixed[k]+=weights[j]*results[host[j]?2:5][j*d+k];
                full[k]+=weights[j]*results[5][j*d+k];
            }
        }
        show("replay_vs_tap",t,-1,-1,full.data(),&route[t*d],d);
        show("aggregate",t,-1,-1,mixed.data(),full.data(),d);
    }
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    gguf_free(file);
}
"""
    src="#include <iostream>\n"+src
    name=f"scale{bits}" if bits else "expert"
    if bits:
        src="#include <dlfcn.h>\n"+src
        src=s.replace(src,"    for(auto be:{cpu,gpu}){", """
    unsigned char selection[320];
    for(int i=0;i<320;i++) selection[i]=host[i]*atoi(getenv("L2_SCALE"));
    auto send=reinterpret_cast<void (*)(const unsigned char *,int)>(dlsym(RTLD_DEFAULT,"l2_upload"));
    GGML_ASSERT(send);
    send(selection,320);
    for(auto be:{cpu,gpu}){""")
        src=s.replace(src,"    ggml_backend_free(gpu);","    send(nullptr,0);\n    ggml_backend_free(gpu);")
    (W/(name+".cpp")).write_text(src)
    libs=["libggml.so.1","libggml-cpu.so.1","libggml-cuda.so.1","libggml-base.so.1"]
    env=dict(os.environ,LD_LIBRARY_PATH=str(p.F),GGML_CPU_NANO_FUSE="1")
    if bits: env.update(LD_LIBRARY_PATH=str(lib)+":"+str(p.F),L2_SCALE=str(bits),LW_CHECK="1")
    p.sp.run(["g++","-std=c++17","-O3","-ffp-contract=off","-I"+str(p.fiddler_build.SRC/"ggml/include"),
              W/(name+".cpp"),*[p.F/x for x in libs],"-o",W/name,"-ldl"],env=env,check=True)
    def selected(tag):
        row=read(W/f"{tag}-fixed-256.json")
        line=next(x for x in (W/(row["session"]+".log")).read_text().splitlines() if x.startswith("L2ROUTE 1 3 32 "))
        return [int(x.split(",")[0]) for x in line.split()[4:]]
    ids=selected("Stage")
    check(len(ids)==320 and ids==selected("Stage0")==selected("G0"),"IDs")
    counts=collections.Counter(ids)
    mask=next(x.split()[2] for x in (p.F/"table").read_text().splitlines() if set(x.split()[:2])=={"768","4096"})
    g=read(W/"G0-fixed-256.json")
    log=(W/(g["session"]+".log")).read_text()
    line=next(x for x in log.splitlines() if x.startswith("L2ROUTE 1 3 32 "))
    # Warmup maps layer 3 to 0..511. Check against both independent archived hashes.
    assigned=[int(x.split(",")[0]!=x.split(",")[1]) for x in line.split()[4:]]
    pairs=[(i//10,i%10,e) for i,e in enumerate(ids) if assigned[i]]
    check(all(mask[counts[e]-1]=="1" for _,_,e in pairs),"table")
    import struct
    def fnv(raw):
        h=14695981039346656037
        for b in raw:
            h=((h^b)*1099511628211)&((1<<64)-1)
        return h
    check(fnv(struct.pack("<320i",*ids))==14828108784495498992,"first S selection")
    check(fnv(bytes(1-x for x in assigned))==13015504573205575887,"first S placement")
    check(len(set(e for _,_,e in pairs))==87,"first CPU population")
    latent=W/"dump-Stage/latent.raw"
    check(sha(latent)==sha(W/"dump-G/latent.raw"),"latent")
    rows=p.sp.check_output([W/name,p.fiddler_build.MODEL,latent],text=True,env=env,
            input="".join("%d %d\n"%r for r in zip(ids,assigned)))
    (W/(name+".txt")).write_text(rows)
    summary={}
    for line in rows.splitlines():
        label,*fields=line.split()
        data=list(map(float,fields))
        r=summary.setdefault(label,dict(count=0,differing=0,first=None,worst=None))
        r["count"]+=1
        if data[4]:
            r["differing"]+=1
            if not r["first"]: r["first"]=data
        if not r["worst"] or data[5]>r["worst"][5]: r["worst"]=data
    check(summary["up"]["count"]==len(pairs),"expert coverage")
    p.save(W/(name+"-summary.json"),dict(columns="position rank expert first_index differences max_abs index a b".split(),
            results=summary,model="quantization fields are CPU simulations",input=sha(latent),library=sha((lib or p.F)/"libggml-cuda.so.1"),source=sha(W/(name+".cpp"))))
    if not bits: print(json.dumps(summary),flush=True)

def change_stage(inc):
    inc=s.replace(inc,"    reset_group(g);\n    ok(cudaStreamCreate",r"""
    if (std::getenv("L2_KEEP")) {
        GGML_ASSERT(g.n_slots==1595 && faces==1);
        download(g);
        auto saved=g.lru;
        std::vector<uint32_t> carry;
        std::vector<std::vector<int>> cpu_lists, slots;
        for (int i:ls) {
            carry.push_back(layers[i].cpu_acc);
            cpu_lists.push_back(layers[i].cpu_experts);
            slots.emplace_back(saved.slot_map[i],saved.slot_map[i]+512);
        }
        revive=[this,&g,backend,saved,carry,cpu_lists,slots]() mutable {
            auto & a=g.lru;
            a=saved;
            for(size_t z=0;z<g.layers.size();z++) {
                int i=g.layers[z];
                auto & layer_i=layers[i];
                layer_i.cpu_acc=carry[z];
                layer_i.cpu_experts=cpu_lists[z];
                for(int e:cpu_lists[z]) ((int32_t*)layer_i.cpu_map->data)[e]=e;
                for(int e=0;e<512;e++) {
                    int old=slots[z][e];
                    a.slot_map[i][e]=old>=512 ? old : a.empty;
                }
            }
            // Put all empty slots ahead of occupied class-0 entries; preserve class LRU order.
            a.reset_slots(g.n_slots);
            for (int c=0;c<moe_cache_lru::n_class;c++) {
                for(int j=saved.head[c];j>=0;j=saved.next[j]) {
                    if(j<512 || saved.key_of[j]<0) continue;
                    a.key_of[j]=saved.key_of[j];
                    a.n_filled++;
                    a.move(j,c);
                }
            }
            int kept=a.n_filled;
            for (auto item:copied) {
                int slot=item.first,key=item.second;
                int i=a.key_layer(key),e=a.key_expert(key);
                GGML_ASSERT(slot>=512 && slot<1595 && a.key_of[slot]<0 && a.slot_map[i][e]>=1595);
                auto & li=layers[i];
                if(li.cpu_map) ((int32_t*)li.cpu_map->data)[e]=-1;
                auto & v=li.cpu_experts;
                v.erase(std::remove(v.begin(),v.end(),e),v.end());
                a.slot_map[i][e]=slot;
                a.key_of[slot]=key;
                a.use(i,key);
                a.move(slot,a.class_of(key));
                ++a.n_filled;
            }
            int checked=0;
            for(int i:g.layers) for(int e=0;e<512;e++){
                int slot=a.slot_map[i][e];
                if(slot>=g.n_slots) continue;
                GGML_ASSERT(slot>=512 && a.key_of[slot]==a.make_key(i,e));
                GGML_ASSERT(!layers[i].cpu_map || ((int32_t*)layers[i].cpu_map->data)[e]<0);
                checked++;
                if(sweep::check) for(size_t j=0;j<2;++j) {
                    auto *w=layers[i].experts[j];
                    size_t bytes=w->nb[2];
                    std::vector<char> tmp(bytes);
                    ggml_backend_tensor_get(g.banks[j],tmp.data(),slot*bytes,bytes);
                    GGML_ASSERT(!memcmp(tmp.data(),(char*)w->data+e*bytes,bytes));
                }
            }
            GGML_ASSERT(checked==a.n_filled);
            fprintf(stderr,"L2KEEP %d %d %zu %d\n",saved.n_filled,kept,copied.size(),checked);
            copied.clear();
        };
        free_slots.clear();
        for(int j=g.n_slots-1;j>=512;j--) if(saved.key_of[j]<0) free_slots.push_back(j);
    }
    reset_group(g);
    ok(cudaStreamCreate""")
    inc=s.replace(inc,"auto & tr=sweep::transfer;\nauto & ls",r"""
static thread_local std::function<void()> revive,stash;
static thread_local std::vector<std::pair<int,int>> copied;
static thread_local std::vector<int> free_slots;
auto & tr=sweep::transfer;
auto & ls""")
    inc=s.replace(inc,"        reset_group(g);",r"""
        if(stash) { stash(); stash={}; }
        reset_group(g);
        if(revive) { revive(); revive={}; }""")
    inc=s.replace(inc,"    if (tr.current>=0) {",r"""
    if(stash) { stash(); stash={}; }
    if (tr.current>=0) {""")
    inc=s.replace(inc,"    tr.current=il;",r"""
    tr.current=il;
    if(revive && std::getenv("L2_COPY")) {
        stash=[&g,il,ok]() {
            std::vector<int> order;
            auto & freq=sweep::stats[il].count;
            for(int e=0;e<512;e++) if(freq[e]) order.push_back(e);
            std::stable_sort(order.begin(),order.end(),[&](int a,int b){return freq[a]>freq[b];});
            for(int e:order) {
                if(free_slots.empty()) break;
                int slot=free_slots.back();
                if(slot>=512+int(copied.size())) {
                    if(copied.size() >= (size_t) (std::find(g.layers.begin(),g.layers.end(),il)-g.layers.begin()+1)*1083/28) break;
                }
                int key=g.lru.make_key(il,e);
                if(retained.count(key)) continue;
                free_slots.pop_back();
                for(auto * bank:g.banks) {
                    size_t bytes=bank->nb[2];
                    auto *base=(char*)bank->data;
                    ok(cudaMemcpy(base+slot*bytes,base+e*bytes,bytes,cudaMemcpyDeviceToDevice));
                }
                copied.emplace_back(slot,key);
            }
        };
    }""")
    inc=inc.replace("static thread_local std::vector<int> free_slots;", "static thread_local std::vector<int> free_slots,retained;")
    inc=inc.replace("free_slots.clear();","free_slots.clear(); retained.assign(saved.key_of.begin()+512,saved.key_of.end());")
    inc=inc.replace("retained.count(key)","std::find(retained.begin(),retained.end(),key)!=retained.end()")
    return s.replace(inc,"for(int e:ids) GGML_ASSERT", "if(revive) for(int e:ids) ++sweep::stats[il].count[e];\nfor(int e:ids) GGML_ASSERT")

def diagnose():
    import csv
    import traceback
    def log(mode):
        return (W/(read(W/(mode+"-fixed-256.json"))["session"]+".log")).read_text()
    def routes(mode):
        data={}
        offsets={}
        for line in log(mode).splitlines():
            if not line.startswith("L2ROUTE "): continue
            _,scan,il,n,*pairs=line.split()
            il,n,scan=map(int,(il,n,scan))
            start=offsets.get((scan,il),0 if scan else 220)
            if not scan and n not in (4,32): continue
            if start>=256: continue
            check(len(pairs)==n*10,"rank count")
            for i,token in enumerate(pairs):
                data[(start+i//10,il,i%10)]=tuple(map(int,token.split(",")))
            offsets[(scan,il)]=start+n
        return data
    def diff(a,b):
        aa,bb=routes(a),routes(b)
        result={}
        for field in range(3):
            keys=sorted(k for k in aa.keys()&bb.keys() if aa[k][field]!=bb[k][field])
            result[("expert","slot","cpu")[field]]=[len(keys),[keys[0],aa[keys[0]],bb[keys[0]]] if keys else None]
        result["coverage"]=[len(aa),len(bb),len(set(aa)^set(bb))]
        return result
    report={}
    names=["Stage0","Clear0","G0","Same","Keep","Copy"]
    for mode in names:
        if not (W/(mode+"-fixed-256.json")).exists(): continue
        row=read(W/(mode+"-fixed-256.json"))
        ref=read(W/"S-fixed-256.json")
        check(row["reference_sha256"]==sha(W/"S-fixed-256.bin")==ref["files"]["S-fixed-256.bin"],"reference")
        report[mode]=dict(routes=diff("Stage0",mode),logits=sha(W/(mode+"-fixed-256.bin")),
                          metrics={k:v for k,v in row["metrics"].items() if k!="rows"},
                          notes=[line for line in log(mode).splitlines() if line.startswith(("L2CLEAR","L2KEEP","L2SAME"))])
    p.save(W/"controls.json",report)
    print("controls",json.dumps(report),flush=True)
    with (W/"quality.csv").open("w") as f:
        out=csv.writer(f)
        columns="kl p99 top1 nll max_kl top5 ppl_ratio passed mismatch".split()
        out.writerow(["mode",*columns])
        for mode in ["B",*report]:
            metrics=read(W/(mode+"-fixed-256.json"))["metrics"]
            out.writerow([mode,*[metrics[x] for x in columns]])
    return report


def campaign():
    import traceback
    failures=[]
    p.state.update(stage="controls audit")
    report=diagnose()
    check(report["Stage0"]["logits"]==sha(W/"B-fixed-256.bin"),"route logging perturbed B")
    for ref in ("S-fixed-256","S-fixed-8192","B-fixed-256"):
        row=read(W/(ref+".json"))
        check(all(sha(W/x)==h for x,h in row["files"].items()),"dependency "+ref)
    instrument()
    for stage,fn in [("expert",replay),("relink",build_control)]:
        p.state.update(stage=stage)
        try:
            fn()
        except Exception:
            traceback.print_exc()
            failures.append(stage)
            if stage=="relink": raise
    for mode in ("Same","Keep","Copy"):
        p.state.update(stage=mode)
        try:
            run(mode,1 if mode=="Same" else 2)
            diagnose()
        except Exception:
            traceback.print_exc()
            failures.append(mode)
            if any(x in (W/(path.name)).read_text().lower() for path in W.glob(mode+"-*.log")
                   for x in ("out of memory","cuda error","ggml_assert")):
                break
    edge_report()
    p.verify_environment()
    check(not failures,str(failures))


# Corrections apply only inside staged MoE callbacks. The device selection follows
# the original token/rank, not the order of compacted MMQ rows.
cuda_src=r"""
static __device__ unsigned char l2_route[320];
static __device__ unsigned long long l2_ops[3];
extern "C" __attribute__((visibility("default"))) void l2_upload(const unsigned char *rows, int size) {
    unsigned char packed[320]={};
    GGML_ASSERT(size>=0 && size<=320);
    if (size) memcpy(packed,rows,size);
    CUDA_CHECK(cudaMemcpyToSymbol(l2_route,packed,sizeof(packed)));
    if (!size && getenv("LW_CHECK")) {
        unsigned long long v[3]={};
        CUDA_CHECK(cudaMemcpyFromSymbol(v,l2_ops,sizeof(v)));
        fprintf(stderr,"L2MMQ %llu %llu %llu\n",v[0],v[1],v[2]);
    }
}
static __global__ void l2_scales(block_q8_1_mmq *buf,const int *index,int rows,int width,int bit) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=rows*(width/128)) return;
    int row=index[k%rows];
    if(row<0 || row>=rows || !(l2_route[row]&bit)) return;
    if(k<rows) atomicAdd(&l2_ops[bit-1],1ULL);
    #pragma unroll
    for(int b=0;b<4;++b) buf[k].d4[b]=__half2float(__float2half_rn(buf[k].d4[b]));
}

static __device__ __forceinline__ int l2_fp4(unsigned char code) {
    const signed char values[8]={0,1,2,3,4,6,8,12};
    return (code & 8) ? -values[code & 7] : values[code & 7];
}
// 16 threads reconstruct the two 8-lane accumulators of the deployed AVX2 dot.
// Only the rows estimated to be on CPU in stable are touched.
static __global__ void l2_sum(const block_q8_1_mmq *buf, const int *index,
        const int *ids,int stride,const block_mxfp4 *w,float *dst,int rows,int width,int height,int bit) {
    int flat=index[blockIdx.y];
    if(flat<0 || flat>=rows || !(l2_route[flat]&bit)) return;
    int expert=ids[(flat/10)*stride+flat%10];
    if(expert<0) return;
    int col=(blockIdx.x*blockDim.x+threadIdx.x)/16;
    int lane=threadIdx.x%16;
    int offset=4*(lane%8);
    float acc=0.0f;
    for(int j=lane/8;j<width/32;j+=2){
        const block_mxfp4 &b=w[(size_t(expert)*height+col)*(width/32)+j];
        const block_q8_1_mmq &v=buf[(j/4)*rows+blockIdx.y];
        const int8_t *q=v.qs+32*(j%4)+offset;
        int dot=0;
        #pragma unroll
        for(int i=0;i<4;i++) {
            unsigned char byte=b.qs[(offset&15)+i];
            dot+=l2_fp4(offset>=16 ? byte>>4 : byte&15)*int(q[i]);
        }
        float d=__uint_as_float(b.e<2 ? (0x00200000u<<b.e) : ((unsigned(b.e)-1u)<<23))*v.d4[j%4];
        acc=__fmaf_rn(float(dot),d,acc);
    }
    #pragma unroll
    for(int mask=8;mask;mask>>=1)
        acc=__fadd_rn(acc,__shfl_xor_sync(0xffffffff,acc,mask,16));
    if(lane==0) dst[flat*height+col]=acc;
}
static __global__ void l2_activation(const float *x,float *y){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float t=x[i];
    if((l2_route[i/4096]&4) && t>0 && t<1.f){
        float a=expm1f(-2.0f*t);
        y[i]=__fdiv_rn(-a,__fadd_rn(2.f,a));
    }else y[i]=tanhf(t);
}
extern "C" void l2_tanh(const float *x,float *y,int n,cudaStream_t stream) {
    l2_activation<<<n/128,128,0,stream>>>(x,y);
}

static __global__ void l2_quant(block_q8_1_mmq *buf,const int *index,const float *values,
                            int rows,int width,int ne11,int s11,int s12,int bit) {
    int flat=index[blockIdx.y];
    if(flat<0 || flat>=rows || !(l2_route[flat]&32)) return;
    int start=blockIdx.x*128+threadIdx.x;
    if(start>=width) return;
    float x=values[(flat/10)*s12+(flat%ne11)*s11+start];
    float mx=fabsf(x);
    #pragma unroll
    for(int shift=16;shift>0;shift>>=1)
        mx=fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,shift));
    auto &q=buf[blockIdx.x*rows+blockIdx.y];
    float inv=mx>0?__fdiv_rn(127.f,mx):0;
    q.qs[threadIdx.x]=int8_t(__float2int_rn(__fmul_rn(x,inv)));
    if(threadIdx.x%32==0) q.d4[threadIdx.x/32]=__half2float(__float2half_rn(__fdiv_rn(mx,127.f)));
}


// Scalar FP32 range reduction and rational approximation for expm1(-2*t).
// Round each operation separately as in the deployed host math library.
static __device__ __forceinline__ float l2_expneg(float v) {
    const float high=0.6931381225585938f, low=9.05800061445916e-6f;
    int k=v>=-0.3465735912322998f ? 0 : int(__fadd_rn(__fmul_rn(v,1.44269502163f),-0.5f));
    float a=__fsub_rn(v,__fmul_rn(float(k),high)), b=__fmul_rn(float(k),low);
    float x=__fsub_rn(a,b), c=__fsub_rn(__fsub_rn(a,x),b);
    float h=x*0.5f, q=__fmul_rn(h,x);
    float r=-2.0109921194944036e-7f;
    r=__fadd_rn(__fmul_rn(q,r),4.00821772927884e-6f);
    r=__fsub_rn(__fmul_rn(q,r),7.936507608974352e-5f);
    r=__fadd_rn(__fmul_rn(q,r),0.0015873016091063619f);
    r=__fsub_rn(__fmul_rn(q,r),0.03333333507180214f);
    r=__fadd_rn(__fmul_rn(q,r),1.f);
    float t=__fsub_rn(3.f,__fmul_rn(r,h));
    float e=__fmul_rn(q,__fdiv_rn(__fsub_rn(r,t),__fsub_rn(6.f,__fmul_rn(t,x))));
    e=__fsub_rn(__fsub_rn(__fmul_rn(__fsub_rn(e,c),x),c),q);
    if(!k) return __fsub_rn(x,e);
    if(k==-1) return __fsub_rn(__fmul_rn(0.5f,__fsub_rn(x,e)),0.5f);
    float factor=k==-2 ? 0.25f : 0.125f;
    return __fsub_rn(__fmul_rn(factor,__fsub_rn(1.f,__fsub_rn(e,x))),1.f);
}

static __global__ void l2_softcap_kernel(const float *x,float *y){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float t=x[i]*0.0625f;
    const unsigned char flags=l2_route[i/4096];
    if ((flags&64) && t>0.f && t<1.f) {
        if ((i&4095)<32) atomicAdd(&l2_ops[2],1ULL);
        const float z=(flags&4) ? l2_expneg(-2.f*t) : (flags&128) ? float(expm1(-2.0*double(t))) : expm1f(-2.f*t);
        y[i]=16.f*__fdiv_rn(-z,__fadd_rn(2.f,z));
    } else y[i]=16.f*tanhf(t);
}
extern "C" void l2_softcap(const float *x,float *y,int n,cudaStream_t stream) {
    l2_softcap_kernel<<<n/128,128,0,stream>>>(x,y);
}
"""
cuda_after=r"""
    if (src0->type==GGML_TYPE_MXFP4 && !use_native_fp4 && n_expert_used==10 &&
        ne12>8 && ne12<=32 && (ne10==768 || ne10==4096) && getenv("L2_SCALE") &&
        (atoi(getenv("L2_SCALE")) & (ne10==768 ? 8 : 16))) {
        GGML_ASSERT(dst->type==GGML_TYPE_F32 && ggml_is_contiguous(dst) && ggml_is_contiguous(src0));
        l2_sum<<<dim3(ne01/8,ne11_flat),128,0,stream>>>(
            reinterpret_cast<const block_q8_1_mmq *>(src1_q8_1.get()),ids_dst.get(),
            (const int*)ids->data,ids->nb[1]/4,(const block_mxfp4*)src0_d,
            (float*)dst_d,int(ne11_flat),int(ne10),int(ne01),ne10==768 ? 8 : 16);
        CUDA_CHECK(cudaGetLastError());
    }
"""
cuda_call=r"""
        if (src0->type==GGML_TYPE_MXFP4 && !use_native_fp4 && n_expert_used==10 &&
            ne12>8 && ne12<=32 && (ne10==768 || ne10==4096) && getenv("L2_SCALE")) {
            int total=int(ne11_flat*(ne10_padded/128));
            l2_scales<<<(total+127)/128,128,0,stream>>>(
                reinterpret_cast<block_q8_1_mmq *>(src1_q8_1.get()),ids_dst.get(),
                int(ne11_flat),int(ne10_padded),ne10==768 ? 1 : 2);
            if(atoi(getenv("L2_SCALE"))&32) {
                GGML_ASSERT(src1->type==GGML_TYPE_F32);
                l2_quant<<<dim3(ne10/128,ne11_flat),128,0,stream>>>(
                    reinterpret_cast<block_q8_1_mmq *>(src1_q8_1.get()), ids_dst.get(),
                    (const float *)src1->data,ne11_flat,ne10,ne11,s11,s12,ne10==768 ? 1 : 2);
            }
        }
"""

def cuda_build(lib):
    import shlex
    build=p.P/"llama.cpp/build-cuda"
    folder=build/"ggml/src/ggml-cuda"
    target=folder/"CMakeFiles/ggml-cuda.dir"
    entries=read(build/"compile_commands.json")
    entry=next(x for x in entries if x["file"].endswith("/mmq.cu"))
    original=Path(entry["file"])
    trial=p.fiddler_build.HIST/"trial2"
    rsp=target/"objects1.rsp"
    objs=shlex.split(rsp.read_text())
    link=shlex.split((target/"link.txt").read_text())
    def substitute(lst,tail,x):
        matches=[a for a in lst if a.endswith("/"+tail)]
        check(len(matches)==1,tail)
        lst[lst.index(matches[0])]=str(x)
    substitute(objs,"internal-ops.cu.o",trial/"internal-ops.cu.o")
    deps=[folder/x for x in objs]+[original,original.parent/"unary.cu",original.parent/"softcap.cu",target/"link.txt",rsp,build/"compile_commands.json",H/"l2.py"]+sorted(original.parent.glob("*.cuh"))
    key=p.data.digest([sha(x) for x in deps])
    stamp=lib/"cuda.json"
    binary=lib/"libggml-cuda.so.1"
    if stamp.exists():
        check(read(stamp)==dict(key=key,binary=sha(binary)),"CUDA drift")
        return
    def relink(output):
        cmd=list(link)
        (lib/"cuda.rsp").write_text(shlex.join(objs))
        cmd[cmd.index("@"+str(rsp.relative_to(folder)))]="@"+str(lib/"cuda.rsp")
        cmd[cmd.index("-o")+1]=str(output)
        p.sp.run(cmd,cwd=folder,check=True)
    base=lib/"base-cuda.so"
    relink(base)
    print("CUDA original relink",sha(base),sha(p.F/binary.name),flush=True)
    check(sha(base)==sha(p.F/binary.name),"trial2 provenance")
    src=original.read_text()
    marker="void ggml_cuda_mul_mat_q("
    src=s.replace(src,marker,cuda_src+"\n"+marker)
    marker="        CUDA_CHECK(cudaGetLastError());\n    }\n\n    static_assert(QK_FP4_MMQ"
    src=s.replace(src,marker,cuda_call+marker)

    src=s.replace(src,"    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);\n}",
                  "    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);\n"+cuda_after+"}")
    unary=next(x for x in entries if x["file"].endswith("/unary.cu"))
    path=Path(unary["file"])
    unary_src=s.replace(path.read_text(),"    ggml_cuda_op_unary<op_tanh>(ctx, dst);",r"""
    const auto *x=dst->src[0];
    if(getenv("L2_SCALE") && (atoi(getenv("L2_SCALE"))&4) && x->type==GGML_TYPE_F32 &&
       x->ne[0]==4096 && x->ne[1]==10 && x->ne[2]>8 && x->ne[2]<=32 &&
       x->ne[3]==1 && ggml_is_contiguous(x) && ggml_is_contiguous(dst)) {
        l2_tanh((const float*)x->data,(float*)dst->data,ggml_nelements(x),ctx.stream());
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ggml_cuda_op_unary<op_tanh>(ctx, dst);""")
    marker="void ggml_cuda_op_tanh("
    unary_src=s.replace(unary_src,marker,'extern "C" void l2_tanh(const float *,float *,int,cudaStream_t);\n'+marker)
    (lib/"unary.cu").write_text(unary_src)
    cc=shlex.split(unary["command"])
    cc[cc.index(str(path))]=str(lib/"unary.cu")
    cc[cc.index("-o")+1]=str(lib/"unary.cu.o")
    p.sp.run(cc+["-I",str(path.parent)],cwd=unary["directory"],check=True)
    substitute(objs,"unary.cu.o",lib/"unary.cu.o")

    soft=next(x for x in entries if x["file"].endswith("/softcap.cu"))
    path=Path(soft["file"])
    src_cap=path.read_text()
    marker="void ggml_cuda_op_softcap("
    src_cap=s.replace(src_cap,marker,'extern "C" void l2_softcap(const float *,float *,int,cudaStream_t);\n'+marker)
    marker="    softcap_f32_cuda(src0_d, dst_d, scale, softcap, ggml_nelements(src0), stream);"
    src_cap=s.replace(src_cap,marker,r"""
    if(getenv("L2_SCALE") && (atoi(getenv("L2_SCALE"))&64) &&
       scale==0.0625f && softcap==16.f && src0->ne[0]==4096 && src0->ne[1]==10 &&
       src0->ne[2]>8 && src0->ne[2]<=32 && src0->ne[3]==1){
        l2_softcap(src0_d,dst_d,ggml_nelements(src0),stream);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
"""+marker)
    (lib/"softcap.cu").write_text(src_cap)
    cmd=shlex.split(soft["command"])
    cmd[cmd.index(str(path))]=str(lib/"softcap.cu")
    cmd[cmd.index("-o")+1]=str(lib/"softcap.cu.o")
    p.sp.run(cmd+["-I",str(path.parent)],cwd=soft["directory"],check=True)
    substitute(objs,"softcap.cu.o",lib/"softcap.cu.o")
    out=lib/"mmq.cu"
    out.write_text(src)
    cmd=shlex.split(entry["command"])
    cmd[cmd.index(str(original))]=str(out)
    obj=lib/"mmq.cu.o"
    cmd[cmd.index("-o")+1]=str(obj)
    p.sp.run(cmd+["-I",str(original.parent)],cwd=entry["directory"],check=True)
    substitute(objs,"mmq.cu.o",obj)
    relink(binary)
    check("l2_upload" in p.out("nm","-D",binary),"export")
    p.save(stamp,dict(key=key,binary=sha(binary)))


placement=r"""
struct l2_ledger {
    moe_cache_lru a;
    std::vector<std::vector<int32_t>> maps;
    void start(const moe_cache_lru &base) {
        a=base;
        maps.resize(a.slot_map.size());
        for(size_t i=0;i<maps.size();i++) if(a.slot_map[i]){
            maps[i].assign(a.slot_map[i],a.slot_map[i]+a.n_expert);
            a.slot_map[i]=maps[i].data();
        }
    }
};

static thread_local l2_ledger shadow;
static thread_local std::vector<std::vector<std::vector<int32_t>>> selected_ids;
static thread_local std::vector<std::vector<std::vector<uint8_t>>> predicted;
if (getenv("L2_RESTORE")) {
    if (!sweep::restore) {
        GGML_ASSERT(faces==1 && !getenv("L2_KEEP"));
        download(g);

        if (sweep::check && getenv("L2_SNAPSHOT")) {
            auto & q=g.lru;
            fprintf(stderr,"L2INIT %d %d %d %d %zu\n",q.n_expert,q.n_slots,n_zero,q.n_filled,q.clock.size());
            for(int i:g.layers) {
                fprintf(stderr,"L2CLOCK %d %lld %u\n",i,(long long)q.clock[i],layers[i].cpu_acc);
                for(int e=0;e<q.n_expert;e++) {
                    int k=q.make_key(i,e);
                    if(q.last_use[k]>=0 || q.crf[k]!=0)
                        fprintf(stderr,"L2KEY %d %lld %a\n",k,(long long)q.last_use[k],double(q.crf[k]));
                }
            }
            for(int c=0;c<q.n_class;c++) for(int j=q.head[c];j>=0;j=q.next[j])
                fprintf(stderr,"L2LIST %d %d %d\n",c,j,q.key_of[j]);
        }
        shadow.start(g.lru);
        selected_ids.assign(layers.size(),{});
        predicted.assign(layers.size(),{});
        auto original=g.lru.key_of;
        std::vector<uint32_t> saved_carry(layers.size());
        for(int i:g.layers) saved_carry[i]=layers[i].cpu_acc;
        revive=[this,&g,original,ok,saved_carry](){
            auto & a=shadow.a;
            std::vector<moe_cache_lru::fill> loaded,on_cpu;
            fid_policy scheduler;
            size_t differences=0,total=0;
            std::vector<int> false_host(layers.size(),0),false_device(layers.size(),0);
            int first_layer=-1,first_block=-1,first_pair=-1;
            const size_t blocks=selected_ids[g.layers.front()].size();
            for(size_t u=0;u<blocks;u++) for(int i:g.layers){
                GGML_ASSERT(selected_ids[i].size()==blocks);
                auto & row=selected_ids[i][u];
                auto & layer_i=layers[i];
                int used=layer_i.n_used;
                int size=row.size()/used;
                GGML_ASSERT(size>1 && row.size()==size_t(size*used));
                size_t hits=0;
                scheduler.begin(layer_i.experts.front(),row,a.slot_map[i],a.n_slots,used,true);
                GGML_ASSERT(scheduler.table && a.plan(i,row.data(),row.size(),size,used,n_zero,
                            [](size_t)->size_t{return 0;},loaded,on_cpu,hits,scheduler,true));
                for(size_t j=0;j<row.size();j++) {
                    bool host=a.slot_map[i][row[j]]>=a.n_slots;
                    if(host!=bool(predicted[i][u][j])){
                        if(!differences) { first_layer=i; first_block=u; first_pair=j; }
                        ++(host?false_device[i]:false_host[i]);
                        ++differences;
                    }
                    ++total;
                }
                if(u+1==blocks){
                    GGML_ASSERT(layer_i.cpu_experts.empty() && layer_i.cpu_map);
                    for(auto f:on_cpu){
                        layer_i.cpu_experts.push_back(f.expert);
                        ((int32_t*)layer_i.cpu_map->data)[f.expert]=f.expert;
                    }
                }
            }
            int changed=0,valid=0,transfers=0;
            for(int j=0;j<a.n_slots;){
                int key=a.key_of[j];
                if(key<0 || (j>=512 && original[j]==key)){++j;continue;}
                int i=a.key_layer(key),e=a.key_expert(key),count=1;
                while(j+count<a.n_slots && e+count<a.n_expert && a.key_of[j+count]==key+count &&
                        (j+count<512 || original[j+count]!=key+count)) ++count;
                for(int k=0;k<2;k++){
                    auto * w=layers[i].experts[k];
                    auto * b=g.banks[k];
                    size_t bytes=w->nb[2];
                    GGML_ASSERT(bytes==b->nb[2] && bytes==1671168);
                    ok(cudaMemcpyAsync((char*)b->data+j*bytes,(char*)w->data+e*bytes,
                                  count*bytes,cudaMemcpyHostToDevice,sweep::transfer.stream));
                    ++transfers;
                }
                changed+=count;
                j+=count;
            }
            ok(cudaStreamSynchronize(sweep::transfer.stream));
            std::vector<char> tmp(1671168);
            for(int i:g.layers){
                std::copy_n(a.slot_map[i],a.n_expert,g.lru.slot_map[i]);
                for(int e=0;e<a.n_expert;e++){
                    int slot=a.slot_map[i][e];
                    if(slot>=a.n_slots) continue;
                    GGML_ASSERT(slot>=0 && a.key_of[slot]==a.make_key(i,e));
                    GGML_ASSERT(((int32_t*)layers[i].cpu_map->data)[e]<0);
                    ++valid;
                    if(sweep::check) for(int k=0;k<2;k++){
                        ggml_backend_tensor_get(g.banks[k],tmp.data(),slot*tmp.size(),tmp.size());
                        GGML_ASSERT(!memcmp(tmp.data(),(char*)layers[i].experts[k]->data+e*tmp.size(),tmp.size()));
                    }
                }
            }
            GGML_ASSERT(valid==a.n_filled);
            auto live=g.lru.slot_map;
            g.lru=a;
            g.lru.slot_map=live;
            int nonzero=0;
            for(int i:g.layers){
                nonzero+=saved_carry[i]!=0;
                if(getenv("L2_CARRY")) layers[i].cpu_acc=saved_carry[i];
            }
            fprintf(stderr,"L2CARRY %d %d\n",nonzero,int(getenv("L2_CARRY")!=nullptr));
            fprintf(stderr,"L2RESTORE %d %d %d %zu %zu %d %d %d\n",valid,changed,transfers,
                    differences,total,first_block,first_layer,first_pair);
            for(int i:g.layers) fprintf(stderr,"L2ERR %d %d %d\n",i,false_host[i],false_device[i]);
            selected_ids.clear();
            predicted.clear();
        };
    }
    selected_ids[il].push_back(ids);
}

static thread_local l2_ledger prefix,seq;
static thread_local fid_policy policy;
static thread_local int prev_layer=-1;
static thread_local void (*send_mask)(const unsigned char*,int)=nullptr;
if (getenv("L2_SCALE")) {
    if(!sweep::restore){
        download(g);
        prefix.start(g.lru);
        prev_layer=-1;
        send_mask=reinterpret_cast<void(*)(const unsigned char*,int)>(dlsym(RTLD_DEFAULT,"l2_upload"));
        GGML_ASSERT(send_mask);
    }
    bool first=il!=prev_layer;
    auto &a=first ? prefix.a : seq.a;
    std::vector<moe_cache_lru::fill> loaded,on_cpu;
    size_t hits=0;

    if(getenv("L2_PROJECT") && !first) {
        GGML_ASSERT(getenv("L2_RESTORE") && selected_ids[il].size()>=2);
        size_t u=selected_ids[il].size()-1;
        auto simulate=[&](int i,const std::vector<int32_t>& row,bool unknown=false) {
            int used=layers[i].n_used;
            GGML_ASSERT(row.size()%used==0 && row.size()/used>1);
            policy.begin(layers[i].experts.front(),row,a.slot_map[i],a.n_slots,used,true);

            if(getenv("L2_PRESSURE") && unknown) {
                // Model the unknown suffix in the detached cache only. Estimate one
                // token's worth of frequent experts when early routes are very diffuse.
                std::vector<int> ranked;
                for(int e=0;e<a.n_expert;e++) if(policy.counts[e]) ranked.push_back(e);
                int preferred=0;
                for(int e:ranked) preferred+=!policy.table[policy.counts[e]];
                // The first unobserved block has no previous projected working set.
                // Keep the experts already above the table cut and add one rank set
                // of other frequent experts to model additional cache demand.
                int demand=used;
                if(getenv("L2_EXTRA") && u==1 && preferred<used) demand+=getenv("L2_MEAN") ? (preferred+int(i%2))/2 : preferred;
                if(preferred<used && ranked.size()>=size_t(demand)){
                    std::partial_sort(ranked.begin(),ranked.begin()+demand,ranked.end(),[&](int x,int y){
                        return policy.counts[x]!=policy.counts[y] ? policy.counts[x]>policy.counts[y] : x<y;
                    });
                    int fill=1;
                    while(fill<=32 && policy.table[fill]) ++fill;
                    GGML_ASSERT(fill<=32);
                    for(int j=0;j<demand;j++) policy.counts[ranked[j]]=std::max(fill,policy.counts[ranked[j]]);
                }
            }
            GGML_ASSERT(a.plan(i,row.data(),row.size(),row.size()/used,used,n_zero,
                       [](size_t)->size_t{return 0;},loaded,on_cpu,hits,policy,true));
        };
        // Move the virtual cache to the next ubatch. The unknown suffix is represented
        // by cycling over already observed layers from the completed ubatch.
        for(size_t j=idx+1;j<ls.size();j++) simulate(ls[j],selected_ids[ls[j%(idx+1)]][u-1],true);
        for(int j=0;j<idx;j++) simulate(ls[j],selected_ids[ls[j]][u]);
    }
    policy.begin(l.experts.front(),ids,a.slot_map[il],a.n_slots,n_used,true);
    GGML_ASSERT(a.plan(il,ids.data(),ids.size(),n_tokens,n_used,n_zero,
                      [](size_t)->size_t{return 0;},loaded,on_cpu,hits,policy,true));
    if(first) seq.start(a);
    prev_layer=il;
    unsigned char mask[320]={};
    GGML_ASSERT(ids.size()<=320);
    int bits=atoi(getenv("L2_SCALE"));
    for(size_t i=0;i<ids.size();i++) {
        bool round=a.slot_map[il][ids[i]]>=a.n_slots;
        if(getenv("L2_MISSES") && !first) round=policy.table[policy.counts[ids[i]]];
        mask[i]=round ? bits : 0;
    }

    if(const char *trace=getenv("L2_DIAGNOSTIC_MAP")){
        GGML_ASSERT(sweep::check && getenv("L2_RESTORE"));
        static thread_local std::vector<std::vector<std::vector<int>>> role;
        if(!sweep::restore){
            role.assign(layers.size(),{});
            std::ifstream file(trace);
            int layer,count;
            while(file>>layer>>count) {
                GGML_ASSERT(layer>=0 && layer<int(layers.size()) && count>0 && count<=320);
                std::vector<int> assignment(512,-1);
                for(int j=0;j<count;j++){
                    int e,c;
                    GGML_ASSERT((file>>e>>c) && e>=0 && e<512 && (c==0 || c==1));
                    GGML_ASSERT(assignment[e]==-1 || assignment[e]==c);
                    assignment[e]=c;
                }
                role[layer].push_back(std::move(assignment));
            }
            GGML_ASSERT(file.eof());
        }
        size_t u=selected_ids[il].size()-1;
        GGML_ASSERT(u<role[il].size());
        int fallback=0;
        for(size_t j=0;j<ids.size();j++){
            int c=role[il][u][ids[j]];
            if(c<0) ++fallback;
            else mask[j]=c?bits:0;
        }
        fprintf(stderr,"L2PROBE %d %zu %d\n",il,u,fallback);
    }
    if(sweep::check && first) {
        std::vector<uint8_t> assigned;
        for(size_t i=0;i<ids.size();i++) assigned.push_back(!mask[i]);
        fprintf(stderr,"L2PLAN %d %zu %zu %zu %llu %llu\n",il,hits,loaded.size(),on_cpu.size(),
                nano_lw::hash(ids.data(),ids.size()*sizeof(int32_t)),nano_lw::hash(assigned.data(),assigned.size()));
    }
    if(getenv("L2_HISTORY")){
        for(int e:a.uniq){
            int key=a.make_key(il,e);
            g.lru.use(il,key);
        }
        g.lru.clock[il]+=n_tokens;
    }
    if(getenv("L2_RESTORE")) predicted[il].emplace_back(mask,mask+ids.size());
    send_mask(mask,ids.size());
}
"""

def stage_scale(src):
    src=s.replace(src,"if (!sweep::restore) {",placement+"\nif (!sweep::restore) {")
    src=s.replace(src,"        ok(cudaStreamSynchronize(tr.stream));",
                  "        ok(cudaStreamSynchronize(tr.stream));\n        if(send_mask) send_mask(nullptr,0);")
    return src

order_bits={"Act3":7,"Sum3":11,"Pair3":31,"Round3":63}

soft_bits={"Soft4":67,"Near4":99,"Fused4":123,"Ref4":251}
project_bits={"Project5":123,"Compact5":67}
exact_bits={"Exact6":127,"Probe6":127,"Pressure7":127,"Carry7":127,"Probe7":127,"Rank8":127,"Mean9":127}
restore_bits={"Restore4":3,"Aligned4":123,**project_bits,**exact_bits}
order_bits.update(soft_bits)
order_bits.update(restore_bits)
def scale_test(order=False):
    option={m:b for m,b in soft_bits.items() if b in project_bits.values()} if order=="project" else soft_bits if order=="soft" else {m:b for m,b in order_bits.items() if m not in soft_bits and m not in restore_bits}
    import csv
    p.verify_environment()
    for n in (256,8192):
        row=read(W/f"S-fixed-{n}.json")
        check(all(sha(W/x)==h for x,h in row["files"].items()),"S drift")
    p.state.update(stage="scale build",quality_completed=0)
    build_control()
    lib=(W/"control").resolve()
    cuda_build(lib)
    if order=="rank": option={"Rank8":127}
    if order=="mean": option={"Mean9":127}
    if order=="pressure": option={"Pressure7":127}
    if order=="exact": option={"Exact6":127}
    eligible=[]
    for bits in (option.values() if order else (1,3)):
        p.state.update(stage="scale replay",bits=bits)
        sample=W/f"scale{bits}-summary.json"
        if not sample.exists() or read(sample)["library"]!=sha(lib/"libggml-cuda.so.1") or read(sample)["input"]!=sha(W/"dump-Stage/latent.raw") or read(sample)["source"]!=sha(W/f"scale{bits}.cpp"):
            if sample.exists():
                import shutil
                archive=W/"unit-history"/sha(sample)
                archive.mkdir(parents=True,exist_ok=True)
                for suffix in ("-summary.json",".cpp",".txt"):
                    previous=W/f"scale{bits}{suffix}"
                    if previous.exists(): shutil.copy2(previous,archive/previous.name)
            replay(bits,lib)
        else:
            print("reused unit",bits,flush=True)
        summary=read(W/f"scale{bits}-summary.json")["results"]
        base=read(W/"expert-summary.json")["results"]
        print("scale unit",bits,summary["up"],summary["down"],flush=True)
        if summary["up"]["worst"][5]<base["up"]["worst"][5] and summary["down"]["worst"][5]<base["down"]["worst"][5]:
            eligible.append(bits)
    check(eligible,"no measured improvement")
    modes=[m for m in ("Up2","Both2","Miss2","Hist2") if (1 if m=="Up2" else 3) in eligible]
    if order:
        def score(m):
            r=read(W/("scale"+str(order_bits[m])+"-summary.json"))["results"]
            return r["aggregate"]["worst"][5],r["down_q_model"]["differing"]
        modes=sorted([m for m,b in option.items() if b in eligible and m!="Ref4"],key=score)
        if order=="pressure":
            modes=["Probe7","Pressure7","Carry7"]
        if order=="exact":
            modes=["Exact6","Probe6"]
        if order=="project":
            modes=[m for m,b in project_bits.items() if b in eligible]
        if order=="soft":
            modes=["Restore4","Aligned4"]+[m for m in modes if m=="Fused4"]
        print("order scores",[(m,score(m)) for m in modes if m!="Restore4"],flush=True)
        # Try the best local correction first, then isolate activation and accumulation.
    for mode in modes:
        if mode=="Carry7" and "L2CARRY 0 1" in log: continue
        p.state.pop("metrics",None)
        p.state.update(stage=mode)
        p.state.update(bits=order_bits.get(mode,1 if mode=="Up2" else 3))
        run(mode,1 if mode in ("Probe6","Probe7") else 2)
        path=W/(mode+"-fixed-256.json")
        row=read(path)
        log=(W/(row["session"]+".log")).read_text()
        plan=[line for line in log.splitlines() if line.startswith("L2PLAN ")]
        mmq=[x for x in log.splitlines() if x.startswith("L2MMQ ")]
        print(mode,plan[:1],mmq,flush=True)
        check(plan[0]=="L2PLAN 3 113 0 87 14828108784495498992 13015504573205575887","first plan")
        check(mmq and int(mmq[0].split()[1])>0 and (mode=="Up2" or int(mmq[0].split()[2])>0),"no MMQ")
        records=[]
        for candidate in ["B","Keep",*modes]:
            for n in (256,8192):
                file=W/f"{candidate}-fixed-{n}.json"
                if file.exists():
                    obj=read(file)
                    records.append(dict(mode=candidate,n=n,**{k:v for k,v in obj["metrics"].items() if k not in ("rows","columns")}))
        p.state.update(quality_completed=len(records)-2)
        p.save(W/("mean-quality.json" if order=="mean" else "rank-quality.json" if order=="rank" else "pressure-quality.json" if order=="pressure" else "exact-quality.json" if order=="exact" else "project-quality.json" if order=="project" else "soft-quality.json" if order=="soft" else "order-quality.json" if order else "scale-quality.json"),records)
        with (W/("mean-quality.csv" if order=="mean" else "rank-quality.csv" if order=="rank" else "pressure-quality.csv" if order=="pressure" else "exact-quality.csv" if order=="exact" else "project-quality.csv" if order=="project" else "soft-quality.csv" if order=="soft" else "order-quality.csv" if order else "scale-quality.csv")).open("w") as out:
            writer=csv.DictWriter(out,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        if mode not in ("Probe6","Probe7") and row["metrics"]["passed"] and read(W/(mode+"-fixed-8192.json"))["metrics"]["passed"]:
            break
    p.verify_environment()

def modify(d):
    cache=d/"llama-moe-cache.cpp"
    src="#include <dlfcn.h>\n"+cache.read_text()
    src=s.replace(src,"size_t & n_hit, fid_policy & fid) {",
                  "size_t & n_hit, fid_policy & fid, bool estimate=false) {")
    src=s.replace(src,"nano_lw::gpu ? 0 : fid.table", "(nano_lw::gpu && !estimate) ? 0 : fid.table")
    marker="        const bool scan = nano_lw::layer >= 0;"
    src=s.replace(src,marker,marker+r"""
        if (scan && std::getenv("L2_CLEAR") && !sweep::restore) {
            GGML_ASSERT(!sweep::faces && g.n_slots==1595);
            auto saved_stats=g.lru;
            sweep::restore=[this,&g,backend,saved_stats]() {
                if(std::getenv("L2_SAME")) {
                    g.lru.crf=saved_stats.crf;
                    g.lru.clock=saved_stats.clock;
                    g.lru.last_use=saved_stats.last_use;
                    fprintf(stderr,"L2SAME 1\n");
                }
                ggml_backend_synchronize(backend);
                reset_group(g);
                g.dev.host_newer=true;
                g.dev.dev_newer=false;
                fprintf(stderr,"L2CLEAR %d\n",g.n_slots);
            };
        }
        auto log_route=[&]() {
            if (n_tokens<=1 || !std::getenv("L2_ROUTE")) return;
            std::string line="L2ROUTE "+std::to_string(scan)+" "+std::to_string(il)+" "+std::to_string(n_tokens);
            for (int e:ids) {
                int slot=g.lru.slot_map[pil][e];
                bool cpu=l.cpu_map && ((int32_t*)l.cpu_map->data)[e]==e;
                line+=" "+std::to_string(e)+","+std::to_string(slot)+","+std::to_string(cpu);
            }
            fprintf(stderr,"%s\n",line.c_str());
        };
""")
    inc=stage_scale(change_stage((H/"lws-stage.inc").read_text()))
    src=s.replace(src,'#include "lws-stage.inc"',s.replace(inc,'return true;','log_route(); return true;'))
    marker="        if (nano_lw::tap && il == 3 && n_tokens > 1) {"
    cache.write_text(s.replace(src,marker,"        log_route();\n"+marker))
    model=d/"nemochonk.cpp"
    src=model.read_text()
    marker="    auto * latent = build_lora_mm(l.ffn_latent_down, routed);"
    model.write_text(s.replace(src,marker,marker+"""
    if (nano_lw::tap && il==3 && n_tokens>1) {
        nano_lw::keep(il,"routed_in",routed);
        nano_lw::keep(il,"scores",logits);
        nano_lw::keep(il,"latent",latent);
    }"""))
    ctx=d/"llama-context.cpp"
    marker='            ggml_format_name(cur, "%s-%d", name, il);'
    src=s.replace(ctx.read_text(),marker,marker+"""
            if (nano_lw::tap && il==3 && (std::string(name)=="ffn_moe_weights_scaled" ||
                    std::string(name)=="ffn_moe_weights_norm" || std::string(name)=="ffn_moe_probs")) {
                nano_lw::keep(il,name,cur);
            }""")
    marker='            fprintf(stderr, "LWTAP '
    ctx.write_text(s.replace(src,marker,r"""
            if (ubatch.pos[0]==0 && ubatch.n_tokens==32 && t.il==3) {
                std::string path=std::string(getenv("L2_DUMP"))+"/"+t.name+".raw";
                FILE * f=fopen(path.c_str(),"wb");
                GGML_ASSERT(f && fwrite(data.data(),1,data.size(),f)==data.size());
                fclose(f);
            }
"""+marker))


def build_control():
    import inspect
    p.free()
    code=inspect.getsource(s.build)
    code=s.replace(code,'here/"lws.patch"],cwd=d,check=True)', 'here/"lws.patch"],cwd=d,check=True)\n        modify(d)')
    code=s.replace(code,'"lws.patch","lws.py"','"lws.patch","lws.py","l2.py"')
    code=s.replace(code,'link = W / "sweep"','link = W / "control"')
    code=s.replace(code,'    p.hook()', '    return')
    scope=dict(vars(s),modify=modify)
    exec(code,scope)
    scope["build"]()


def edge_report():
    import array
    ref="S-fixed-256"
    result={}
    for name in ("B","G","Clear","Stage","Normal","G0","Clear0","Stage0","Same","Keep","Copy"):
        tag=name+"-fixed-256"
        if not (W/(tag+".json")).exists():
            continue
        row=read(W/(tag+".json"))
        result[name]=r=dict(logits=sha(W/(tag+".bin")),metrics={k:v for k,v in row["metrics"].items() if k!="rows"},features={})
        for path in W.glob(ref+"-*.f32"):
            other=W/path.name.replace(ref,tag)
            if not other.exists():
                matches=list(W.glob(tag+"-*"+path.name[len(ref):]))
                if len(matches)==1: other=matches[0]
            if not other.exists():
                continue
            a,b=[array.array("f",x.read_bytes()) for x in (path,other)]
            check(len(a)==len(b),"dimensions")
            mx,i=max((abs(x-y),i) for i,(x,y) in enumerate(zip(a,b)))
            r["features"][path.name[len(ref):]]=[mx,i,a[i],b[i]]
        print(name,r,flush=True)
    p.save(W/"edge-report.json",result)


def run(mode, count):
    p.verify_environment()
    check((W/"hashes").read_bytes()==(W/"prior/hashes").read_bytes(),"release drift")
    check(p.data.SAMPLING==dict(temperature=0,seed=42,ignore_eos=True),"sampling")
    scale=mode in order_bits or mode in ("Up2","Both2","Miss2","Hist2")
    check(scale or mode in ("S","B","G","Clear","Stage","G0","Clear0","Stage0","Same","Keep","Copy"), "mode")
    lib = p.F if mode=="S" else (W/("sweep" if mode=="B" else "control")).resolve()
    env = dict(LD_PRELOAD=str(W/("observe.so" if (W/"observe.so").exists() else "separate.so")),MTP_DIR=str(W))
    if mode!="S":
        env.update(NANO_LW="1",NANO_LW_GPU="1",LW_CHECK="1")
        if mode.rstrip("0") in ("G","Clear","Stage"):
            dest=W/("dump-"+mode)
            dest.mkdir(exist_ok=True)
            env.update(L2_ROUTE="1",NANO_LW_TAP="1",L2_DUMP=str(dest),NANO_LW_TRACE="1")
            if mode.endswith("0"): env.pop("NANO_LW_TAP")
            if mode.startswith("Clear"): env["L2_CLEAR"]="1"
        if mode in ("B","Stage","Stage0","Keep","Copy"):
            env["LW_FACES"]="1"
        if mode in ("Same","Keep","Copy"):
            env.update(L2_ROUTE="1",NANO_LW_TRACE="1",LD_PRELOAD=str(W/"separate.so"))
            if mode=="Same": env.update(L2_CLEAR="1",L2_SAME="1")
            else: env["L2_KEEP"]="1"
            if mode=="Copy": env["L2_COPY"]="1"
    if scale:
        env.update(LW_FACES="1",L2_SCALE=str(order_bits.get(mode,1 if mode=="Up2" else 3)),LD_PRELOAD=str(W/"separate.so"))
        if mode in ("Probe7","Carry7","Pressure7"): env.update(L2_CARRY="1")
        if mode=="Mean9": env.update(L2_CARRY="1",L2_PROJECT="1",L2_PRESSURE="1",L2_EXTRA="1",L2_MEAN="1",L2_SNAPSHOT="1")
        if mode=="Rank8": env.update(L2_CARRY="1",L2_PROJECT="1",L2_PRESSURE="1",L2_EXTRA="1")
        if mode=="Pressure7": env.update(L2_PROJECT="1",L2_PRESSURE="1")
        if mode in project_bits or mode in ("Exact6","Carry7"): env.update(L2_PROJECT="1")
        if mode in restore_bits: env.update(L2_RESTORE="1",L2_ROUTE="1")
        if mode in ("Probe6","Probe7"):
            check(count==1,"placement diagnostics only")
            ref_route=read(W/"S-route.json")
            check(all(sha(W/x)==h for x,h in ref_route["files"].items()),"trace integrity")
            source=(W/(ref_route["session"]+".log")).read_text()
            lines=[x.split() for x in source.splitlines() if x.startswith("L2SLOT ")]
            check(len(lines)==224,"S slots")
            with (W/"probe.map").open("w") as f:
                for x in lines[:196]:
                    pairs=[list(map(int,v.split(","))) for v in x[3:]]
                    check(len(pairs)==int(x[1])*10,"slots")
                    print(int(x[2].split("-")[-1]),len(pairs),*(f"{e} {int(slot>=1595)}" for e,slot in pairs),file=f)
            env["L2_DIAGNOSTIC_MAP"]=str(W/"probe.map")
        if mode=="Hist2": env["L2_HISTORY"]="1"
        if mode=="Miss2": env["L2_MISSES"]="1"
    deps = [W/"hashes",W/"environment.json",Path(env["LD_PRELOAD"]),W/"compare",
            lib/"libllama.so.1",lib/"libllama-server-impl.so",
            *[H/x for x in ("lws.py","pp250.py","mtp_fs.py","fiddler.py","client.py","data.py","mtp_measure.py")],
            *[W/f"prior/tf-S-{n}.ids" for n in (256,8192)]]
    if mode in ("Probe6","Probe7"): deps.append(W/"probe.map")
    if scale: deps.extend([lib/"libggml-cuda.so.1",H/"l2.py"])
    key = p.data.digest([env,p.data.SAMPLING,*map(sha,deps)])
    def valid(tag):
        path=W/(tag+".json")
        if not path.exists():
            return False
        row=read(path)
        check(row["key"]==key and all(sha(W/x)==h for x,h in row["files"].items()),"stale "+tag)
        return True
    tags=[f"{mode}-{kind}-{n}" for n,k,kind in cases[:count]]
    if valid(tags[0]) and mode!="S" and not read(W/(tags[0]+".json"))["metrics"]["passed"]:
        return
    if all(valid(tag) for tag in tags):
        return
    check(not any(valid(tag) for tag in tags),"partial history: preserve, do not replay")
    session=mode+"-"+str(time.time_ns())
    with s.launch(session,lib,256 if mode=="S" else 8192,env):
        args=read(W/(session+".args.json"))
        if scale: check(args["libs"][str(lib/"libggml-cuda.so.1")]==sha(lib/"libggml-cuda.so.1"),"CUDA")
        for x in ("libllama.so.1","libllama-server-impl.so"):
            check(sha(lib/x)==args["libs"][str(lib/x)],"library "+x)
        for tag,(n,k,kind) in zip(tags,cases):
            check(not any((W/(tag+ext)).exists() for ext in (".bin",".ids",".input")),"preserve "+tag)
            p.state.update(stage=session+" "+tag,n=n,k=k)
            ids=s.payload(n,kind)
            ref=f"S-{kind}-{n}"
            fixed_path=W/(ref+".ids") if mode!="S" else W/f"prior/tf-S-{n}.ids"
            fixed=[] if mode=="S" and kind=="mixed" else list(map(int,fixed_path.read_text().split()))
            check(len(fixed)==k or (not fixed and kind=="mixed" and mode=="S"),"fixed")
            if mode!="S":
                check(read(W/(ref+".input"))==ids,"inputs")
            p.save(W/(tag+".input"),ids)
            (W/"length").write_text(str(n))
            (W/"capture").write_text(tag)
            s.fs.diagnostic(ids,k,"tf",tag,fixed)
            (W/"length").unlink()
            (W/"capture").unlink()
            log=(W/(session+".log")).read_text()
            check(not any(x in log.lower() for x in ("cuda error","out of memory","ggml_assert","failed to allocate","nan detected")),"backend")
            files={x.name:sha(x) for x in W.glob(tag+"*") if x.is_file()}
            row=dict(tag=tag,key=key,session=session,files=files,n=n,k=k,kind=kind,
                     input_sha256=p.data.token_hash(ids),dtype="float32-le",shape=[k,262144],
                     predicted_positions=[n,n+k-1],sampling=p.data.SAMPLING,
                     edges=[line for line in log.splitlines() if line.startswith(("L2EDGE ","L2STATE "))])
            if scale:
                events=[x for x in log.splitlines() if x.startswith("L2MMQ ")]
                check(events and int(events[-1].split()[1])>0,"MMQ correction inactive")
                if order_bits.get(mode,0)&64: check(int(events[-1].split()[3])>0,"softcap inactive")
                if mode in restore_bits:
                    row["restored"]=[x for x in log.splitlines() if x.startswith("L2RESTORE ")]
                    check(row["restored"],"restore inactive")
                    print(row["restored"],flush=True)
                row["mmq_counts"]=events
            if mode!="S":
                row["windows"]=s.trace(log,n,8192,int(scale or mode in ("B","Stage","Stage0","Keep","Copy")))
                row["metrics"]=compare(ref,tag,k)
                row["reference_sha256"]=sha(W/(ref+".bin"))
                p.state.update(metrics={x:y for x,y in row["metrics"].items() if x!="rows"})
                print(p.state["metrics"],flush=True)
            p.save(W/(tag+".json"),row)
            p.state.update(settled=tag)
            if mode!="S" and not row["metrics"]["passed"]:
                break


def publish():
    from pathlib import Path
    state=p.state.copy()
    settled=sorted(x.stem for x in W.glob("*-fixed-*.json") if not x.name.endswith(".args.json"))
    state.update(elapsed=round(time.time()-p.start),time=time.time(),pid=os.getpid(),
                 completed=len(settled),artifacts=settled,
                 available_mib=int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])//1024,
                 gpu=p.out("nvidia-smi","--query-gpu=memory.used,utilization.gpu","--format=csv,noheader"),
                 swap=p.m.swap())
    log=W/(state["stage"].split()[0]+".log")
    if log.is_file() and log.name.split("-")[0] in state["stage"] and "-" in log.name:
        with log.open("rb") as f:
            f.seek(max(0,log.stat().st_size-65536))
            lines=f.read().decode(errors="replace").splitlines()
        state["last"]=next((line for line in reversed(lines) if line.startswith(("WDMA ","L2MMQ ","LWBEGIN ","LWEND ")) or "prompt processing," in line),"")
    p.save(W/"progress.json",state)
    (W/"progress.md").write_text("# L2 実行状況\n\n"+state["stage"]+" ／ 経過 "+str(state["elapsed"])+"秒\n\n"+json.dumps(state,ensure_ascii=False,indent=2))
    with (W/"timeline.jsonl").open("a") as f:
        print(json.dumps(state,ensure_ascii=False),file=f)


def audit():
    """Validate locally retained references, loaded objects and captures without launching Nano."""
    p.verify_environment()
    check((W/"hashes").read_bytes()==(W/"prior/hashes").read_bytes(),"S binary drift")
    for file in sorted(W.glob("*-fixed-*.json"))+sorted(W.glob("*-mixed-*.json")):
        row=read(file)
        if row.get("tag")!=file.stem: continue
        check(all(sha(W/x)==h for x,h in row["files"].items()),"capture "+file.name)
        args=read(W/(row["session"]+".args.json"))
        for obj,h in args["libs"].items():
            check(sha(Path(obj))==h,"loaded object "+obj)
        if file.stem.startswith("S-fixed-"):
            check(sha(W/(file.stem+".ids"))==sha(W/f"prior/tf-S-{row['n']}.ids"),"S ids")
    if (W/"S-route.json").exists():
        route_diff()
    report(W,W/"audit")
    p.verify_environment()

simstart=r"""
#include <bits/stdc++.h>
using namespace std;
#define GGML_ASSERT(...) assert((__VA_ARGS__))
#define GGML_ABORT(...) abort()
namespace nano_lw { constexpr bool gpu=false; }
enum {GGML_TYPE_MXFP4=1};
struct ggml_tensor { int type=GGML_TYPE_MXFP4; int ne[3]={768,4096,512}; };
#include "fiddler.h"
struct Removal { int block,by,slot,order,age,group,expert; float score; };
static vector<Removal> gone;
static int iteration;
"""
simcore=r"""
int main(){
    string label;
    int nl,ne,ns,n_zero,nfilled;
    cin>>label>>ne>>ns>>n_zero>>nfilled>>nl;
    assert(label=="L2INIT" && ne==512 && ns==1595 && n_zero==10 && nfilled==ns);
    moe_cache_lru initial;
    initial.init(nl,ne,ns);
    vector<vector<int>> maps(nl,vector<int>(ne,ns));
    vector<int> ls;
    int n=0;
    while(cin>>label && label!="ROWS"){
        if(label=="L2CLOCK"){
            int i,carry;cin>>i;cin>>initial.clock[i]>>carry;
            ls.push_back(i);
        }else if(label=="L2KEY"){
            int k;string x;cin>>k;cin>>initial.last_use[k]>>x;initial.crf[k]=stof(x);
        }else if(label=="L2LIST"){
            int c,s,k;cin>>c>>s>>k;
            assert(k>=0 && maps[k/ne][k%ne]==ns);
            maps[k/ne][k%ne]=s;initial.key_of[s]=k;initial.move(s,c);++n;
        }else abort();
    }
    assert(n==nfilled && ls.size()==28);
    initial.n_filled=n;
    int blocks;cin>>blocks;
    vector<vector<vector<int>>> selected_ids(nl);
    for(int i:ls) for(int u=0;u<blocks;u++){
        int layer,count;cin>>layer>>count;
        assert(layer==i && count>0 && count<=320);
        vector<int> row(count);
        for(auto &e:row) cin>>e;
        selected_ids[i].push_back(row);
    }
    assert(cin.good());
    struct Layer {
        int n_used=10;
        ggml_tensor w;
        vector<ggml_tensor*> experts{&w};
    };
    vector<Layer> layers(nl);
    using Key=tuple<int,int,int>;
    map<Key,int> roles;
    map<Key,Removal> actual;
    map<pair<int,int>,int> real_fills;
    fid_policy policy;
    assert(!policy.tables.empty());
    for(int idx=-1;idx<int(ls.size());idx++){
        auto a=initial;
        auto shadow=maps;
        for(int i:ls)a.slot_map[i]=shadow[i].data();
        gone.clear();
        vector<moe_cache_lru::fill> loaded,on_cpu;
        size_t hits;
        for(int block=0;block<blocks;block++){
            iteration=block;
            size_t u=block+1;
"""
simend=r"""
            for(int j=0;j<int(ls.size());j++){
                int i=ls[j];
                bool unknown=idx>=0 && j>idx;
                if(unknown && u==size_t(blocks))break;
                int src=unknown?ls[j%(idx+1)]:i;
                const auto &row=selected_ids[src][block];
                simulate(i,row,unknown);
                if(idx<0) real_fills[{block,i}]=gone.size();
                if(idx>=0 && j!=idx)continue;
                for(int p=0;p<int(row.size());p++){
                    int e=row[p], k=a.make_key(i,e);
                    bool host=a.slot_map[i][e]>=ns;
                    Key key{block,i,p};
                    auto removed=[&](){
                        for(auto it=gone.rbegin();it!=gone.rend();it++)if(it->expert==k)return *it;
                        return Removal{-1,-1,-1,-1,-1,-1,-1,-1.f};
                    };
                    if(idx<0){
                        roles[key]=host;
                        if(host)actual[key]=removed();
                    }else if(host!=roles.at(key)){
                        Removal ev=host?removed():actual.at(key);
                        cout<<"DIFF "<<block<<" "<<i<<" "<<p<<" "<<e<<" "<<host<<" "<<gone.size()<<" "<<real_fills.at({block,i})
                            <<" "<<ev.block<<" "<<ev.by<<" "<<ev.slot<<" "<<ev.order<<" "<<ev.age<<" "<<ev.group<<" "<<ev.score<<"\n";
                    }
                }
            }
        }
    }
}
"""

def simulator_source(cache,placement):
    body=cache[cache.index("struct moe_cache_lru {"):cache.index("using llama_moe_cache_scales =")]
    marker="            const int32_t s = victim(il);"
    assert body.count(marker)==1
    body=body.replace(marker,marker+"""
            int k=key_of[s];
            assert(k>=0);
            gone.push_back({iteration,il,s,int(gone.size()+1),int(clock[key_layer(k)]-last_use[k]),
                            int(list_of[s]),k,crf[k]});""")
    predictor=placement[placement.index("        auto simulate=["):placement.index("        // Move the virtual cache")]
    return simstart+body+simcore+predictor+simend
def simulator_build(dest):
    import subprocess as sp
    src=simulator_source((W/"control/llama-moe-cache.cpp").read_text(),placement)
    cpp=dest/"evictions.cpp"
    cpp.write_text(src)
    sp.run(["g++","-O2","-std=c++17","-I",str(H),str(cpp),"-o",str(dest/"evictions")],check=True)
    return dest/"evictions"

def simulate_evictions():
    import subprocess as sp,hashlib,tempfile,collections
    def lines(mode):
        meta=json.loads((W/f"{mode}-fixed-256.json").read_text())
        return (W/(meta["session"]+".log")).read_text().splitlines()
    snap=[x for x in lines("Mean9") if x.startswith(("L2INIT ","L2KEY ","L2LIST ","L2CLOCK "))]
    assert len([x for x in snap if x.startswith("L2INIT ")])==1
    assert len([x for x in snap if x.startswith("L2LIST ")])==1595
    options={"Carry7":[],"Pressure7":["L2_PRESSURE"],"Rank8":["L2_PRESSURE","L2_EXTRA"],
             "Mean9":["L2_PRESSURE","L2_EXTRA","L2_MEAN"]}
    results={}
    with tempfile.TemporaryDirectory(dir=W) as tmp:
        exe=simulator_build(Path(tmp))
        for source in options:
            trace=lines(source)
            blocks=[]
            for line in trace:
                if not line.startswith("L2ROUTE 1 "): continue
                _,_,layer,count,*data=line.split()
                assert len(data)==10*int(count)
                blocks.append(" ".join([layer,str(len(data)),*(item.split(",")[0] for item in data)]))
            assert len(blocks)==28*7
            raw="\n".join(snap+["ROWS 7"]+blocks)+"\n"
            actual=next(x.split() for x in trace if x.startswith("L2RESTORE "))
            target={int(x.split()[1]):[int(j) for j in x.split()[2:]] for x in trace if x.startswith("L2ERR ")}
            results[source]={}
            for method,flags in options.items():
                env=dict(os.environ,NANO_FID_TABLE=str(W.parent/"profiles/F/table"))
                for k in options["Mean9"]: env.pop(k,None)
                env.update({k:"1" for k in flags})
                log=sp.check_output([exe],input=raw,env=env,text=True)
                events=[x.split()[1:] for x in log.splitlines()]
                events.sort(key=lambda x:tuple(map(int,x[:3])))
                first=list(map(int,events[0][:3])) if events else [-1]*3
                counts={k:[0,0] for k in target}
                for e in events: counts[int(e[1])][1-int(e[4])]+=1
                print(source,method,len(events),first,events[:1],flush=True)
                if source==method:
                    assert len(events)==int(actual[4]) and first==list(map(int,actual[6:9])) and target==counts,(actual,counts,target)
                results[source][method]=dict(differences=len(events),first=events[:1],counts=counts,
                    inputs=hashlib.sha256(raw.encode()).hexdigest())
    return dict(first_columns="block layer pair expert predicted_cpu predicted_fills replay_fills evicted_block evicted_by slot eviction_number age class crf".split(),results=results)


def main():
    action=sys.argv[1]
    if action=="evictions":
        p.verify_environment()
        p.state.update(stage="offline replay")
        outputs=simulate_evictions()
        p.save(W/"evictions.json",outputs)
        p.verify_environment()
    elif action=="mean":
        scale_test("mean")
        audit()
    elif action=="rank":
        scale_test("rank")
        audit()
    elif action=="pressure":
        scale_test("pressure")
        audit()
    elif action=="audit":
        audit()
    elif action=="exact":
        scale_test("exact")
        route_diff()
    elif action=="causal":
        missing_routes()
        route_diff()
        scale_test("project")
        route_diff()
    elif action=="project":
        scale_test("project")
    elif action=="routes":
        missing_routes()
        route_diff()
    elif action=="soft":
        scale_test("soft")
    elif action=="order":
        scale_test(True)
    elif action=="scale":
        scale_test()
    elif action=="replay":
        p.verify_environment()
        p.state.update(stage="expert")
        replay()
        p.verify_environment()
    elif action=="campaign":
        campaign()
    elif action=="build":
        s.main("build")
    elif action=="instrument":
        instrument()
    elif action=="clean":
        for mode in ("Stage0","Clear0","G0"):
            run(mode,1)
        edge_report()
    elif action=="controls":
        edge_report()
        build_control()
        for mode in ("Stage","G","Clear"):
            run(mode,1)
            edge_report()
    elif action=="direct":
        run("S",2)
        run("B",1)
    else:
        raise ValueError(action)


if __name__=="__main__":
    stop=threading.Event()
    def monitor():
        while not stop.wait(15):
            publish()
            print("monitor",json.dumps({k:v for k,v in read(W/"progress.json").items() if k!="metrics"},ensure_ascii=False)[:540],flush=True)
    worker=threading.Thread(target=monitor,daemon=True)
    worker.start()
    try:
        publish()
        main()
        p.state.update(stage="complete "+sys.argv[1])
    except BaseException:
        p.state.update(stage=p.state["stage"]+" failed")
        raise
    finally:
        stop.set()
        worker.join()
        publish()
