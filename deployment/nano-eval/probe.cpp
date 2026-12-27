// Diagnostic-only GGML capture and isolated execution. Build against the exact fork ABI.
#ifndef NANO_GGML_ONLY
#include "llama.h"
#endif
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <dlfcn.h>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using clock_type = std::chrono::steady_clock;
using bytes = std::vector<char>;

void check(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}

struct shape {
    ggml_type type;
    int64_t ne[GGML_MAX_DIMS];
    size_t nb[GGML_MAX_DIMS];
    size_t size;
};

shape describe(const ggml_tensor * t) {
    shape s{};
    s.type = t->type;
    std::memcpy(s.ne,t->ne,sizeof(s.ne));
    std::memcpy(s.nb,t->nb,sizeof(s.nb));
    s.size = ggml_nbytes(t);
    return s;
}

template<typename T> void put(std::ofstream & f, const T & x) {
    f.write(reinterpret_cast<const char *>(&x),sizeof(x));
}

template<typename T> T get(std::ifstream & f) {
    T x{};
    f.read(reinterpret_cast<char *>(&x),sizeof(x));
    check(bool(f),"short capture");
    return x;
}

void save(std::ofstream & f, ggml_tensor * t) {
    const auto s = describe(t);
    put(f,s);
    bytes data(s.size);
    ggml_backend_tensor_get(t,data.data(),0,s.size);
    f.write(data.data(),data.size());
}

#ifndef NANO_GGML_ONLY
struct capture {
    std::string folder;
    std::string phase;
    int layer = 0;
    int serial = 0;
    std::set<int> layers{4,8,17,22,30,32};
    std::set<std::string> seen;
    std::ofstream log;
    std::ofstream active;
};

std::string label(const ggml_tensor * t) {
    if (std::strncmp(t->name,"indexer_score",13)==0) return "Indexer";
    if (t->op == GGML_OP_MUL_MAT) {
        if (t->src[0]->type == GGML_TYPE_MXFP4) return "MXFP4";
        if (t->src[0]->type == GGML_TYPE_Q8_0) return "Q8";
        return t->src[1]->ne[1] == 1 ? "GEMV" : "GEMM";
    }
    if (t->op == GGML_OP_MUL_MAT_ID) return "MoE";
    if (t->op == GGML_OP_FLASH_ATTN_EXT) return "Attention";
    if (t->op == GGML_OP_TOP_K) return "Top-K";
    return "";
}

bool callback(ggml_tensor * t, bool ask, void * opaque) {
    auto & c = *static_cast<capture *>(opaque);
    if (!ask) {
        if (c.active.is_open()) {
            save(c.active,t);
            c.active.close();
            check(bool(c.active),"write capture");
        }
        if (std::strncmp(t->name,"l_out-",6)==0) {
            c.layer = std::stoi(t->name+6)+1;
        }
        return true;
    }
    if (c.phase.empty()) return false;
    // The scheduler asks ahead of execution. End the previous batch at every
    // node so inputs are ready before the next ask, even for aliased buffers.
    const std::string name = label(t);
    const bool smoke = std::getenv("NANO_PROBE_SMOKE") != nullptr;
    if (smoke && name!="Q8" && name!="Attention") return true;
    const bool layer = c.layers.count(c.layer) && !smoke;
    const bool first = !name.empty() && !c.seen.count(c.phase+name);
    if (!layer && !first) return true;
    if (t->op==GGML_OP_NONE || t->op==GGML_OP_RESHAPE || t->op==GGML_OP_VIEW ||
        t->op==GGML_OP_PERMUTE || t->op==GGML_OP_TRANSPOSE) return true;
    if (!t->buffer || t->view_src || t->extra || t->op==GGML_OP_CPY ||
        t->op==GGML_OP_SET || !ggml_is_contiguous(t)) {
        c.log << "skip " << c.phase << ' ' << c.layer << ' ' << ggml_op_name(t->op) << '\n';
        return true;
    }
    for (auto * src : t->src) {
        if (src && (!src->buffer || src->extra || (!ggml_is_contiguous(src) && t->op!=GGML_OP_FLASH_ATTN_EXT))) {
            c.log << "skip " << c.phase << ' ' << c.layer << ' ' << ggml_op_name(t->op) << '\n';
            return true;
        }
    }
    if (first) c.seen.insert(c.phase+name);
    // CUDA_Host is a CPU-accessible allocation whose owning device is CUDA.
    // On a discrete GPU the host output is computed by the CPU backend.
    const auto dev = ggml_backend_buffer_is_host(t->buffer)
        ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)
        : ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    check(dev!=nullptr,"missing device");
    const std::string path = std::to_string(c.serial++)+".bin";
    c.log << path << ' ' << c.phase << ' ' << c.layer << ' ' << (name.empty()?"-":name)
          << ' ' << ggml_backend_dev_name(dev) << ' ' << ggml_op_name(t->op) << '\n';
    c.active.open(c.folder+"/"+path,std::ios::binary);
    put(c.active,t->op);
    put(c.active,t->op_params);
    for (auto * src : t->src) {
        put(c.active,src!=nullptr);
        if (src) save(c.active,src);
    }
    return true;
}

void record(const char * model, const char * tokens, const char * folder, bool layers = false) {
    capture c;
    c.folder = folder;
    c.log.open(c.folder+"/index");
    check(bool(c.log),"index");
    std::ifstream in(tokens,std::ios::binary);
    const int length = std::getenv("NANO_PROBE_LENGTH") ? std::stoi(std::getenv("NANO_PROBE_LENGTH")) : 8192;
    check(length>=256 && length<=8192 && length%16==0,"probe length");
    std::vector<llama_token> ids(length+1);
    in.read(reinterpret_cast<char *>(ids.data()),ids.size()*sizeof(llama_token));
    check(bool(in),"missing IDs");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = -1;
    mp.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
    mp.use_extra_bufts = false;
    const llama_model_tensor_buft_override overrides[] = {
        {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps",ggml_backend_cpu_buffer_type()},
        {nullptr,nullptr}
    };
    mp.tensor_buft_overrides = overrides;
    auto * m = llama_model_load_from_file(model,mp);
    check(m,"model");
    auto cp = llama_context_default_params();
    cp.n_ctx = 16384;
    cp.n_batch = 256;
    cp.n_ubatch = 16;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = layers ? nullptr : callback;
    cp.cb_eval_user_data = layers ? nullptr : &c;
    if (const char * cache = std::getenv("NANO_PROBE_CACHE_MIB")) {
        cp.moe_cache_size = std::stoull(cache)*1024*1024;
        cp.moe_cache_cpu_share = 0.5f;
    }
    if (const char * ub = std::getenv("NANO_PROBE_UBATCH")) cp.n_ubatch = std::stoul(ub);
    auto * ctx = llama_init_from_model(m,cp);
    check(ctx,"context");
    auto * batch = llama_batch_ext_init(ctx);
    auto decode = [&](int pos,int count) {
        llama_batch_ext_clear(batch);
        for (int j=0;j<count;j++) {
            const auto idx = llama_batch_ext_add_token(batch,0,ids[pos+j]);
            const llama_pos position = pos+j;
            check(idx>=0 && llama_batch_ext_set_pos(batch,idx,&position),"batch position");
        }
        check(llama_batch_ext_set_output_logits(batch,count-1,true),"logits");
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"decode");
        llama_synchronize(ctx);
    };
    auto stage = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT,"nano_layer_stage"));
    check(!layers || stage,"L1 diagnostic build required");
    if (layers) {
        Dl_info info{};
        const char * expected = std::getenv("NANO_LAYER_LIBRARY");
        check(expected && dladdr(reinterpret_cast<void *>(stage),&info) &&
              std::filesystem::equivalent(info.dli_fname,expected),"incorrect diagnostic library");
    }
    auto snapshot = [&] {
        const size_t size = llama_state_seq_get_size(ctx,0);
        std::vector<uint8_t> state(size);
        check(size && llama_state_seq_get_data(ctx,state.data(),size,0)==size,"state capture");
        return state;
    };
    auto layer_pass = [&](int pos, int count, const char * phase) {
        const auto state = snapshot();
        std::cout << "phase " << phase << ' ' << state.size() << std::endl;
        stage(1);
        decode(pos,count);
        const auto reference = snapshot();
        check(llama_state_seq_set_data(ctx,state.data(),state.size(),0)==state.size(),"state restore");
        check(snapshot()==state,"restored sequence differs");
        stage(2);
        decode(pos,count);
        stage(0);
        std::fflush(stdout);
        std::cout << "tap sequence " << (snapshot()==reference) << std::endl;
    };
    const int step = std::getenv("NANO_PREFILL_PROBE") ? int(cp.n_ubatch) : 16;
    check(step>0 && step<=256 && length%step==0,"probe ubatch");
    for (int i=0;i<length;i+=step) {
        c.layer = 0;
        if (i==length-step) c.phase = "prefill";
        if (layers && i==length-step) layer_pass(i,step,"prefill");
        else decode(i,step);
    }
    c.phase = "decode";
    c.layer = 0;
    if (layers) layer_pass(length,1,"decode");
    else decode(length,1);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(m);
}

#endif

ggml_tensor * tensor(ggml_context * ctx, std::ifstream & in, bytes & data) {
    const auto s = get<shape>(in);
    auto * t = ggml_new_tensor(ctx,s.type,GGML_MAX_DIMS,s.ne);

    for (int i=0;i<GGML_MAX_DIMS;++i) {
        if (s.ne[i]>1 && s.nb[i]!=t->nb[i]) {
            check(i>0 && s.nb[i]>=ggml_type_size(s.type),"layout stride");
            t->nb[i] = s.nb[i];
        }
    }
    check(ggml_nbytes(t)==s.size,"layout size");
    data.resize(s.size);
    in.read(data.data(),data.size());
    check(bool(in),"payload");
    return t;
}

double replay(const std::string & path, ggml_backend_t backend, bool fixture = false, const std::string & dump = "") {
    std::ifstream in(path,std::ios::binary);
    auto * ctx = ggml_init({ggml_tensor_overhead()*(GGML_MAX_SRC+1)+ggml_graph_overhead(),nullptr,true});
    check(ctx,"context");
    const auto op = get<ggml_op>(in);
    int32_t params[GGML_MAX_OP_PARAMS/sizeof(int32_t)];
    in.read(reinterpret_cast<char *>(params),sizeof(params));
    ggml_tensor * src[GGML_MAX_SRC]{};
    bytes inputs[GGML_MAX_SRC],expected;
    for (int i=0;i<GGML_MAX_SRC;i++) {
        if (get<bool>(in)) src[i] = tensor(ctx,in,inputs[i]);
    }
    auto * out = tensor(ctx,in,expected);
    out->op = op;
    std::memcpy(out->op_params,params,sizeof(params));
    std::memcpy(out->src,src,sizeof(src));
    check(ggml_backend_supports_op(backend,out),"unsupported operation");
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx,backend);
    check(buf,"buffer");
    for (int i=0;i<GGML_MAX_SRC;i++) {
        if (src[i]) ggml_backend_tensor_set(src[i],inputs[i].data(),0,inputs[i].size());
    }
    // Copy one captured activation between host and device independently of graph execution.
    if (src[0] && !ggml_backend_buffer_is_host(buf)) {
        auto * host_ctx = ggml_init({ggml_tensor_overhead(),nullptr,true});
        auto * host = ggml_dup_tensor(host_ctx,src[0]);
        std::memcpy(host->nb,src[0]->nb,sizeof(host->nb));
        auto * host_buf = ggml_backend_alloc_ctx_tensors_from_buft(host_ctx,ggml_backend_cpu_buffer_type());
        check(host_buf,"host buffer");
        ggml_backend_tensor_set(host,inputs[0].data(),0,inputs[0].size());
        const auto begin = clock_type::now();
        ggml_backend_tensor_copy(host,src[0]);
        ggml_backend_synchronize(backend);
        const auto ms = std::chrono::duration<double,std::milli>(clock_type::now()-begin).count();
        bytes check_copy(inputs[0].size());
        ggml_backend_tensor_get(src[0],check_copy.data(),0,check_copy.size());
        check(check_copy==inputs[0],"copy mismatch");
        std::cerr << "transfer " << path << ' ' << check_copy.size() << ' ' << ms << '\n';
        ggml_backend_buffer_free(host_buf);
        ggml_free(host_ctx);
    }
    auto compute = [&] {
        check(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"compute");
        ggml_backend_synchronize(backend);
    };
    if (!dump.empty()) {
        check(op==GGML_OP_FLASH_ATTN_EXT,"attention only");
        for (int i=0;i<3;++i) {
            const float fill = i==0 ? 0.0f : i==1 ? -123.0f : 17.0f;
            std::vector<float> initial(expected.size()/sizeof(float),fill);
            ggml_backend_tensor_set(out,initial.data(),0,expected.size());
            compute();
            bytes values(expected.size());
            ggml_backend_tensor_get(out,values.data(),0,values.size());
            std::ofstream file(dump+"."+std::to_string(i),std::ios::binary);
            file.write(values.data(),values.size());
            check(bool(file),"dump");
        }
    }
    compute();
    const auto start = clock_type::now();
    for (int i=0;i<3;i++) compute();
    const auto elapsed = std::chrono::duration<double,std::milli>(clock_type::now()-start).count()/3;
    bytes actual(expected.size());
    ggml_backend_tensor_get(out,actual.data(),0,actual.size());
    ggml_backend_buffer_free(buf);
    const auto output_type = out->type;
    const auto width = out->ne[0];
    ggml_free(ctx);
    if (op==GGML_OP_FLASH_ATTN_EXT && fixture) {
        std::ofstream file(path+".gpu",std::ios::binary);
        file.write(actual.data(),actual.size());
        check(bool(file),"attention output");
    }
    if (!dump.empty()) return elapsed;
    if (fixture && output_type == GGML_TYPE_F32) {
        size_t mismatches = 0;
        for (size_t i=0;i<actual.size();i+=sizeof(float)) {
            float a,b;
            std::memcpy(&a,actual.data()+i,sizeof(a));
            std::memcpy(&b,expected.data()+i,sizeof(b));
            if (!(std::isfinite(a) && std::isfinite(b) && std::abs(a-b)<=1e-4f*(1+std::abs(b)))) {
                ++mismatches;
                if (mismatches==1) std::cerr << "fixture mismatch " << path << " " << i/4 << " " << a << " " << b << '\n';
            }
        }
        if (mismatches && op==GGML_OP_FLASH_ATTN_EXT) {
            std::cerr << "strict_attention " << path << " " << mismatches << '\n';
        } else if (mismatches) {
            throw std::runtime_error("fixture mismatch");
        }
    } else if (op==GGML_OP_TOP_K) {
        // The GGML contract does not specify the order of the returned indices.
        for (size_t i=0;i<actual.size();i+=width*sizeof(int32_t)) {
            std::vector<int32_t> a(width),b(width);
            std::memcpy(a.data(),actual.data()+i,width*sizeof(int32_t));
            std::memcpy(b.data(),expected.data()+i,width*sizeof(int32_t));
            std::sort(a.begin(),a.end());
            std::sort(b.begin(),b.end());
            check(a==b,"output mismatch");
        }
    } else {
        if (actual != expected && output_type == GGML_TYPE_F32) {
            size_t different = 0, nonfinite = 0;
            double max_abs = 0;
            for (size_t i=0;i<actual.size();i+=sizeof(float)) {
                float a,b;
                std::memcpy(&a,actual.data()+i,sizeof(a));
                std::memcpy(&b,expected.data()+i,sizeof(b));
                if (std::memcmp(actual.data()+i,expected.data()+i,sizeof(a))!=0) {
                    ++different;
                    if (std::isfinite(a) && std::isfinite(b)) {
                        max_abs = std::max(max_abs,std::abs(double(a)-b));
                    } else {
                        ++nonfinite;
                    }
                }
            }
            std::cerr << "difference " << path << " " << different << " " << actual.size()/sizeof(float)
                      << " " << max_abs << " " << nonfinite << '\n';
        }
        check(actual==expected,"output mismatch");
    }
    return elapsed;
}
}

// Small deterministic GGML cases with an independent CPU reference.
void fixtures(const std::string & folder) {
    auto * gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU,nullptr);
    check(gpu,"GPU required");
    int serial = 0;
    for (const int n : {16,1}) {
        const char * phase = n==1 ? "decode" : "prefill";
        auto * ctx = ggml_init({16*1024*1024,nullptr,false});
        auto matrix = [&](ggml_type type,int width,int rows,int batches=1) {
            auto * t = ggml_new_tensor_3d(ctx,type,width,rows,batches);
            std::vector<float> values(ggml_nelements(t));
            for (size_t i=0;i<values.size();++i) values[i]=float(int(i%31)-15)/16;
            if (type==GGML_TYPE_F32) std::memcpy(t->data,values.data(),ggml_nbytes(t));
            else check(ggml_quantize_chunk(type,values.data(),t->data,0,rows*batches,width,nullptr)==ggml_nbytes(t),"quantize");
            return t;
        };
        auto * x = matrix(GGML_TYPE_F32,128,n);
        auto * ids = ggml_new_tensor_2d(ctx,GGML_TYPE_I32,1,n);
        for (int i=0;i<n;++i) ggml_set_i32_1d(ids,i,i%2);
        auto * mask = ggml_new_tensor_2d(ctx,GGML_TYPE_F16,256,n);
        std::memset(mask->data,0,ggml_nbytes(mask));
        auto * k = matrix(GGML_TYPE_F16,128,256);
        auto * v = matrix(GGML_TYPE_F16,128,256);
        auto * scores = matrix(GGML_TYPE_F32,256,n);
        for (int i=0;i<256*n;++i) ggml_set_f32_1d(scores,i,float(i%256));
        std::map<std::string,ggml_tensor *> ops{
            {"Q8",ggml_mul_mat(ctx,matrix(GGML_TYPE_Q8_0,128,64),x)},
            {"MXFP4",ggml_mul_mat(ctx,matrix(GGML_TYPE_MXFP4,128,64),x)},
            {"GEMV",ggml_mul_mat(ctx,matrix(GGML_TYPE_F32,128,64),matrix(GGML_TYPE_F32,128,1))},
            {"GEMM",ggml_mul_mat(ctx,matrix(GGML_TYPE_F32,128,64),matrix(GGML_TYPE_F32,128,16))},
            {"Attention",ggml_flash_attn_ext(ctx,x,k,v,mask,0.125f,0,0)},
            {"Indexer",ggml_lightning_indexer(ctx,matrix(GGML_TYPE_F32,128,4,n),
                 matrix(GGML_TYPE_F16,128,1,256),matrix(GGML_TYPE_F32,4,n),mask)},
            {"Top-K",ggml_top_k(ctx,scores,8)},
            {"MoE",ggml_mul_mat_id(ctx,matrix(GGML_TYPE_F32,128,64,2),matrix(GGML_TYPE_F32,128,1,n),ids)}
        };
        for (const auto & item : ops) {
            auto * out = item.second;
            auto * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph,out);
            check(ggml_graph_compute_with_ctx(ctx,graph,2)==GGML_STATUS_SUCCESS,"CPU reference");
            const auto name = "fixture-"+std::to_string(serial++)+".bin";
            std::ofstream file(folder+"/"+name,std::ios::binary);
            put(file,out->op);
            put(file,out->op_params);
            for (auto * src : out->src) {
                put(file,src!=nullptr);
                if (src) {
                    put(file,describe(src));
                    file.write(static_cast<const char *>(src->data),ggml_nbytes(src));
                }
            }
            put(file,describe(out));
            file.write(static_cast<const char *>(out->data),ggml_nbytes(out));
            file.close();
            check(bool(file),"fixture write");
            double ms;
            try {
                ms = replay(folder+"/"+name,gpu,true);
            } catch (const std::runtime_error & error) {
                if (std::string(error.what())!="fixture mismatch" && std::string(error.what())!="output mismatch") throw;
                std::cerr << "mismatch " << phase << ' ' << item.first << '\n';
                continue;
            }
            std::cout << name << ' ' << phase << " -1 " << item.first << " GPU "
                      << ggml_op_name(out->op) << ' ' << ms << '\n';
        }
        ggml_free(ctx);
    }
    ggml_backend_free(gpu);
}

int main(int argc, char ** argv) try {
    ggml_backend_load_all();
    if (argc==3 && std::string(argv[1])=="fixtures") {
        fixtures(argv[2]);
        return 0;
    }
    if (argc==4 && (std::string(argv[1])=="attention" || std::string(argv[1])=="attention-cpu")) {
        auto * backend = std::string(argv[1])=="attention-cpu" ? ggml_backend_cpu_init() :
                ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU,nullptr);
        check(backend,"backend required");
        replay(argv[2],backend,false,argv[3]);
        ggml_backend_free(backend);
        return 0;
    }
#ifndef NANO_GGML_ONLY
    if (argc==5 && (std::string(argv[1])=="capture" || std::string(argv[1])=="layers")) {
        record(argv[2],argv[3],argv[4],std::string(argv[1])=="layers");
        return 0;
    }
#endif
    check(argc==3 && std::string(argv[1])=="replay","usage: probe replay DIRECTORY");
    const std::string folder=argv[2];
    std::ifstream index(folder+"/index");
    check(bool(index),"index");
    std::map<std::string,ggml_backend_t> backends;
    std::string path,phase,name,device,op;
    int layer;
    std::string line;
    while (std::getline(index,line)) {
        if (line.rfind("skip ",0)==0) continue;
        std::istringstream fields(line);
        check(bool(fields >> path >> phase >> layer >> name >> device >> op),"index row");
        auto & backend = backends[device];
        if (!backend) {
            backend = ggml_backend_init_by_name(device.c_str(),nullptr);
            check(backend,"backend");
            if (device=="CPU") ggml_backend_cpu_set_n_threads(backend,8);
        }
        double ms;
        try {
            ms = replay(folder+"/"+path,backend);
        } catch (const std::runtime_error & error) {
            if (std::string(error.what())!="output mismatch") throw;
            std::cerr << "mismatch " << phase << ' ' << name << '\n';
            continue;
        }
        std::cout << path << ' ' << phase << ' ' << layer << ' ' << name << ' ' << device
                  << ' ' << op << ' ' << ms << '\n';
    }
    for (auto & item : backends) ggml_backend_free(item.second);
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
