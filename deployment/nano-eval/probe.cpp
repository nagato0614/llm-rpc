// Diagnostic-only GGML capture and isolated execution. Build against the exact fork ABI.
#include "llama.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cstdlib>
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
    const std::string name = label(t);
    const bool layer = c.layers.count(c.layer);
    const bool first = !name.empty() && !c.seen.count(c.phase+name);
    if (!layer && !first) return false;
    if (t->op==GGML_OP_NONE || t->op==GGML_OP_RESHAPE || t->op==GGML_OP_VIEW ||
        t->op==GGML_OP_PERMUTE || t->op==GGML_OP_TRANSPOSE) return false;
    if (!t->buffer || t->view_src || t->extra || t->op==GGML_OP_CPY ||
        t->op==GGML_OP_SET || !ggml_is_contiguous(t)) {
        c.log << "skip " << c.phase << ' ' << c.layer << ' ' << ggml_op_name(t->op) << '\n';
        return false;
    }
    for (auto * src : t->src) {
        if (src && (!src->buffer || src->extra || !ggml_is_contiguous(src))) {
            c.log << "skip " << c.phase << ' ' << c.layer << ' ' << ggml_op_name(t->op) << '\n';
            return false;
        }
    }
    if (first) c.seen.insert(c.phase+name);
    const auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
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

// Compare the selected layer activations and routing decisions on both sides of
// sequence restoration. MoE residency is not part of the llama sequence state.
struct layer_taps {
    std::map<std::string,bytes> outputs;
    std::set<int> layers{4,8,17,22,30,32};
    bool enabled = false;
};

bool layer_callback(ggml_tensor * t, bool ask, void * opaque) {
    auto & taps = *static_cast<layer_taps *>(opaque);
    if (!taps.enabled) return false;
    std::string name(t->name);
    const auto split = name.rfind('-');
    if (split==std::string::npos) return false;
    const auto label = name.substr(0,split);
    if (label!="l_out" && label!="ffn_moe_topk" && label!="ffn_moe_logits" &&
        label!="attn_norm" && label!="indexer_top_k" && label!="ffn_moe_weights") return false;
    const int layer = std::stoi(name.substr(split+1));
    if (!taps.layers.count(layer)) return false;
    if (!ask) {
        auto & out = taps.outputs[name];
        out.resize(ggml_nbytes(t));
        ggml_backend_tensor_get(t,out.data(),0,out.size());
    }
    return true;
}

void record(const char * model, const char * tokens, const char * folder, bool layers = false) {
    capture c;
    c.folder = folder;
    c.log.open(c.folder+"/index");
    check(bool(c.log),"index");
    std::ifstream in(tokens,std::ios::binary);
    std::vector<llama_token> ids(8193);
    in.read(reinterpret_cast<char *>(ids.data()),ids.size()*sizeof(llama_token));
    check(bool(in),"need 8193 IDs");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = -1;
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
    layer_taps taps;
    cp.cb_eval = layers ? layer_callback : callback;
    cp.cb_eval_user_data = layers ? static_cast<void *>(&taps) : static_cast<void *>(&c);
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
            check(llama_batch_ext_add_token(batch,0,ids[pos+j])>=0,"batch");
        }
        check(llama_batch_ext_set_output_logits(batch,count-1,true),"logits");
        check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"decode");
        llama_synchronize(ctx);
    };
    auto layer_pass = [&](int pos, int count, const char * phase) {
        const size_t size = llama_state_seq_get_size(ctx,0);
        std::vector<uint8_t> state(size);
        check(size && llama_state_seq_get_data(ctx,state.data(),size,0)==size,"state capture");
        taps.enabled = true;
        taps.outputs.clear();
        decode(pos,count);
        auto reference = std::move(taps.outputs);
        taps.outputs.clear();
        check(llama_state_seq_set_data(ctx,state.data(),size,0)==size,"state restore");
        const auto start = clock_type::now();
        decode(pos,count);
        const auto elapsed = std::chrono::duration<double,std::milli>(clock_type::now()-start).count();
        taps.enabled = false;
        std::cout << "step " << phase << ' ' << elapsed << ' ' << size << '\n';
        for (const auto & item : reference) {
            auto it = taps.outputs.find(item.first);
            const bool match = it!=taps.outputs.end() && item.second==it->second;
            std::cout << "tap " << phase << ' ' << item.first << ' ' << match << '\n';
        }
    };
    for (int i=0;i<8192;i+=16) {
        c.layer = 0;
        if (i==8176) c.phase = "prefill";
        if (layers && i==8176) layer_pass(i,16,"prefill");
        else decode(i,16);
    }
    c.phase = "decode";
    c.layer = 0;
    if (layers) layer_pass(8192,1,"decode");
    else decode(8192,1);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(m);
}

ggml_tensor * tensor(ggml_context * ctx, std::ifstream & in, bytes & data) {
    const auto s = get<shape>(in);
    auto * t = ggml_new_tensor(ctx,s.type,GGML_MAX_DIMS,s.ne);
    check(ggml_nbytes(t)==s.size && !std::memcmp(s.nb,t->nb,sizeof(s.nb)),"layout");
    data.resize(s.size);
    in.read(data.data(),data.size());
    check(bool(in),"payload");
    return t;
}

double replay(const std::string & path, ggml_backend_t backend) {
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
    ggml_graph_add_node(graph,out);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx,backend);
    check(buf,"buffer");
    for (int i=0;i<GGML_MAX_SRC;i++) {
        if (src[i]) ggml_backend_tensor_set(src[i],inputs[i].data(),0,inputs[i].size());
    }
    // Copy one captured activation between host and device independently of graph execution.
    if (src[0] && !ggml_backend_buffer_is_host(buf)) {
        auto * host_ctx = ggml_init({ggml_tensor_overhead(),nullptr,true});
        auto * host = ggml_dup_tensor(host_ctx,src[0]);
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
    compute();
    const auto start = clock_type::now();
    for (int i=0;i<3;i++) compute();
    const auto elapsed = std::chrono::duration<double,std::milli>(clock_type::now()-start).count()/3;
    bytes actual(expected.size());
    ggml_backend_tensor_get(out,actual.data(),0,actual.size());
    check(actual==expected,"output mismatch");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return elapsed;
}
}

int main(int argc, char ** argv) try {
    ggml_backend_load_all();
    if (argc==5 && (std::string(argv[1])=="capture" || std::string(argv[1])=="layers")) {
        record(argv[2],argv[3],argv[4],std::string(argv[1])=="layers");
        return 0;
    }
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
        const auto ms = replay(folder+"/"+path,backend);
        std::cout << path << ' ' << phase << ' ' << layer << ' ' << name << ' ' << device
                  << ' ' << op << ' ' << ms << '\n';
    }
    for (auto & item : backends) ggml_backend_free(item.second);
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
