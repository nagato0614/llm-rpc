// Included only by the privately relinked evaluation library.
#pragma once
#include <vector>
#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <functional>
#include <stdexcept>
#include <cstdio>
#include "ggml-backend.h"

namespace nano_l1 {
using bytes = std::vector<unsigned char>;
struct state {
    int stage = 0;
    int layer = -1;
    std::set<int> selected{4,8,17,22,30,32};
    std::map<std::string,bytes> reference;
    std::map<std::string,ggml_tensor *> taps;
    ggml_tensor * input = nullptr;
    std::function<void()> restore;
};
extern thread_local state run;
extern thread_local std::function<std::function<void()>()> checkpoint;

inline void require(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

inline bytes read(ggml_tensor * t) {
    require(t && t->buffer, "missing tensor");
    bytes result(ggml_nbytes(t));
    ggml_backend_tensor_get(t,result.data(),0,result.size());
    return result;
}

inline void write(ggml_tensor * t, const bytes & value) {
    require(t && ggml_nbytes(t)==value.size(),"tensor shape changed");
    ggml_backend_tensor_set(t,value.data(),0,value.size());
}

inline void tap(ggml_tensor * t, const char * name, int il) {
    if (!run.stage || il<0) return;
    const std::string label(name);
    if (label!="l_out" && label!="ffn_moe_topk" && label!="ffn_moe_logits" &&
        label!="ffn_moe_slots" && label!="indexer_top_k" && label!="ffn_moe_cpu_ids") return;
    if (!run.selected.count(il) && !(label=="l_out" && run.selected.count(il+1))) return;
    ggml_set_output(t->view_src ? t->view_src : t);
    run.taps[std::string(t->name)] = t;
}
}
