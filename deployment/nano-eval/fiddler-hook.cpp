#include "fid-sampler.inc"
#include "ggml-backend.h"
#include <cstring>
#include <future>

// Time the difference between completion of the two branches without a GPU fence before CPU work.
static ggml_status join_split(decltype(&ggml_backend_graph_compute_async) run, ggml_backend_t be, ggml_cgraph * graph) {
    using timer = std::chrono::steady_clock;
    static thread_local std::future<timer::time_point> completion;
    if (std::strncmp(ggml_backend_name(be),"CUDA",4)==0) {
        GGML_ASSERT(!completion.valid());
        auto status = run(be,graph);
        auto event = ggml_backend_event_new(ggml_backend_get_device(be));
        GGML_ASSERT(event);
        ggml_backend_event_record(event,be);
        completion = std::async(std::launch::async,[event] {
            ggml_backend_event_synchronize(event);
            auto end = timer::now();
            ggml_backend_event_free(event);
            return end;
        });
        return status;
    }
    GGML_ASSERT(completion.valid());
    auto status = run(be,graph);
    auto cpu = timer::now();
    auto gpu = completion.get();
    fprintf(stderr,"FID_JOIN %lld\n",(long long) std::chrono::duration_cast<std::chrono::microseconds>(cpu-gpu).count());
    return status;
}

// For diagnostic replays only. Synchronization perturbs overlap.
extern "C" enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t be, ggml_cgraph * graph) {
    static auto run = lookup<decltype(&ggml_backend_graph_compute_async)>("ggml_backend_graph_compute_async");
    static bool trace = std::getenv("NANO_FID_PROFILE") != nullptr;
    if (!trace) return run(be,graph);
    bool moe = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto t = ggml_graph_node(graph,i);
        if (t->op == GGML_OP_MUL_MAT_ID && t->ne[2] == 32) moe = true;
    }
    if (!moe) return run(be,graph);
    if (std::getenv("NANO_FID_JOIN")) return join_split(run,be,graph);
    using clock = std::chrono::steady_clock;
    auto start = clock::now();
    ggml_backend_synchronize(be);
    auto ready = clock::now();
    auto status = run(be,graph);
    ggml_backend_synchronize(be);
    auto end = clock::now();
    fprintf(stderr,"FID_SPLIT %s %lld %lld\n",ggml_backend_name(be),
            (long long) std::chrono::duration_cast<std::chrono::microseconds>(end-ready).count(),
            (long long) std::chrono::duration_cast<std::chrono::microseconds>(ready-start).count());
    return status;
}
