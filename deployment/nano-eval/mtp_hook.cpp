// Isolated Linux FS diagnostics only. GNU C++ ABI from the archived FS build.
#include "speculative.h"

#include <dlfcn.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <fstream>

struct common_sampler;
using ids                    = std::vector<int>;
static const std::string dir = std::string(getenv("MTP_DIR")) + "/";
static std::string       mode;
static ids               fixed;
static int               step, count;
static llama_context *   target;

static long long now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

template <class T> static T next(const char * name) {
    auto p = reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
    if (!p) {
        abort();
    }
    return p;
}

static void record(const char * key, long long begin, int a = 0, int b = 0) {
    fprintf(stderr, "MTPTRACE %s %lld %lld %d %d\n", key, begin, now() - begin, a, b);
}

llama_token common_sampler_sample(common_sampler * s, llama_context * ctx, int i, bool grammar) {
    static auto sample =
        next<decltype(&common_sampler_sample)>("_Z21common_sampler_sampleP14common_samplerP13llama_contextib");
    auto id = sample(s, ctx, i, grammar);
    if (!target) {
        std::ifstream in(dir + "request");
        if (!(in >> mode >> count)) {
            return id;
        }
        target = ctx;
        step   = 0;
        fixed.clear();
        int t;
        while (in >> t) {
            fixed.push_back(t);
        }
        if (unlink((dir + "request").c_str())) {
            abort();
        }
        record("start", now());
    }
    if (ctx != target) {
        return id;
    }
#ifdef MTP_CAPTURE
    if (mode == "trace" && step == 15) {
        start_trace();
    }
    if (mode == "trace" && step == 47) {
        finish_trace();
    }
#endif
    if (mode == "trace" && (step == 0 || step + 1 == count)) {
        using counters   = void (*)(uint64_t *);
        static auto read = reinterpret_cast<counters>(dlsym(RTLD_DEFAULT, "nano_depth_read_counters"));
        uint64_t    v[4]{};
        if (!read) {
            abort();
        }
        read(v);
        fprintf(stderr, "MTP_COUNT %d %lu %lu %lu %lu\n", step, v[0], v[1], v[2], v[3]);
    }
    if (mode == "tf" || mode.rfind("oracle", 0) == 0) {
        auto row = llama_get_logits_ith(ctx, i);
        if (!row || llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))) != 262144) {
            abort();
        }
        for (int k = 0; k < 262144; k++) {
            if (!std::isfinite(row[k])) {
                abort();
            }
        }
        if (mode == "tf") {
            std::ofstream file(dir + "rows", std::ios::binary | std::ios::app);
            if (!file.write((const char *) row, 262144 * sizeof(float))) {
                abort();
            }
        }
        if (!fixed.empty()) {
            id = fixed.at(step);
        }
    }
    std::ofstream(dir + "tokens", std::ios::app) << id << "\n";
    if (++step == count) {
        target = nullptr;
    }
    return id;
}

void common_speculative_draft(common_speculative * spec) {
    static auto draft = next<decltype(&common_speculative_draft)>("_Z24common_speculative_draftP18common_speculative");
    auto        t     = now();
    draft(spec);
    if (!target || !spec) {
        return;
    }
    auto & p = common_speculative_get_draft_params(spec, 0);
    if (!p.result) {
        return;
    }
    record("draft", t, p.result->size(), step);
    if (mode.rfind("oracle", 0) == 0) {
        p.result->resize(std::min(p.result->size(), size_t(mode.back() - '1')));
        for (size_t k = 0; k < p.result->size(); k++) {
            (*p.result)[k] = fixed.at(step + k);
        }
    }
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    static auto process = next<decltype(&llama_process)>("llama_process");
    auto        t       = now();
    int         rc      = process(ctx, type, batch);
    if (target) {
        auto sync = now();
        llama_synchronize(ctx);
        record(ctx == target ? "verify" : "head", t, step, (now() - sync) / 1000);
    }
    return rc;
}

ids common_sampler_sample_and_accept_n(common_sampler * s,
                                       llama_context *  ctx,
                                       const ids &      idx,
                                       const ids &      d,
                                       bool             grammar) {
    using fn = ids (*)(common_sampler *, llama_context *, const ids &, const ids &, bool);
    static auto accept =
        next<fn>("_Z34common_sampler_sample_and_accept_nP14common_samplerP13llama_contextRKSt6vectorIiSaIiEES7_b");
    auto t = now();
    auto r = accept(s, ctx, idx, d, grammar);
    record("accept", t, d.size(), r.size() - 1);
    return r;
}

bool llama_memory_seq_rm(llama_memory_t mem, llama_seq_id seq, llama_pos a, llama_pos b) {
    static auto rm = next<decltype(&llama_memory_seq_rm)>("llama_memory_seq_rm");
    auto        t  = now();
    bool        ok = rm(mem, seq, a, b);
    if (target) {
        record("remove", t, a, ok);
    }
    return ok;
}
