// Linux, B ABI only. Single serial text slot. No token text or full logit dumps.
#include "sampling.h"
#include "server-slot-sched.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <fstream>
using namespace std;

static ofstream logrow() {
    return ofstream("probe", ios::app);
}

size_t server_tokens::get_common_prefix(const server_tokens & b) const {
    using F          = size_t (*)(const server_tokens *, const server_tokens &);
    static auto orig = (F) dlsym(RTLD_NEXT, "_ZNK13server_tokens17get_common_prefixERKS_");
    auto        n    = orig(this, b);
    auto        out  = logrow();
    out << "prefix " << size() << ' ' << b.size() << ' ' << n;
    for (auto p : { this, &b }) {
        out << " [";
        size_t start = n > 3 ? n - 3 : 0;
        for (size_t i = start; i < min(n + 4, p->size()); ++i) {
            out << (i == start ? "" : ",") << (*p)[i];
        }
        out << "]";
    }
    out << '\n';
    return n;
}

server_prompt_reuse server_prompt::get_reuse(int n, bool more, int swa, int low) const {
    using F          = server_prompt_reuse (*)(const server_prompt *, int, bool, int, int);
    static auto orig = (F) dlsym(RTLD_NEXT, "_ZNK13server_prompt9get_reuseEibii");
    auto        r    = orig(this, n, more, swa, low);
    logrow() << "reuse " << n << " " << more << " " << swa << " " << low << " " << r.n_past << " " << bool(r.ckpt)
             << "\n";
    return r;
}

static double norm(const float * x, int n, int top) {
    double s = 0;
    for (int i = 0; i < n; i++) {
        s += exp(double(x[i]) - x[top]);
    }
    return x[top] + log(s);
}

llama_token common_sampler_sample(common_sampler * s, llama_context * ctx, int idx, bool g) {
    static auto orig = (decltype(&common_sampler_sample)) dlsym(
        RTLD_NEXT, "_Z21common_sampler_sampleP14common_samplerP13llama_contextib");
    static vector<vector<float>> rows;
    static vector<int>           ids;
    static int                   step = 0;
    string                       mode;
    ifstream("mode") >> mode;
    if (mode == "reset") {
        rows.clear();
        ids.clear();
        step = 0;
    }
    if (mode != "record" && mode != "compare") {
        return orig(s, ctx, idx, g);
    }
    int           n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float * x = llama_get_logits_ith(ctx, idx);
    if (mode == "record") {
        if (step) {
            rows.clear();
            ids.clear();
            step = 0;
        }
        if (rows.size() >= 128) {
            abort();
        }
        rows.emplace_back(x, x + n);
        int id = orig(s, ctx, idx, g);
        ids.push_back(id);
        return id;
    }
    const float * y  = rows.at(step).data();
    int           id = ids.at(step++);
    int           a = max_element(x, x + n) - x, b = max_element(y, y + n) - y;
    double        u = norm(x, n, a), v = norm(y, n, b), kl = 0;
    for (int i = 0; i < n; i++) {
        kl += exp(x[i] - u) * ((x[i] - u) - (y[i] - v));
    }
    auto out = logrow();
    out.precision(16);
    out << "tf " << kl << " " << (a == b) << " " << ((v - y[id]) - (u - x[id])) << "\n";
    orig(s, ctx, idx, g);
    return id;
}
