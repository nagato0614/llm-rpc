// Single-slot, private LD_PRELOAD wrapper around the archived teacher-forcing hook.
// This build is intentionally separate from production and from the count-sample hook.
#include <chrono>
#include <fstream>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <unistd.h>

#define common_sampler_sample nano_forced_sample
#include "../design-study/evidence/fixed-logits.cpp.txt"
#undef common_sampler_sample

// The archived implementation resolves the original symbol by its literal mangled name.
llama_token common_sampler_sample(common_sampler * sampler, llama_context * ctx, int idx, bool grammar_first) {
    using clock = std::chrono::steady_clock;
    const char * dir = std::getenv("NANO_TF_DIR");
    if (!dir) std::abort();
    static std::vector<int64_t> records;
    static size_t count=0;
    static const auto path = std::string(dir)+"/";
    if (records.empty()) {
        std::ifstream meta(path+"count");
        if (!(meta >> count) || count==0 || count>100000) std::abort();
        if (::unlink((path+"count").c_str())) std::abort();
        records.reserve(count*3);
    }
    const auto begin = clock::now();
    const auto token = nano_forced_sample(sampler,ctx,idx,grammar_first);
    const auto end = clock::now();
    records.push_back(token);
    if (std::getenv("NANO_BALANCE_TIMING")) {
        using counters = void (*)(uint64_t *);
        static auto read = reinterpret_cast<counters>(dlsym(RTLD_DEFAULT,"nano_depth_read_counters"));
        size_t step = records.size()/3;
        if (read && (step==32 || step==480)) {
            uint64_t values[4]{};
            read(values);
            std::fprintf(stderr,"NANO_COUNT %zu %llu %llu %llu %llu\n",step,
                         (unsigned long long)values[0],(unsigned long long)values[1],
                         (unsigned long long)values[2],(unsigned long long)values[3]);
        }
    }
    records.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end.time_since_epoch()).count());
    records.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count());
    if (records.size()==count*3) {
        std::ofstream out(path+"samples.tmp",std::ios::binary);
        out.write(reinterpret_cast<const char *>(records.data()),records.size()*sizeof(int64_t));
        out.close();
        if (!out || ::rename((path+"samples.tmp").c_str(),(path+"samples").c_str())) std::abort();
        records.clear();
    }
    return token;
}
