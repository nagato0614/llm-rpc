// Private Nano prefill experiment. One table per up/down shape.
#include <chrono>
#include <map>

struct fid_policy {
    using shape = std::pair<int,int>;
    std::map<shape,std::array<bool,33>> tables;
    std::vector<int> counts;
    const bool * table = nullptr;
    int64_t ns = 0;
    size_t requested = 0;
    size_t weighted = 0;
    bool diagnostic = std::getenv("NANO_FID_PROFILE") != nullptr;

    fid_policy() {
        if (const char * path = std::getenv("NANO_FID_TABLE")) {
            std::ifstream in(path);
            int d, f;
            std::string mask;
            while (in >> d >> f >> mask) {
                GGML_ASSERT(mask.size() == 32 && mask.find_first_not_of("01") == std::string::npos);
                for (int n = 1; n <= 32; ++n) tables[{d,f}][n] = mask[n-1] == '1';
            }
            GGML_ASSERT(in.eof() && !tables.empty());
        }
    }

    using clock = std::chrono::steady_clock;
    void begin(const ggml_tensor * w, const std::vector<int32_t> & ids, const int32_t * slots,
               int n_slots, int used, bool enabled) {
        table = nullptr;
        ns = requested = weighted = 0;
        if (!enabled && !diagnostic) return;
        auto start = diagnostic ? clock::now() : clock::time_point{};
        if (enabled) {
            GGML_ASSERT(w->type == GGML_TYPE_MXFP4);
            auto it = tables.find({w->ne[0],w->ne[1]});
            if (it == tables.end()) it = tables.find({w->ne[1],w->ne[0]});
            GGML_ASSERT(it != tables.end());
            table = it->second.data();
        }
        counts.assign(w->ne[2],0);
        for (int e : ids) {
            GGML_ASSERT(e >= 0 && e < (int) counts.size());
            GGML_ASSERT(++counts[e] <= 32);
        }
        if (diagnostic) {
            ns = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
            for (size_t i = 0; i < ids.size(); ++i) {
                weighted += slots[ids[i]] < n_slots;
                for (size_t j = i-i%used; j < i; ++j) GGML_ASSERT(ids[j] != ids[i]);
            }
        }
    }

    size_t select(std::vector<int32_t> & misses) {
        auto start = diagnostic ? clock::now() : clock::time_point{};
        auto end = std::partition(misses.begin(),misses.end(),[&](int e) { return table[counts[e]]; });
        requested = end-misses.begin();
        if (diagnostic) ns += std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
        return requested;
    }

    template<class V> void report(int n, size_t hits, const V & cpu, const V & fills, size_t evicted, size_t bytes) {
        std::array<int,33> hist{};
        size_t pairs = 0;
        for (int c : counts) ++hist[c];
        for (auto f : cpu) {
            GGML_ASSERT(!table || table[counts[f.expert]]);
            pairs += counts[f.expert];
        }
        int total = counts.size()-hist[0];
        GGML_ASSERT(total == int(hits+cpu.size()+fills.size()));
        fprintf(stderr,"FID %d %zu %zu %zu %zu %zu %zu %zu %zu %lld",n,hits,weighted,cpu.size(),pairs,
                fills.size(),evicted,bytes,requested,(long long) ns);
        for (int i = 1; i <= 32; ++i) fprintf(stderr," %d",hist[i]);
        fprintf(stderr,"\n");
    }
};
