#include <chrono>
#include <cstdint>
#define common_sampler_sample pp_original
#include "../design-study/evidence/fixed-logits.cpp.txt"
#undef common_sampler_sample

static uint64_t fingerprint(const void * p, size_t n);

llama_token common_sampler_sample(common_sampler * sampler, llama_context * ctx, int idx, bool grammar_first) {
    static const auto path = std::string(getenv("NANO_TF_DIR")) + "/";
    if (!unlink((path+"arm").c_str())) {
        llama_synchronize(ctx);
        size_t size = llama_state_seq_get_size(ctx,0);
        if (!size || size > (size_t(1)<<30)) std::abort();
        std::vector<uint8_t> data(size);
        size_t actual = llama_state_seq_get_data(ctx,data.data(),size,0);
        if (!actual || actual>size) std::abort();
        std::ofstream(path+"state") << actual << " " << fingerprint(data.data(),actual);
    }
    return pp_original(sampler,ctx,idx,grammar_first);
}
