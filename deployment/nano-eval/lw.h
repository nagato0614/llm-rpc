#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
struct ggml_tensor;
namespace nano_lw {
inline thread_local int layer = -1;
inline thread_local bool gpu = false;
inline const bool trace = std::getenv("NANO_LW_TRACE") != nullptr;
inline thread_local ggml_tensor * input = nullptr;
inline thread_local size_t stride = 0;
inline thread_local uint8_t * row = nullptr;
inline void reset() {
    layer = -1;
    gpu = false;
    row = nullptr;
    input = nullptr;
}
}

#include "ggml.h"
#include <vector>
namespace nano_lw {
inline const bool tap = std::getenv("NANO_LW_TAP") != nullptr;
struct tap_info { int il; const char * name; ggml_tensor * tensor; };
inline thread_local std::vector<tap_info> taps;
inline void keep(int il, const char * name, ggml_tensor * t) {
    if (!t) return;
    ggml_set_output(t);
    taps.push_back({il, name, t});
}
inline unsigned long long hash(const void * data, size_t n) {
    unsigned long long h = 14695981039346656037ull;
    auto bytes = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < n; ++i) h = (h ^ bytes[i])*1099511628211ull;
    return h;
}
}
