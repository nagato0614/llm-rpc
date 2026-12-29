#pragma once
#include <cstddef>
struct ggml_tensor;
#include <vector>
namespace pp_window {
inline thread_local unsigned group = 1;
inline thread_local std::vector<ggml_tensor *> hidden;
inline thread_local std::vector<unsigned> owners;
inline void mark(size_t n, unsigned index) {
    owners.resize(n,index);
}
}
