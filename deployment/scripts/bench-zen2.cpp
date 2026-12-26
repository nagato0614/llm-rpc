// Run against the matching ggml-cpu shared library on Linux.
// Output: input width, raw hot, packed hot, convert + packed, raw streaming (us/matrix).
#include "ggml-cpu.h"
#include "repack.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>

extern "C" void ggml_vec_dot_mxfp4_q8_0(int, float *, size_t, const void *, size_t, const void *, size_t, int);
namespace ggml::cpu::repack {
template<class T, long N, long B> int repack(ggml_tensor *, const void *, size_t);
}

int main() {
    ggml_cpu_init();
    constexpr int count = 64;
    for (int n : {768, 4096}) {
        const int rows = 768 * 4096 / n;
        const int blocks = n / 32;
        const int per = rows * blocks;
        std::vector<block_mxfp4> raw(count * per), packed(8 * per);
        std::vector<block_q8_0> y(blocks);
        std::vector<float> a(rows), b(rows);
        for (auto & w : raw) {
            w.e = 112 + rand() % 16;
            for (auto & q : w.qs) q = rand();
        }
        for (auto & w : y) {
            w.d = 0x2400 + rand() % 1024;
            for (auto & q : w.qs) q = rand() % 255 - 127;
        }
        auto convert = [&](int index) {
            #pragma omp parallel
            {
                int t = omp_get_thread_num(), nt = omp_get_num_threads();
                int lo = rows / 8 * t / nt * 8, hi = rows / 8 * (t + 1) / nt * 8;
                ggml_tensor dst{};
                dst.type = GGML_TYPE_MXFP4;
                dst.ne[0] = n;
                dst.ne[1] = hi - lo;
                dst.ne[2] = dst.ne[3] = 1;
                dst.data = packed.data() + index % 8 * per + lo * blocks;
                if (ggml::cpu::repack::repack<block_mxfp4, 8, 8>(&dst, raw.data() + index * per + lo * blocks,
                        (hi - lo) * blocks * sizeof(block_mxfp4))) std::abort();
            }
        };
        auto run = [&](int index, bool use_packed) {
            #pragma omp parallel
            {
                int t = omp_get_thread_num(), nt = omp_get_num_threads();
                int lo = rows / 8 * t / nt * 8, hi = rows / 8 * (t + 1) / nt * 8;
                if (use_packed) {
                    ggml_gemv_mxfp4_8x8_q8_0(n, b.data() + lo, 0,
                            packed.data() + index % 8 * per + lo * blocks, y.data(), 1, hi - lo);
                } else {
                    for (int r = lo; r < hi; ++r) {
                        ggml_vec_dot_mxfp4_q8_0(n, &a[r], 0, raw.data() + index * per + r * blocks, 0, y.data(), 0, 1);
                    }
                }
            }
        };
        double max_error = 0, max_value = 0;
        for (int i = 0; i < count; ++i) {
            convert(i);
            run(i, false);
            run(i, true);
            for (int r = 0; r < rows; ++r) {
                if (!std::isfinite(b[r])) return 1;
                max_error = std::max(max_error, std::abs(double(a[r]) - b[r]));
                max_value = std::max(max_value, std::abs(double(a[r])));
            }
        }
        std::printf("check %d %.9g %.9g
", n, max_error, max_value);
        for (int k = 0; k < 21; ++k) {
            double times[4]{};
            for (int j = 0; j < 4; ++j) {
                int mode = (j + k) % 4;
                double start = omp_get_wtime();
                for (int i = 0; i < count; ++i) {
                    if (mode == 2) convert(i);
                    run(mode < 2 ? i % 8 : i, mode == 1 || mode == 2);
                }
                times[mode] = (omp_get_wtime() - start) * 1e6 / count;
            }
            if (k) std::printf("%d %.3f %.3f %.3f %.3f
", n, times[0], times[1], times[2], times[3]);
        }
    }
}
