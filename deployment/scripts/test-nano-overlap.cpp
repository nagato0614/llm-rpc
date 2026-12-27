#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main() {
    auto * ctx = ggml_init({128u << 20, nullptr, false});
    auto * up = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 768, 4096, 16);
    auto * down = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 4096, 768, 16);
    auto * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 768, 1, 1);
    auto * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 10, 1);
    auto * z = ggml_mul_mat_id(ctx, up, x, ids);
    z = ggml_scale(ctx, z, 1.0f / 16.0f);
    z = ggml_tanh(ctx, z);
    z = ggml_scale(ctx, z, 16.0f);
    z = ggml_relu(ctx, z);
    z = ggml_sqr(ctx, z);
    auto * y = ggml_mul_mat_id(ctx, down, z, ids);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    auto params = ggml_threadpool_params_default(8);
    auto * pool = ggml_threadpool_new(&params);
    auto plan = ggml_graph_plan(graph, 8, pool);
    std::vector<unsigned char> work(plan.work_size);
    plan.work_data = work.data();
    for (auto * w : {up, down}) {
        auto * bytes = static_cast<unsigned char *>(w->data);
        for (size_t i = 0; i < ggml_nbytes(w); ++i) {
            bytes[i] = i % 17 ? rand() : 112 + rand() % 16;
        }
    }
    for (int count : {0, 1, 2, 3, 5, 10}) {
        for (int k = 0; k < 12; ++k) {
            const auto start = std::chrono::steady_clock::now();
            for (int j = 0; j < 48; ++j) {
                for (int n = 0; n < 768; ++n) {
                    static_cast<float *>(x->data)[n] = j == 0 ? 0 : float(rand()) / RAND_MAX - 0.5f;
                }
                auto * indices = static_cast<int *>(ids->data);
                for (int n = 0; n < 10; ++n) {
                    indices[(n + j) % 10] = n < count ? (n + j) % 16 : -1;
                }
                if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) return 1;
                if (!k) std::fwrite(y->data, 1, ggml_nbytes(y), stderr);
            }
            const auto elapsed = std::chrono::steady_clock::now() - start;
            if (k) std::printf("%d %.3f\n", count, std::chrono::duration<double, std::micro>(elapsed).count() / 48);
        }
    }
    ggml_threadpool_free(pool);
    ggml_free(ctx);
}
