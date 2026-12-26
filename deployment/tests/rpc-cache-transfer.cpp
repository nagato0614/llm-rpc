#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"

#include <cstdio>
#include <stdexcept>
#include <vector>

static void require(bool value, const char * message) {
    if (!value) {
        throw std::runtime_error(message);
    }
}

int main(int argc, char ** argv) {
    try {
        require(argc == 2, "expected loopback RPC endpoint");
        ggml_backend_load_all();
        auto * reg = ggml_backend_rpc_add_server(argv[1]);
        require(reg != nullptr, "RPC connection failed");
        ggml_backend_register(reg);
        ggml_backend_dev_t cpu = nullptr;
        ggml_backend_dev_t gpu = nullptr;
        for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
            auto * dev = ggml_backend_reg_dev_get(reg, i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                cpu = dev;
            } else if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpu = dev;
            }
        }
        require(cpu != nullptr && gpu != nullptr, "remote CPU and CUDA types not reported");
        auto * backend_cpu = ggml_backend_dev_init(cpu, nullptr);
        auto * backend_gpu = ggml_backend_dev_init(gpu, nullptr);
        ggml_init_params params = { ggml_tensor_overhead()*8, nullptr, true };
        auto * ctx_cpu = ggml_init(params);
        auto * ctx_gpu = ggml_init(params);
        auto * ctx_views = ggml_init(params);
        auto * source = ggml_new_tensor_3d(ctx_cpu, GGML_TYPE_F32, 8, 8, 4);
        auto * target = ggml_new_tensor_3d(ctx_gpu, GGML_TYPE_F32, 8, 8, 4);
        auto * buffer_cpu = ggml_backend_alloc_ctx_tensors_from_buft(ctx_cpu, ggml_backend_dev_buffer_type(cpu));
        auto * buffer_gpu = ggml_backend_alloc_ctx_tensors_from_buft(ctx_gpu, ggml_backend_dev_buffer_type(gpu));
        require(buffer_cpu != nullptr && buffer_gpu != nullptr, "buffer allocation failed");
        std::vector<float> expected(256);
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = (float) i - 100.0f;
        }
        ggml_backend_tensor_set(source, expected.data(), 0, ggml_nbytes(source));
        auto copy_remote = (bool (*)(const ggml_tensor *, ggml_tensor *)) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(cpu), "ggml_backend_rpc_copy_tensor");
        require(copy_remote != nullptr && copy_remote(source, target), "server-local CPU to GPU copy failed");
        std::vector<float> actual(256);
        ggml_backend_tensor_get(target, actual.data(), 0, ggml_nbytes(target));
        require(actual == expected, "whole tensor copy mismatch");
        ggml_backend_buffer_clear(buffer_gpu, 0);
        auto * src_view = ggml_view_3d(ctx_views, source, 8, 8, 2, source->nb[1], source->nb[2], source->nb[2]);
        auto * dst_view = ggml_view_3d(ctx_views, target, 8, 8, 2, target->nb[1], target->nb[2], 0);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        require(copy_remote(src_view, dst_view), "expert slice copy failed");
        ggml_backend_tensor_get(target, actual.data(), 0, ggml_nbytes(target));
        for (size_t i = 0; i < actual.size(); ++i) {
            require(actual[i] == (i < 128 ? expected[i + 64] : 0.0f), "expert slice bounds mismatch");
        }
        ggml_backend_tensor_copy_async(backend_cpu, backend_gpu, source, target);
        ggml_backend_synchronize(backend_gpu);
        ggml_backend_tensor_get(target, actual.data(), 0, ggml_nbytes(target));
        require(actual == expected, "async CPU to GPU copy mismatch");
        ggml_backend_buffer_clear(buffer_cpu, 0);
        ggml_backend_tensor_copy_async(backend_gpu, backend_cpu, target, source);
        ggml_backend_synchronize(backend_cpu);
        ggml_backend_tensor_get(source, actual.data(), 0, ggml_nbytes(source));
        require(actual == expected, "async GPU to CPU copy mismatch");
        ggml_backend_buffer_free(buffer_gpu);
        ggml_backend_buffer_free(buffer_cpu);
        ggml_free(ctx_views);
        ggml_free(ctx_gpu);
        ggml_free(ctx_cpu);
        ggml_backend_free(backend_gpu);
        ggml_backend_free(backend_cpu);
        std::puts("RPC_CPU_TYPE_AND_CACHE_TRANSFERS_PASS");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
