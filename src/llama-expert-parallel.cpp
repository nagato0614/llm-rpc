#include "llama-expert-parallel.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-adapter.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <future>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int env_int(const char * name, int fallback, int lo, int hi) {
    const char * value = std::getenv(name);
    if (!value) {
        if (fallback < lo || fallback > hi) {
            throw std::runtime_error(std::string("default out of range for ") + name);
        }
        return fallback;
    }
    char * end = nullptr;
    long n = std::strtol(value, &end, 10);
    if (!*value || *end || n < lo || n > hi) {
        throw std::runtime_error(std::string("invalid ") + name);
    }
    return int(n);
}

ggml_backend_dev_t find_device(const char * prefix, enum ggml_backend_dev_type type) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto dev = ggml_backend_dev_get(i);
        if (std::string(ggml_backend_dev_name(dev)) == prefix && ggml_backend_dev_type(dev) == type &&
            (std::strncmp(prefix, "RPC", 3) != 0 || std::string(ggml_backend_dev_description(dev)) == "127.0.0.1:50052")) {
            return dev;
        }
    }
    throw std::runtime_error(std::string("Nano expert device missing: ") + prefix);
}

struct expert_graph {
    ggml_context_ptr ctx;
    ggml_gallocr_t allocator = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * tokens = nullptr;
    ggml_tensor * output = nullptr;

    ~expert_graph() {
        ggml_gallocr_free(allocator);
    }
};

struct bank {
    int first = 0;
    int count = 0;
    int64_t width = 0;
    ggml_backend_ptr backend;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * up = nullptr;
    ggml_tensor * down = nullptr;
    std::map<std::pair<int, int>, std::unique_ptr<expert_graph>> graphs;

    void init(ggml_backend_dev_t device, ggml_tensor * source_up, ggml_tensor * source_down) {
        backend.reset(ggml_backend_dev_init(device, nullptr));
        if (!backend) {
            throw std::runtime_error("cannot initialize Nano expert backend");
        }
        width = source_up->ne[0];
        ctx.reset(ggml_init({4*ggml_tensor_overhead(), nullptr, true}));
        if (!ctx) {
            throw std::runtime_error("cannot allocate Nano expert weight context");
        }
        up = ggml_new_tensor_3d(ctx.get(), source_up->type, source_up->ne[0], source_up->ne[1], count);
        down = ggml_new_tensor_3d(ctx.get(), source_down->type, source_down->ne[0], source_down->ne[1], count);
        ggml_set_name(up, "nano_expert_up");
        ggml_set_name(down, "nano_expert_down");
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        if (!buffer) {
            throw std::runtime_error("cannot allocate fixed Nano expert bank");
        }
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto pair : {std::make_pair(source_up, up), std::make_pair(source_down, down)}) {
            const size_t bytes = pair.first->nb[2]*count;
            std::vector<uint8_t> staging(std::min<size_t>(bytes, 16*1024*1024));
            for (size_t offset = 0; offset < bytes; offset += staging.size()) {
                const size_t size = std::min(staging.size(), bytes - offset);
                ggml_backend_tensor_get(pair.first, staging.data(), pair.first->nb[2]*first + offset, size);
                ggml_backend_tensor_set(pair.second, staging.data(), offset, size);
            }
        }
        LLAMA_LOG_INFO("nano_expert_parallel: bank=%s first=%d count=%d bytes=%zu\n",
                       ggml_backend_name(backend.get()), first, count,
                       ggml_backend_buffer_get_size(buffer.get()));
    }

    expert_graph & get_graph(int n, int n_tokens) {
        const auto key = std::make_pair(n, n_tokens);
        const size_t batched = std::count_if(graphs.begin(), graphs.end(), [](const auto & entry) {
            return entry.first.second > 1;
        });
        if (graphs.find(key) == graphs.end() && (graphs.size() >= 16 || (n_tokens > 1 && batched >= 3))) {
            graphs.clear();
        }
        auto & entry = graphs[key];
        if (entry) {
            return *entry;
        }
        auto g = std::make_unique<expert_graph>();
        g->ctx.reset(ggml_init({64*ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true}));
        if (!g->ctx) {
            throw std::runtime_error("cannot allocate Nano expert graph context");
        }
        auto ctx0 = g->ctx.get();
        g->input = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n_tokens);
        g->ids = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n);
        g->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n);
        ggml_set_input(g->input);
        ggml_set_input(g->ids);
        ggml_set_input(g->tokens);
        auto packed = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, g->input, g->tokens), width, 1, n);
        auto x = ggml_mul_mat_id(ctx0, up, packed, g->ids);
        x = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, x, 1.0f/16.0f)), 16.0f);
        x = ggml_relu(ctx0, x);
        x = ggml_sqr(ctx0, x);
        g->output = ggml_mul_mat_id(ctx0, down, x, g->ids);
        ggml_set_output(g->output);
        ggml_set_name(g->output, "nano_expert_result");
        g->graph = ggml_new_graph_custom(ctx0, 64, false);
        ggml_build_forward_expand(g->graph, g->output);
        for (int i = 0; i < ggml_graph_n_nodes(g->graph); ++i) {
            if (!ggml_backend_supports_op(backend.get(), ggml_graph_node(g->graph, i))) {
                throw std::runtime_error("unsupported Nano expert operation");
            }
        }
        g->allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get()));
        if (!g->allocator || !ggml_gallocr_alloc_graph(g->allocator, g->graph)) {
            throw std::runtime_error("cannot allocate Nano expert graph buffers");
        }
        entry = std::move(g);
        return *entry;
    }

    std::vector<float> run(const std::vector<float> & input, const std::vector<int32_t> & ids,
                           const std::vector<int32_t> & tokens, uint64_t request) {
        if (ids.empty()) {
            return {};
        }
        const int n_tokens = int(input.size()/width);
        const int capacity = n_tokens > 1 && ids.size() > 16 ? int((ids.size() + 31)/32*32) : int(ids.size());
        auto & g = get_graph(capacity, n_tokens);
        std::vector<int32_t> padded_ids(ids), padded_tokens(tokens);
        padded_ids.resize(capacity, 0);
        padded_tokens.resize(capacity, 0);
        ggml_backend_tensor_set(g.input, input.data(), 0, input.size()*sizeof(float));
        ggml_backend_tensor_set(g.ids, padded_ids.data(), 0, padded_ids.size()*sizeof(int32_t));
        ggml_backend_tensor_set(g.tokens, padded_tokens.data(), 0, padded_tokens.size()*sizeof(int32_t));
        const int64_t begin = ggml_time_us();
        if (ggml_backend_graph_compute(backend.get(), g.graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Nano expert graph failed");
        }
        std::vector<float> result(width*capacity);
        ggml_backend_tensor_get(g.output, result.data(), 0, result.size()*sizeof(float));
        result.resize(width*ids.size());
        LLAMA_LOG_INFO("nano_expert_parallel: request=%llu bank=%s begin_us=%lld end_us=%lld experts=%zu\n",
                       (unsigned long long) request, ggml_backend_name(backend.get()),
                       (long long) begin, (long long) ggml_time_us(), ids.size());
        return result;
    }
};
} // namespace

struct llama_expert_parallel::impl {
    int layer;
    int64_t width;
    int n_expert;
    int n_used;
    int max_tokens;
    int tokens = 0;
    bool serial;
    bool verify;
    std::string control_path;
    uint64_t request = 0;
    bool pending = false;
    std::array<bank, 3> banks;
    std::array<std::future<std::vector<float>>, 3> jobs;
    std::array<std::vector<int>, 3> positions;
    std::vector<float> coefficients;
    std::vector<float> reference_input;
    std::vector<int32_t> reference_ids;
    std::vector<int32_t> reference_tokens;
    bank reference;

    explicit impl(const llama_model & model, int il) :
        layer(il), width(model.hparams.moe_latent_size), n_expert(model.hparams.n_expert),
        n_used(model.hparams.n_expert_used(il)), max_tokens(env_int("LLAMA_NANO_EXPERT_MAX_TOKENS", 1, 1, 128)),
        serial(env_int("LLAMA_NANO_EXPERT_SERIAL", 0, 0, 1)),
        verify(env_int("LLAMA_NANO_EXPERT_VERIFY", 0, 0, 1)) {
        if (const char * path = std::getenv("LLAMA_NANO_EXPERT_CONTROL_FILE")) {
            control_path = path;
        }
        const auto & l = model.layers.at(il);
        if (model.arch != LLM_ARCH_NEMOCHONK || model.no_alloc() || !l.hc_moe_read ||
            !l.ffn_up_exps || !l.ffn_down_exps || width != 768 || n_expert != 512 || n_used != 10 ||
            l.ffn_up_exps->ne[2] != n_expert || l.ffn_down_exps->ne[2] != n_expert ||
            l.ffn_up_exps->ne[0] != width || l.ffn_down_exps->ne[1] != width ||
            l.ffn_up_exps->ne[1] != l.ffn_down_exps->ne[0] ||
            l.ffn_up_exps->type != GGML_TYPE_MXFP4 || l.ffn_down_exps->type != GGML_TYPE_MXFP4 ||
            !ggml_is_contiguous(l.ffn_up_exps) || !ggml_is_contiguous(l.ffn_down_exps) ||
            !model.hdmd.rot.empty()) {
            throw std::runtime_error("fixed expert parallelism requires the provided unmodified Nano MXFP4 trunk layer");
        }
        for (auto w : {l.ffn_up_exps, l.ffn_down_exps}) {
            if (model.w_scales.get(w) || model.w_scales.get_input(w)) {
                throw std::runtime_error("external expert scales are not supported by the Nano pilot");
            }
        }
        banks[0].count = env_int("LLAMA_NANO_EXPERT_METAL", 128, 1, n_expert - 2);
        banks[1].count = env_int("LLAMA_NANO_EXPERT_CUDA", 128, 1, n_expert - banks[0].count - 1);
        banks[1].first = banks[0].count;
        banks[2].first = banks[0].count + banks[1].count;
        banks[2].count = n_expert - banks[2].first;
        const std::array<ggml_backend_dev_t, 3> devices = {
            find_device("MTL0", GGML_BACKEND_DEVICE_TYPE_GPU),
            find_device("RPC0", GGML_BACKEND_DEVICE_TYPE_GPU),
            find_device("RPC1", GGML_BACKEND_DEVICE_TYPE_CPU),
        };
        for (int i = 0; i < 3; ++i) {
            banks[i].init(devices[i], l.ffn_up_exps, l.ffn_down_exps);
        }
        if (verify || !control_path.empty()) {
            auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(l.ffn_up_exps->buffer));
            if (!dev || dev != ggml_backend_buft_get_device(ggml_backend_buffer_get_type(l.ffn_down_exps->buffer))) {
                throw std::runtime_error("Nano reference weights must share one backend");
            }
            reference.backend.reset(ggml_backend_dev_init(dev, nullptr));
            if (!reference.backend) {
                throw std::runtime_error("cannot initialize Nano expert reference backend");
            }
            reference.up = l.ffn_up_exps;
            reference.down = l.ffn_down_exps;
            reference.width = width;
        }
        LLAMA_LOG_INFO("nano_expert_parallel: enabled layer=%d mode=%s max_tokens=%d fixed=%d/%d/%d\n",
                       layer, serial ? "serial" : "parallel", max_tokens, banks[0].count, banks[1].count, banks[2].count);
    }

    void launch(ggml_tensor * dst) {
        if (pending) {
            throw std::runtime_error("overlapping Nano expert requests on one context");
        }
        if (!control_path.empty()) {
            std::ifstream control(control_path);
            std::string mode, extra;
            if (!(control >> mode) || bool(control >> extra) ||
                (mode != "serial" && mode != "parallel" && mode != "verify")) {
                throw std::runtime_error("invalid Nano expert benchmark control file");
            }
            serial = mode == "serial";
            verify = mode == "verify";
        }
        const auto input = static_cast<const float *>(dst->src[0]->data);
        const auto ids = static_cast<const int32_t *>(dst->src[1]->data);
        const auto weights = static_cast<const float *>(dst->src[2]->data);
        tokens = int(dst->src[0]->ne[1]);
        std::vector<float> x(input, input + width*tokens);
        coefficients.assign(weights, weights + n_used*tokens);
        if (verify) {
            reference_input = x;
            reference_ids.assign(ids, ids + n_used*tokens);
            reference_tokens.resize(n_used*tokens);
            for (int i = 0; i < n_used*tokens; ++i) {
                reference_tokens[i] = i/n_used;
            }
        }
        std::array<std::vector<int32_t>, 3> local_ids;
        std::array<std::vector<int32_t>, 3> token_ids;
        std::vector<bool> seen(n_expert*tokens);
        for (auto & p : positions) {
            p.clear();
        }
        for (int k = 0; k < n_used*tokens; ++k) {
            const int token = k/n_used;
            if (ids[k] < 0 || ids[k] >= n_expert || seen[token*n_expert + ids[k]] || !std::isfinite(weights[k])) {
                throw std::runtime_error("invalid Nano expert routing inputs");
            }
            seen[token*n_expert + ids[k]] = true;
            for (int b = 0; b < 3; ++b) {
                if (ids[k] >= banks[b].first && ids[k] < banks[b].first + banks[b].count) {
                    positions[b].push_back(k);
                    local_ids[b].push_back(ids[k] - banks[b].first);
                    token_ids[b].push_back(token);
                }
            }
        }
        pending = true;
        ++request;
        LLAMA_LOG_INFO("nano_expert_parallel: request=%llu layer=%d launch_us=%lld counts=%zu/%zu/%zu tokens=%d mode=%s\n",
                       (unsigned long long) request, layer, (long long) ggml_time_us(),
                       local_ids[0].size(), local_ids[1].size(), local_ids[2].size(), tokens,
                       verify ? "verify" : serial ? "serial" : "parallel");
        for (int b : {1, 0, 2}) {
            jobs[b] = std::async(serial ? std::launch::deferred : std::launch::async,
                [this, b, x, ids_b = std::move(local_ids[b]), token_b = std::move(token_ids[b]), req = request]() {
                    return banks[b].run(x, ids_b, token_b, req);
                });
            if (serial) {
                jobs[b].wait();
            }
        }
        *static_cast<int32_t *>(dst->data) = 1;
    }

    void join(ggml_tensor * dst) {
        if (!pending || *static_cast<const int32_t *>(dst->src[0]->data) != 1) {
            throw std::runtime_error("missing Nano expert launch");
        }
        std::vector<float> ordered(width*n_used*tokens);
        for (int b = 0; b < 3; ++b) {
            auto values = jobs[b].get();
            if (values.size() != width*positions[b].size()) {
                throw std::runtime_error("invalid Nano expert result shape");
            }
            for (size_t k = 0; k < positions[b].size(); ++k) {
                std::copy_n(values.data() + k*width, width, ordered.data() + positions[b][k]*width);
            }
        }
        auto out = static_cast<float *>(dst->data);
        for (int64_t j = 0; j < width*tokens; ++j) {
            const int64_t token = j/width;
            const int64_t column = j%width;
            const int64_t first = token*n_used;
            float sum = ordered[first*width + column]*coefficients[first];
            for (int k = 1; k < n_used; ++k) {
                sum += ordered[(first + k)*width + column]*coefficients[first + k];
            }
            if (!std::isfinite(sum)) {
                throw std::runtime_error("non-finite Nano expert output");
            }
            out[j] = sum;
        }
        if (verify) {
            auto expected = reference.run(reference_input, reference_ids, reference_tokens, request);
            double error2 = 0, reference2 = 0;
            float error_max = 0, reference_max = 0;
            for (int64_t j = 0; j < width*tokens; ++j) {
                const int64_t first = (j/width)*n_used;
                const int64_t column = j%width;
                float value = expected[first*width + column]*coefficients[first];
                for (int k = 1; k < n_used; ++k) {
                    value += expected[(first + k)*width + column]*coefficients[first + k];
                }
                if (!std::isfinite(value)) {
                    throw std::runtime_error("non-finite Nano expert reference output");
                }
                const float error = std::abs(value - out[j]);
                error_max = std::max(error_max, error);
                reference_max = std::max(reference_max, std::abs(value));
                error2 += double(error)*error;
                reference2 += double(value)*value;
            }
            const double relative_l2 = std::sqrt(error2/std::max(reference2, 1e-30));
            LLAMA_LOG_INFO("nano_expert_parallel: request=%llu verify_rel_l2=%.9g verify_max_abs=%.9g reference_max_abs=%.9g\n",
                           (unsigned long long) request, relative_l2, error_max, reference_max);
            const double error_rms = std::sqrt(error2/(width*tokens));
            const double reference_rms = std::sqrt(reference2/(width*tokens));
            if (error_rms > 1e-5 + 0.02*reference_rms || error_max > 1e-5 + 0.05*reference_max) {
                throw std::runtime_error("Nano fixed expert output differs from the unsplit reference");
            }
        }
        pending = false;
        LLAMA_LOG_INFO("nano_expert_parallel: request=%llu join_us=%lld\n",
                       (unsigned long long) request, (long long) ggml_time_us());
    }

    static void launch_op(ggml_tensor * dst, int ith, int, void * user) {
        if (ith != 0) {
            return;
        }
        try {
            static_cast<impl *>(user)->launch(dst);
        } catch (const std::exception & e) {
            GGML_ABORT("Nano expert launch failed: %s", e.what());
        }
    }

    static void join_op(ggml_tensor * dst, int ith, int, void * user) {
        if (ith != 0) {
            return;
        }
        try {
            static_cast<impl *>(user)->join(dst);
        } catch (const std::exception & e) {
            GGML_ABORT("Nano expert join failed: %s", e.what());
        }
    }

    ~impl() {
        for (auto & job : jobs) {
            if (job.valid()) {
                job.wait();
            }
        }
    }
};

std::unique_ptr<llama_expert_parallel> llama_expert_parallel::create(const llama_model & model) {
    const char * configured = std::getenv("LLAMA_NANO_EXPERT_LAYER");
    if (!configured) {
        return nullptr;
    }
    int layer = env_int("LLAMA_NANO_EXPERT_LAYER", -1, 0, int(model.layers.size()) - 1);
    return std::unique_ptr<llama_expert_parallel>(new llama_expert_parallel(std::make_unique<impl>(model, layer)));
}

llama_expert_parallel::llama_expert_parallel(std::unique_ptr<impl> state) : pimpl(std::move(state)) {}
llama_expert_parallel::~llama_expert_parallel() = default;

bool llama_expert_parallel::enabled(int layer, int64_t tokens) const {
    return layer == pimpl->layer && tokens >= 1 && tokens <= pimpl->max_tokens;
}

ggml_tensor * llama_expert_parallel::build(const llm_graph_context & g, ggml_tensor * input,
                                          ggml_tensor * selected, ggml_tensor * weights) const {
    if (!g.loras->empty() || g.cparams.moe_cache_size != 0) {
        throw std::runtime_error("Nano expert pilot does not support LoRA or MoE cache");
    }
    ggml_tensor * args[] = {ggml_cont(g.ctx0, input), ggml_cont(g.ctx0, selected), ggml_cont(g.ctx0, weights)};
    auto ticket = ggml_custom_4d(g.ctx0, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, impl::launch_op, 1, pimpl.get());
    ggml_set_name(ticket, "nano_expert_launch");
    ggml_backend_sched_set_tensor_backend(g.sched, ticket, g.backend_cpu);
    ggml_build_forward_expand(g.gf, ticket);
    ggml_tensor * join_args[] = {ticket};
    auto result = ggml_custom_4d(g.ctx0, GGML_TYPE_F32, input->ne[0], input->ne[1], 1, 1,
                                join_args, 1, impl::join_op, 1, pimpl.get());
    ggml_set_name(result, "nano_expert_join");
    ggml_backend_sched_set_tensor_backend(g.sched, result, g.backend_cpu);
    return ggml_reshape_2d(g.ctx0, result, input->ne[0], input->ne[1]);
}
