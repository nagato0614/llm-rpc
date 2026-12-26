#pragma once

#include <cstdint>
#include <memory>

struct llama_model;
struct llm_graph_context;
struct ggml_tensor;

// Experimental, opt-in fixed banks for one Nano MoE layer.
class llama_expert_parallel {
public:
    static std::unique_ptr<llama_expert_parallel> create(const llama_model & model);
    ~llama_expert_parallel();

    bool enabled(int layer, int64_t tokens) const;
    ggml_tensor * build(const llm_graph_context & g, ggml_tensor * input,
                        ggml_tensor * selected, ggml_tensor * weights) const;

private:
    struct impl;
    explicit llama_expert_parallel(std::unique_ptr<impl> state);
    std::unique_ptr<impl> pimpl;
};
