// Only input-only groups within one padded KV block reach this branch.
if (pp_window::group > 1) {
    const unsigned width = pp_window::group;
    ggml_tensor * states[4] = {streams};
    llm_graph_input_mem_hybrid * memory[4] = {inp};
    pp_window::mark(res->inputs.size(),0);
    for (unsigned b=1;b<width;++b) {
        memory[b] = build_inp_mem_hybrid();
        auto * emb = build_inp_embd(model.tok_embd);
        states[b] = ggml_repeat_4d(ctx0,ggml_reshape_2d(ctx0,emb,1,n_embd*n_tokens),n_stream,n_embd*n_tokens,1,1);
        pp_window::mark(res->inputs.size(),b);
    }
    for (int il=0;il<n_layer;++il) {
        const auto & l = model.layers[il];
        ggml_tensor * route = nullptr;
        ggml_tensor * attn[4]{};
        ggml_tensor * shared[4]{};
        if (l.hc_moe_read) {
            for (unsigned b=0;b<width;++b) {
                streams = states[b];
                auto * part = read(l.hc_moe_read,l.ffn_pre_exp_norm,il);
                route = route ? ggml_concat(ctx0,route,part,1) : part;
            }
        }
        auto attention = [&]() {
            for (unsigned b=0;b<width;++b) {
                streams = states[b];
                auto * cur = read(l.hc_attn_read,l.attn_norm,il);
                cb(cur,"attn_norm",il);
                ggml_build_forward_expand(gf,cur);
                cur = hparams.is_recr(il) ? build_gdp(memory[b]->get_recr(),cur,il) : build_mqa(memory[b],cur,il);
                write(l.hc_attn_mix,l.hc_attn_write,cur);
                states[b] = streams;
                ggml_build_forward_expand(gf,streams);
                if (l.ffn_norm) {
                    attn[b] = read(l.hc_ffn_read,l.ffn_norm,il);
                    if (route) {
                        shared[b] = build_moe_shared(attn[b],il);
                        ggml_build_forward_expand(gf,shared[b]);
                    }
                }
                pp_window::mark(res->inputs.size(),b);
            }
        };
        ggml_tensor * pending = nullptr;
        if (route) {
            llama_moe_overlap overlap{*this,il,false,attention};
            struct scope {
                llama_moe_overlap * prev;
                ~scope() { llama_moe_overlap::current=prev; }
            } guard{llama_moe_overlap::current};
            llama_moe_overlap::current=&overlap;
            pending=build_moe_routed(route,il);
            overlap.run();
            GGML_ASSERT(pending->ne[1]==width*n_tokens);
        } else {
            attention();
        }
        for (unsigned b=0;b<width;++b) {
            streams=states[b];
            if (l.ffn_norm) {
                auto * cur=attn[b];
                if (pending) {
                    auto * part=ggml_view_2d(ctx0,pending,pending->ne[0],n_tokens,pending->nb[1],b*n_tokens*pending->nb[1]);
                    cur=build_moe(cur,nullptr,il,part,shared[b]);
                } else {
                    cur=build_ffn(cur,l.ffn_up,nullptr,nullptr,nullptr,
                        l.ffn_down,nullptr,nullptr,LLM_FFN_RELU_SQR,LLM_FFN_PAR,il);
                }
                write(l.hc_ffn_mix,l.hc_ffn_write,cur);
            }
            cb(streams,"l_out",il);
            states[b]=streams;
            pp_window::mark(res->inputs.size(),b);
        }
    }
    for (unsigned b=0;b+1<width;++b) {
        streams=states[b];
        res->t_h_nextn=read(model.hc_head_read,model.output_norm,-1);
        if (!h_nextn_dev) {
            ggml_build_forward_expand(gf,res->t_h_nextn);
            ggml_set_output(res->t_h_nextn);
            pp_window::hidden.push_back(res->t_h_nextn);
        }
        build_h_nextn_dev();
        pp_window::mark(res->inputs.size(),b);
    }
    streams=states[width-1];
    return read(model.hc_head_read,model.output_norm,-1);
}
