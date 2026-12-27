// This block runs only in the diagnostic library, inside process_ubatch.
auto & trial = nano_l1::run;
if (trial.stage==1) {
    nano_l1::require(moe_cache && !cparams.cb_eval,"L1 requires the normal cache path");
    trial.restore = nano_l1::checkpoint();
    trial.taps.clear();
    trial.reference.clear();
    graph_reuse_disable = true;
}
if (trial.stage==2) {
    nano_l1::require(bool(trial.restore),"missing checkpoint");
    trial.restore();
    trial.restore = {};
    nano_l1::bytes activation;
    for (int il=0; il<int(model.hparams.n_layer()); ++il) {
        trial.layer = il;
        trial.taps.clear();
        trial.input = nullptr;
        ggml_backend_sched_reset(sched.get());
        gf_res_prev_active = nullptr;
        res->reset();
        gf = model.build_graph(gparams);
        for (auto * t=ggml_get_first_tensor(res->get_ctx());t;t=ggml_get_next_tensor(res->get_ctx(),t)) {
            if (t->flags & GGML_TENSOR_FLAG_INPUT) ggml_build_forward_expand(gf,t);
        }
        nano_l1::require(gf && ggml_backend_sched_alloc_graph(sched.get(),gf),"layer allocation");
        res->set_inputs(&ubatch);
        if (il>0) {
            const auto key = "l_out-"+std::to_string(il-1);
            if (trial.selected.count(il)) activation = trial.reference.at(key);
            nano_l1::write(trial.input,activation);
        }
        const auto start = ggml_time_us();
        ret = graph_compute(gf,ubatch.n_tokens>1);
        nano_l1::require(ret==GGML_STATUS_SUCCESS,"layer graph");
        ggml_backend_sched_synchronize(sched.get());
        const auto elapsed = ggml_time_us()-start;
        for (const auto & item : trial.taps) {
            const auto & name = item.first;
            const auto bytes = nano_l1::read(item.second);
            const auto found = trial.reference.find(name);
            const bool match = found!=trial.reference.end() && found->second==bytes;
            if (!match && found!=trial.reference.end() && name.rfind("indexer_top_k-",0)==0 &&
                    item.second->type==GGML_TYPE_I32 && bytes.size()==found->second.size()) {
                const auto width = size_t(item.second->ne[0]);
                const auto count = bytes.size()/sizeof(int32_t);
                std::vector<int32_t> a(count), b(count);
                std::memcpy(a.data(),bytes.data(),bytes.size());
                std::memcpy(b.data(),found->second.data(),bytes.size());
                size_t changed = 0;
                for (size_t offset=0;offset<count;offset+=width) {
                    std::sort(a.begin()+offset,a.begin()+offset+width);
                    std::sort(b.begin()+offset,b.begin()+offset+width);
                    changed += !std::equal(a.begin()+offset,a.begin()+offset+width,b.begin()+offset);
                }
                // Diagnostic only: retain the original byte comparison below.
                std::fprintf(stderr,"NANO_INDEXER_DIFF %s %zu %zu\n",name.c_str(),changed,count/width);
            }
            std::printf("tap %s %d\n",name.c_str(),match);
        }
        if (trial.selected.count(il)) std::printf("layer %d %lld\n",il,(long long)elapsed);
        if (il+1<int(model.hparams.n_layer())) activation = nano_l1::read(res->get_embd());
    }
    trial.layer = -1;
    return res;
}
