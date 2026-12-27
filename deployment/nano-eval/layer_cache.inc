// Checkpoint the private Nano cache. The banks are immutable
// expert weights indexed by the slot table, so only changed slots need refilling.
std::function<void()> checkpoint() {
    using namespace nano_l1;
    require(!borrow_active() && !groups.empty(),"unsupported cache layout");
    struct saved_group {
        moe_cache_lru lru;
        std::map<ggml_tensor *,bytes> tensors;
        bool host_newer;
        int64_t counts[2];
    };
    std::vector<saved_group> saved;
    std::vector<std::vector<int32_t>> experts;
    std::vector<uint32_t> carry;
    for (auto & g : groups) {
        require(g.host,"nonresident experts");
        ggml_backend_synchronize(devices[g.id].backend);
        download(g);
        saved_group s{g.lru,{},g.dev.host_newer,{g.dev.counts[0],g.dev.counts[1]}};
        for (auto * t : {g.dev.map,g.dev.lru,g.dev.crf,g.dev.last_use,g.dev.clock,g.dev.carry}) {
            if (t) s.tensors.emplace(t,read(t));
        }
        for (int il : g.layers) {
            for (auto * t : {layers[il].slot_map,layers[il].cpu_map}) {
                if (t) s.tensors.emplace(t,read(t));
            }
        }
        saved.push_back(std::move(s));
    }
    for (auto & l : layers) {
        experts.push_back(l.cpu_experts);
        carry.push_back(l.cpu_acc);
    }
    return [this,saved=std::move(saved),experts=std::move(experts),carry=std::move(carry)] {
        using namespace nano_l1;
        size_t changed = 0;
        size_t learned_bytes = 0;
        for (size_t i=0;i<groups.size();++i) {
            auto & g = groups[i];
            const auto & s = saved[i];
            ggml_backend_synchronize(devices[g.id].backend);
            download(g);
            for (int slot=0;slot<g.n_slots;++slot) {
                const auto key = s.lru.key_of[slot];
                if (key<0 || key==g.lru.key_of[slot]) continue;
                const auto & l = layers[s.lru.key_layer(key)];
                const int expert = s.lru.key_expert(key);
                for (size_t j=0;j<l.experts.size();++j) {
                    auto * w = l.experts[j];
                    const size_t size = w->nb[2];
                    const auto * src = static_cast<const unsigned char *>(w->data)+expert*size;
                    ggml_backend_tensor_set(g.banks[j],src,slot*size,size);
                    bytes verify(size);
                    ggml_backend_tensor_get(g.banks[j],verify.data(),slot*size,size);
                    require(!std::memcmp(verify.data(),src,size),"expert bank restore");
                    for (int k=0;k<LLAMA_MOE_CACHE_SCALE_COUNT;++k) {
                        if (auto * scale = g.scale_banks[j][k]) {
                            const size_t rows = g.scale_rows[j][k];
                            ggml_backend_tensor_set(scale,l.scales[j][k].data()+expert*rows,slot*rows*sizeof(float),rows*sizeof(float));
                        }
                    }
                }
                ++changed;
            }
            // The extended carry contains the per-layer controller after the carry vector.
            if (g.dev.carry && g.dev.carry->ne[1]>1) {
                const auto & raw = s.tensors.at(g.dev.carry);
                const size_t offset = g.dev.carry->ne[0]*sizeof(int32_t);
                require(raw.size()>offset,"missing controller state");
                learned_bytes += raw.size()-offset;
            }
            g.lru = s.lru;
            g.dev.host_newer = s.host_newer;
            g.dev.dev_newer = false;
            std::copy_n(s.counts,2,g.dev.counts);
            for (const auto & item : s.tensors) {
                write(item.first,item.second);
                require(read(item.first)==item.second,"cache metadata restore");
            }
        }
        for (size_t i=0;i<layers.size();++i) {
            layers[i].cpu_experts = experts[i];
            layers[i].cpu_acc = carry[i];
        }
        std::printf("cache %zu %zu\n",groups.size(),changed);
        std::printf("learning %zu %zu\n",groups.size(),learned_bytes);
    };
}
