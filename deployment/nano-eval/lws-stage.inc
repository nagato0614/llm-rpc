// One Nano cache group. Reuse full slot ranges without moving graph bindings.
auto & tr=sweep::transfer;
auto & ls=g.layers;
auto idx=std::find(ls.begin(),ls.end(),il)-ls.begin();
const int faces=sweep::faces;
const int face=idx%faces;
auto ok=[](cudaError_t rc) { GGML_ASSERT(rc==cudaSuccess); };
if (!sweep::restore) {
    GGML_ASSERT((faces==1 || faces==2) && idx==0 && ls.size()==28 && g.host &&
                !is_borrowed(l.ig) && g.n_slots>=faces*512 && g.banks.size()==2);
    ggml_backend_synchronize(backend);
    reset_group(g);
    ok(cudaStreamCreateWithFlags(&tr.stream,cudaStreamNonBlocking));
    for (int a=0;a<faces;++a) {
        ok(cudaEventCreate(&tr.start[a]));
        ok(cudaEventCreate(&tr.ready[a]));
    }
    fprintf(stderr,"WBANK %d %d %zu %zu\n",faces,g.n_slots,g.banks[0]->nb[2],g.banks[1]->nb[2]);
    sweep::restore=[this,&g,backend,faces,ok]() {
        auto & tr=sweep::transfer;
        auto t=ggml_time_us();
        ggml_backend_synchronize(backend);
        ok(cudaStreamSynchronize(tr.stream));
        reset_group(g);
        g.dev.host_newer=true;
        g.dev.dev_newer=false;
        for (int a=0;a<faces;++a) {
            ok(cudaEventDestroy(tr.start[a]));
            ok(cudaEventDestroy(tr.ready[a]));
        }
        ok(cudaStreamDestroy(tr.stream));
        tr={};
        fprintf(stderr,"WRESET %lld %d\n",(long long)(ggml_time_us()-t),g.n_slots);
    };
}
auto enqueue=[&](int j) {
    int a=j%faces;
    int target=ls[j];
    auto & weights=layers[target].experts;
    GGML_ASSERT(weights.size()==2);
    tr.submission[a]=ggml_time_us();
    ok(cudaEventRecord(tr.start[a],tr.stream));
    for (size_t ip=0;ip<2;++ip) {
        auto * w=weights[ip];
        auto * b=g.banks[ip];
        GGML_ASSERT(w->ne[2]==512 && w->nb[2]==b->nb[2] && w->nb[2]==1671168 && ggml_is_contiguous(w));
        for (auto * scale:g.scale_banks[ip]) GGML_ASSERT(!scale);
        auto bytes=512*w->nb[2];
        GGML_ASSERT((a+1)*bytes<=ggml_nbytes(b));
        ok(cudaMemcpyAsync((char *)b->data+a*bytes,w->data,bytes,cudaMemcpyHostToDevice,tr.stream));
        sweep::stats[target].bytes+=bytes;
    }
    sweep::stats[target].fills+=512;
    ok(cudaEventRecord(tr.ready[a],tr.stream));
    tr.tag[a]=target;
};
if (tr.current!=il) {
    ggml_backend_synchronize(backend);
    if (tr.current>=0) {
        auto * old=g.lru.slot_map[tr.current];
        std::fill(old,old+512,g.lru.empty);
    }
    if (faces==1 || idx==0) enqueue(idx);
    GGML_ASSERT(tr.tag[face]==il);
    auto enter=ggml_time_us();
    ok(cudaEventSynchronize(tr.ready[face]));
    auto end=ggml_time_us();
    float ms=0;
    ok(cudaEventElapsedTime(&ms,tr.start[face],tr.ready[face]));
    fprintf(stderr,"WDMA %d %d %.3f %lld %lld\n",il,face,ms,(long long)(end-enter),(long long)(end-tr.submission[face]));
    if (sweep::check) {
        std::vector<char> tmp(8<<20);
        for (size_t i=0;i<2;++i) {
            size_t total=512*l.experts[i]->nb[2];
            for (size_t k=0;k<total;k+=tmp.size()) {
                size_t amount=std::min(tmp.size(),total-k);
                ggml_backend_tensor_get(g.banks[i],tmp.data(),face*total+k,amount);
                GGML_ASSERT(!memcmp(tmp.data(),(char *)l.experts[i]->data+k,amount));
            }
        }
    }
    for(int e=0;e<512;++e) g.lru.slot_map[il][e]=face*512+e;
    tr.current=il;
    if (faces==2 && idx+1<(int)ls.size()) enqueue(idx+1);
}
for(int e:ids) GGML_ASSERT(e>=0 && e<512 && g.lru.slot_map[il][e]==face*512+e);
ggml_backend_tensor_set_async(backend,dst,l.slot_map->data,0,ggml_nbytes(l.slot_map));
return true;
