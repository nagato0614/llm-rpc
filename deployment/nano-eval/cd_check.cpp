#include "sampler.inc"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstring>

static uint64_t fingerprint(const void * p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    const auto * bytes = (const uint8_t *)p;
    for (size_t i=0;i<n;++i) h = (h ^ bytes[i])*1099511628211ULL;
    return h;
}

static bool inspect(ggml_tensor * t, bool ask, void *) {
    static const auto path=std::string(getenv("NANO_TF_DIR"))+"/";
    int layer;
    bool output=sscanf(t->name,"l_out-%d",&layer)==1;
    bool router=sscanf(t->name,"ffn_moe_topk-%d",&layer)==1;
    bool idx=sscanf(t->name,"indexer_top_k-%d",&layer)==1;
    if (ask) return (output || router || idx) && t->ne[1]>1 && !access((path+"arm").c_str(),F_OK);
    static auto * fp=fopen((path+"check").c_str(),"w");
    GGML_ASSERT(fp && t->nb[0]==4 && ggml_type_size(t->type)==4);
    std::vector<int> buf(ggml_nelements(t));
    if (ggml_is_contiguous(t)) {
        ggml_backend_tensor_get(t,buf.data(),0,ggml_nbytes(t));
    } else {
        GGML_ASSERT(t->ne[2]==1 && t->ne[3]==1);
        for (int j=0;j<t->ne[1];++j)
            ggml_backend_tensor_get(t,buf.data()+j*t->ne[0],j*t->nb[1],4*t->ne[0]);
    }
    auto h=fingerprint(buf.data(),buf.size()*4);
    int invalid=0;
    if (output) {
        GGML_ASSERT(t->type==GGML_TYPE_F32);
        for (int i:buf) {
            float f;
            memcpy(&f,&i,4);
            invalid+=!std::isfinite(f);
        }
    } else {
        GGML_ASSERT(t->type==GGML_TYPE_I32);
        for (size_t i=0;i<buf.size();i+=t->ne[0]) std::sort(buf.begin()+i,buf.begin()+i+t->ne[0]);
    }
    fprintf(fp,"%s %ld %ld %lx %lx %d\n",t->name,t->ne[0],ggml_nelements(t)/t->ne[0],h,
            fingerprint(buf.data(),buf.size()*4),invalid);
    fflush(fp);
    return true;
}

extern "C" llama_context * llama_init_from_model(llama_model * model, llama_context_params params) {
    static auto init=lookup<decltype(&llama_init_from_model)>("llama_init_from_model");
    GGML_ASSERT(!params.cb_eval);
    params.cb_eval=inspect;
    return init(model,params);
}
