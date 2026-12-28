// CUPTI activity timestamps and actual backend split boundaries. No extra device fences.
static void finish_trace();
#include "timed.inc"
#include "ggml-backend.h"
#include <cupti.h>
#include <cstring>
#include <atomic>

static FILE * fp;
static std::atomic<int> state{0};
static uint64_t stamp() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void ok(CUptiResult r) {
    if (r!=CUPTI_SUCCESS) {
        const char * err=nullptr;
        cuptiGetResultString(r,&err);
        fprintf(stderr,"CUPTI failure %s\n",err);
        abort();
    }
}

static void request(uint8_t ** buf,size_t * bytes,size_t * max) {
    *bytes=4<<20;
    *buf=(uint8_t *)malloc(*bytes);
    *max=0;
}

static void complete(CUcontext ctx,uint32_t stream,uint8_t * buf,size_t,size_t size) {
    CUpti_Activity * a=nullptr;
    CUptiResult r;
    while ((r=cuptiActivityGetNextRecord(buf,size,&a))==CUPTI_SUCCESS) {
        if (a->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto * k=(CUpti_ActivityKernel11 *)a;
            fprintf(fp,"K %lu %lu %u %u %.85s\n",k->start,k->end,k->correlationId,k->streamId,k->name);
        } else if (a->kind==CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto * m=(CUpti_ActivityMemcpy6 *)a;
            fprintf(fp,"M %lu %lu %u %u %u %lu\n",m->start,m->end,m->correlationId,m->streamId,m->copyKind,m->bytes);
        } else if (a->kind==CUPTI_ACTIVITY_KIND_MEMSET) {
            auto * m=(CUpti_ActivityMemset4 *)a;
            fprintf(fp,"Z %lu %lu %u %u\n",m->start,m->end,m->correlationId,m->streamId);
        } else if (a->kind==CUPTI_ACTIVITY_KIND_DRIVER) {
            auto * d=(CUpti_ActivityAPI *)a;
            fprintf(fp,"A %lu %lu %u %u\n",d->start,d->end,d->correlationId,d->cbid);
        }
    }
    if (r!=CUPTI_ERROR_MAX_LIMIT_REACHED) ok(r);
    size_t dropped=0;
    ok(cuptiActivityGetNumDroppedRecords(ctx,stream,&dropped));
    GGML_ASSERT(!dropped);
    free(buf);
}

static const auto kinds={CUPTI_ACTIVITY_KIND_DRIVER,CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL,
                         CUPTI_ACTIVITY_KIND_MEMCPY,CUPTI_ACTIVITY_KIND_MEMSET};

extern "C" int32_t llama_process(llama_context * ctx,llama_process_type type,llama_batch_ext * batch) {
    static auto run=lookup<decltype(&llama_process)>("llama_process");
    static const auto path=std::string(getenv("NANO_TF_DIR"))+"/";
    static int calls=0;
    if (!access((path+"arm").c_str(),F_OK)) ++calls;
    const bool sparse=getenv("CD_SPARSE")!=nullptr;
    if (sparse && calls==12) finish_trace();
    if (!state && calls==(sparse ? 10 : 1)) {
        fp=fopen((path+"trace").c_str(),"w");
        GGML_ASSERT(fp);
        ok(cuptiActivityRegisterTimestampCallback(stamp));
        ok(cuptiActivityRegisterCallbacks(request,complete));
        for (auto kind:kinds) ok(cuptiActivityEnable(kind));
        state=1;
    }
    return run(ctx,type,batch);
}

static void finish_trace() {
    if (state==1) {
        state=2;
        ok(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
        for (auto kind:kinds) ok(cuptiActivityDisable(kind));
        fflush(fp);
    }

}

extern "C" ggml_status ggml_backend_graph_compute_async(ggml_backend_t be,ggml_cgraph * g) {
    static auto run=lookup<decltype(&ggml_backend_graph_compute_async)>("ggml_backend_graph_compute_async");
    if (state!=1) return run(be,g);
    auto begin=stamp();
    auto result=run(be,g);
    auto end=stamp();
    std::string labels;
    for (int i=0;i<ggml_graph_n_nodes(g);++i) {
        auto t=ggml_graph_node(g,i);
        if (t->op==GGML_OP_VIEW || t->op==GGML_OP_RESHAPE || t->op==GGML_OP_PERMUTE) continue;
        labels+=" "+std::string(ggml_op_name(t->op))+":"+t->name;
    }
    fprintf(fp,"S %lu %lu %s%s\n",begin,end,ggml_backend_name(be),labels.c_str());
    return result;
}
