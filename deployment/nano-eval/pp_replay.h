// Diagnostic replay only. Keep the real graph output intact.
#include "pp_multi.h"

struct pp_item {
    int expert, token, rank;
    block_q8_0 input[128];
};

struct pp_window {
    int used, calls;
    struct pp_item * items;
    char * reference;
    char * restored;
    int * order;
    int * offsets;
    int64_t start;
};

static void pp_replay(const struct ggml_compute_params * params, struct ggml_tensor * dst,
        const struct mmid_row_mapping * matrix_rows, const int64_t * counts) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];
    const int n = src0->ne[0], rows = src0->ne[1], experts = src0->ne[2];
    int layer;
    if (!getenv("PP_ARM") || access(getenv("PP_ARM"),F_OK) || src0->type != GGML_TYPE_MXFP4 || ids->ne[1] != 32 ||
        (sscanf(dst->name,"ffn_moe_up-%d",&layer)!=1 && sscanf(dst->name,"ffn_moe_down-%d",&layer)!=1) ||
        (layer!=4 && layer!=17 && layer!=30)) return;
    GGML_ASSERT(((n==4096 && rows==768) || (n==768 && rows==4096)) && experts<=512 && ids->ne[0]<=32);
    static struct pp_window windows[32][2];
    struct pp_window * w = &windows[layer][n==4096];
    if (w->calls >= 4) return;
    const int slots = 128*ids->ne[0];
    const int width = rows*dst->nb[0];
    const int ith=params->ith;
    ggml_barrier(params->threadpool);
    if (!ith) {
        if (!w->calls) {
            w->items = calloc(slots,sizeof(*w->items));
            w->order = calloc(slots,sizeof(int));
            w->offsets = calloc(4*(experts+1),sizeof(int));
            w->reference = malloc((size_t) slots*width);
            w->restored = malloc((size_t) slots*width);
            GGML_ASSERT(w->items && w->order && w->offsets && w->reference && w->restored);
        }
        size_t size=ggml_row_size(GGML_TYPE_Q8_0,n);
        const char * data=src1->type==GGML_TYPE_Q8_0 ? src1->data : params->wdata;
        for (int e=0;e<experts;++e) for (int j=0;j<counts[e];++j) {
            struct mmid_row_mapping mm=MMID_MATRIX_ROW(e,j);
            GGML_ASSERT(w->used < slots);
            struct pp_item * t=w->items+w->used++;
            t->expert=e;
            t->token=32*w->calls+mm.i2;
            t->rank=mm.i1;
            int a=mm.i1%src1->ne[1];
            size_t off=src1->type!=GGML_TYPE_Q8_0 || ggml_is_contiguous(src1) ?
                size*(a+mm.i2*src1->ne[1]) : a*src1->nb[1]+mm.i2*src1->nb[2];
            memcpy(t->input,data+off,size);
            memcpy(w->reference+(t->token*ids->ne[0]+t->rank)*width,
                   (char *)dst->data+mm.i1*dst->nb[1]+mm.i2*dst->nb[2],width);
        }
    }
    ggml_barrier(params->threadpool);
    if (w->calls==3) {
        for (int rep=0;rep<4;++rep) for (int test=0;test<9;++test) {
            int code=rep%2 ? 8-test : test;
            int g=1<<(code/3), r=1+code%3;
            int jobs=4/g*experts;
            if (!ith) {
                w->start=ggml_time_us();
                memset(w->offsets,0,(jobs+1)*sizeof(int));
                for (int i=0;i<w->used;++i) {
                    struct pp_item * t=w->items+i;
                    ++w->offsets[t->token/(32*g)*experts+t->expert];
                }
                for (int j=1;j<=jobs;++j) w->offsets[j]+=w->offsets[j-1];
                for (int i=w->used-1;i>=0;--i) {
                    struct pp_item * t=w->items+i;
                    w->order[--w->offsets[t->token/(32*g)*experts+t->expert]]=i;
                }
            }
            ggml_barrier(params->threadpool);
            for (int job=0;job<jobs;++job) {
                for (int i=w->offsets[job];i<w->offsets[job+1];i+=r) {
                    int nr=MIN(r,w->offsets[job+1]-i);
                    const block_q8_0 * y[3];
                    char * out[3];
                    for (int j=0;j<nr;++j) {
                        struct pp_item * t=w->items+w->order[i+j];
                        y[j]=t->input;
                        out[j]=w->restored+(t->token*ids->ne[0]+t->rank)*width;
                    }
                    for (int k=ith*rows/params->nth;k<(ith+1)*rows/params->nth;++k) {
                        const char * x=(const char *)src0->data+(job%experts)*src0->nb[2]+k*src0->nb[1];
                        float v[3];
                        if (nr==1) type_traits_cpu[GGML_TYPE_MXFP4].vec_dot(n,v,0,x,0,y[0],0,1);
                        else (nr==2 ? pp_two : pp_three)(n,(const block_mxfp4 *)x,y,v);
                        for (int j=0;j<nr;++j) type_traits_cpu[dst->type].from_float(v+j,out[j]+k*dst->nb[0],1);
                    }
                }
            }
            ggml_barrier(params->threadpool);
            if (!ith) {
                int64_t elapsed=ggml_time_us()-w->start;
                for (int i=0;i<w->used;++i) {
                    struct pp_item * t=w->items+i;
                    int off=(t->token*ids->ne[0]+t->rank)*width;
                    GGML_ASSERT(!memcmp(w->reference+off,w->restored+off,width));
                }
                fprintf(stderr,"PPREPLAY %d %d %d %d %d %d %lld\n",layer,n,rep,g,r,w->used,(long long)elapsed);
            }
            ggml_barrier(params->threadpool);
        }
    }
    ggml_barrier(params->threadpool);
    if (!ith && ++w->calls==4) {
        free(w->items); free(w->order); free(w->offsets);
        free(w->reference); free(w->restored);
    }
    ggml_barrier(params->threadpool);
}
