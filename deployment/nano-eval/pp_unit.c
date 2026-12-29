#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"
#include "quants.h"
#include "pp_multi.h"
#include <time.h>

int main(void) {
    ggml_cpu_init();
    const int blocks = 128*768*48;
    block_mxfp4 * weights = malloc(sizeof(*weights)*blocks);
    if (!weights) return 2;
    block_q8_0 inputs[3][128];
    const block_q8_0 * y[] = {inputs[0],inputs[1],inputs[2]};
    for (int i=0; i<blocks; ++i) {
        weights[i].e = 108 + rand()%24;
        for (int j=0; j<16; ++j) weights[i].qs[j] = rand();
    }
    for (int j=0; j<3; ++j) for (int i=0; i<128; ++i) {
        inputs[j][i].d = 0x2400 + rand()%4096;
        for (int k=0; k<32; ++k) inputs[j][i].qs[k] = rand();
    }
    for (int n=768; n<=4096; n+=3328) for (int r=2; r<=3; ++r) {
        int stride=n/32;
        for (int i=0; i<blocks; i+=stride) {
            float ref[3],test[3];
            for (int j=0; j<r; ++j) ggml_vec_dot_mxfp4_q8_0(n,ref+j,0,weights+i,0,y[j],0,1);
            (r==2?pp_two:pp_three)(n,weights+i,y,test);
            if (memcmp(ref,test,r*sizeof(float))) return 3;
        }
        for (int hot=0; hot<=1; ++hot) for (int rep=0; rep<6; ++rep) {
            for (int a=0; a<2; ++a) {
                int opt=a^(rep%2);
                clock_t begin=clock();
                float t[3];
                double sum=0;
                for (int i=0; i<blocks; i+=stride) {
                    block_mxfp4 * x=weights+(hot?i%(16*stride):i);
                    if (opt) (r==2?pp_two:pp_three)(n,x,y,t);
                    else for (int j=0; j<r; ++j) ggml_vec_dot_mxfp4_q8_0(n,t+j,0,x,0,y[j],0,1);
                    for (int j=0; j<r; ++j) sum+=t[j];
                }
                printf("%d,%d,%d,%d,%d,%.9f,%.9g\n",n,r,hot,rep,opt,(clock()-begin)/(double)CLOCKS_PER_SEC,sum);
            }
        }
    }
    free(weights);
    return 0;
}
