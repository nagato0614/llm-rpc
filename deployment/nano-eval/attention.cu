// Independent single-head diagnostics for the 16 x 256 x 128 attention fixture.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int n = 16, length = 256, width = 128, tile = 16;
void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(code));
        std::exit(1);
    }
}

__global__ void scores(const float * q, const float * k, const float * mask, float * stages, half * weights) {
    const int row = blockIdx.x;
    const int j = threadIdx.x;
    const int index = row*length+j;
    float dot = 0;
    for (int c=0;c<width;++c) dot = fmaf(q[row*width+c],k[j*width+c],dot);
    const float scaled = dot*0.125f;
    const float score = scaled+mask[index];
    __shared__ float shared[length];
    shared[j] = score;
    __syncthreads();
    float maximum = -INFINITY;
    for (int t=j/tile*tile;t<j/tile*tile+tile;++t) maximum = fmaxf(maximum,shared[t]);
    const float exp_value = isfinite(maximum) ? expf(score-(maximum+3.0f*0.6931f)) : 0.0f;
    shared[j] = exp_value;
    __syncthreads();
    float total = 0;
    for (int t=j/tile*tile;t<j/tile*tile+tile;++t) total += shared[t];
    weights[index] = __float2half_rn(exp_value);
    const float data[] = {dot,scaled,score,maximum,exp_value,total ? exp_value/total : 0.0f,__half2float(weights[index])};
    for (int i=0;i<7;++i) stages[i*n*length+index] = data[i];
}

template<class T> __global__ void weighted(const half * weights, const half * v, T * output) {
    using namespace nvcuda::wmma;
    const int part = blockIdx.x;
    const int col = blockIdx.y*16;
    fragment<accumulator,16,16,16,T> acc;
    fill_fragment(acc,0);
    for (int j=part*tile;j<(part+1)*tile;j+=16) {
        fragment<matrix_a,16,16,16,half,row_major> a;
        fragment<matrix_b,16,16,16,half,row_major> b;
        load_matrix_sync(a,weights+j,length);
        load_matrix_sync(b,v+j*width+col,width);
        mma_sync(acc,a,b,acc);
    }
    store_matrix_sync(output+part*n*width+col,acc,width,mem_row_major);
}

template<class T> T * allocate(size_t count) {
    T * ptr;
    check(cudaMalloc(&ptr,count*sizeof(T)));
    return ptr;
}
template<class T> void emit(T * ptr,size_t count) {
    std::vector<T> data(count);
    check(cudaMemcpy(data.data(),ptr,count*sizeof(T),cudaMemcpyDeviceToHost));
    if (std::fwrite(data.data(),sizeof(T),count,stdout)!=count) std::exit(1);
    check(cudaFree(ptr));
}
}
int main() {
    constexpr int size = n*width+2*length*width+n*length;
    std::vector<float> input(size);
    if (std::fread(input.data(),sizeof(float),size,stdin)!=size) return 1;
    float * data = allocate<float>(size);
    check(cudaMemcpy(data,input.data(),size*sizeof(float),cudaMemcpyHostToDevice));
    auto * stages = allocate<float>(7*n*length);
    auto * weights = allocate<half>(n*length);
    auto * v = allocate<half>(length*width);
    std::vector<half> host_v(length*width);
    for (int i=0;i<length*width;++i) host_v[i]=__float2half(input[n*width+length*width+i]);
    check(cudaMemcpy(v,host_v.data(),host_v.size()*sizeof(half),cudaMemcpyHostToDevice));
    scores<<<n,length>>>(data,data+n*width,data+n*width+2*length*width,stages,weights);
    auto * f16 = allocate<half>(16*n*width);
    auto * f32 = allocate<float>(16*n*width);
    weighted<<<dim3(16,8),32>>>(weights,v,f16);
    weighted<<<dim3(16,8),32>>>(weights,v,f32);
    check(cudaDeviceSynchronize());
    emit(stages,7*n*length);
    emit(f16,16*n*width);
    emit(f32,16*n*width);
    check(cudaFree(v));
    check(cudaFree(data));
    check(cudaFree(weights));
}
