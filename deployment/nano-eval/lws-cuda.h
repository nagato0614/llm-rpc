#pragma once
#include <cuda_runtime_api.h>
#include <cstring>
namespace sweep {
struct Transfer {
    cudaStream_t stream{};
    cudaEvent_t start[2]{}, ready[2]{};
    int tag[2]={-1,-1};
    int current=-1;
    int64_t submission[2]{};
};
inline thread_local Transfer transfer;
}
