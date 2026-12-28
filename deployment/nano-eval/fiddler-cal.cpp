// One real expert, including the two ID matmuls and squared ReLU.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

template<class F> static double measure(F f) {
    using clock = std::chrono::steady_clock;
    std::vector<double> times;
    for (int i = 0; i < 27; ++i) {
        auto t = clock::now();
        f();
        if (i >= 6) times.push_back(std::chrono::duration<double, std::micro>(clock::now()-t).count());
    }
    std::sort(times.begin(), times.end());
    return times[10];
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    auto file = gguf_init_from_file(argv[1], {true, nullptr});
    GGML_ASSERT(file);
    std::ifstream input(argv[1], std::ios::binary);
    auto cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 8);
    auto gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    GGML_ASSERT(gpu);
    std::map<std::pair<int,int>, bool> seen;
    for (int i = 0; i < gguf_get_n_tensors(file); ++i) {
        std::string name = gguf_get_tensor_name(file, i);
        auto pos = name.find("ffn_up_exps.weight");
        if (pos == std::string::npos) continue;
        auto j = gguf_find_tensor(file, (name.substr(0,pos)+"ffn_down_exps.weight").c_str());
        GGML_ASSERT(j >= 0);
        auto a = gguf_get_tensor_ne(file,i);
        auto b = gguf_get_tensor_ne(file,j);
        int d = a[0], f = a[1];
        GGML_ASSERT(b[0] == f && b[1] == d && gguf_get_tensor_type(file,i) == GGML_TYPE_MXFP4 &&
                    gguf_get_tensor_type(file,j) == GGML_TYPE_MXFP4);
        if (!seen.emplace(std::make_pair(d,f),true).second) continue;
        size_t bytes = ggml_row_size(GGML_TYPE_MXFP4,d)*f;
        auto read = [&](int id) {
            std::vector<char> v(bytes);
            input.seekg(gguf_get_data_offset(file)+gguf_get_tensor_offset(file,id));
            GGML_ASSERT(input.read(v.data(),bytes));
            return v;
        };
        auto up = read(i), down = read(j);
        for (int n : {1,2,4,8,16,32}) {
            std::vector<float> x(d*n,0.01f), y(d*n);
            double transfer = 0, activation = 0, device = 0, host = 0, combined = 0;
            for (auto be : {gpu,cpu}) {
                auto ctx = ggml_init({2<<20,nullptr,true});
                auto u = ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,d,f,1);
                auto w = ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP4,f,d,1);
                auto ids = ggml_new_tensor_2d(ctx,GGML_TYPE_I32,1,n);
                auto src = ggml_new_tensor_3d(ctx,GGML_TYPE_F32,d,1,n);
                auto mid = ggml_sqr(ctx,ggml_relu(ctx,ggml_mul_mat_id(ctx,u,src,ids)));
                auto out = ggml_mul_mat_id(ctx,w,mid,ids);
                auto graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph,out);
                auto buf = ggml_backend_alloc_ctx_tensors(ctx,be);
                GGML_ASSERT(buf);
                ggml_backend_buffer_clear(buf,0);
                ggml_backend_tensor_set(src,x.data(),0,x.size()*4);
                auto upload = [&] {
                    ggml_backend_tensor_set(u,up.data(),0,bytes);
                    ggml_backend_tensor_set(w,down.data(),0,bytes);
                    ggml_backend_synchronize(be);
                };
                upload();
                auto compute = [&] { GGML_ASSERT(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS); };
                if (be == gpu) {
                    transfer = measure(upload);
                    device = measure(compute);
                    combined = measure([&] { upload(); compute(); });
                    activation = measure([&] {
                        ggml_backend_tensor_get(src,x.data(),0,x.size()*4);
                        ggml_backend_tensor_set(out,y.data(),0,y.size()*4);
                        ggml_backend_synchronize(be);
                    });
                } else {
                    host = measure(compute);
                }
                compute();
                ggml_backend_tensor_get(out,y.data(),0,y.size()*4);
                for (float v : y) GGML_ASSERT(std::isfinite(v));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            }
            printf("%d %d %d %zu %.3f %.3f %.3f %.3f %.3f\n",d,f,n,2*bytes,host,activation,device,transfer,combined);
        }
    }
    GGML_ASSERT(!seen.empty());
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    gguf_free(file);
}
