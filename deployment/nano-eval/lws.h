#pragma once
#include <array>
#include <vector>
#include <functional>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
namespace sweep {
inline const int faces = std::getenv("LW_FACES") ? std::atoi(std::getenv("LW_FACES")) : 0;
inline const bool check = std::getenv("LW_CHECK") != nullptr;
struct Stats {
    unsigned calls=0, tokens=0, fills=0, repeat=0, cpu=0, hits=0, pairs=0;
    unsigned long long bytes=0;
    std::array<unsigned short,512> count{};
};
inline thread_local Stats stats[40];
inline thread_local std::function<void()> restore;
inline thread_local int passes=0;
inline thread_local int64_t residual_us=0;
inline void finish(bool completed) {
    if (restore) { restore(); restore = {}; }
    for (int i=0;i<40;++i) {
        auto & s=stats[i];
        if (s.calls) {
            fprintf(stderr,"WSTAT %d %u %u %u %u %u %u %u %llu\n",i,s.calls,s.tokens,s.pairs,s.hits,s.cpu,s.fills,s.repeat,s.bytes);
            s={};
        }
    }
    fprintf(stderr,"WPASS %d %lld %d\n",passes,(long long)residual_us,completed);
    residual_us=0;
    passes=0;
}
}
