// Private AVX2 experiment. Include in the original CPU translation unit.
#include "simd-mappings.h"
#include <immintrin.h>

static inline __attribute__((always_inline)) void pp_dot(int n, int r,
        const block_mxfp4 * x, const block_q8_0 * const * y, float * result) {
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mask = _mm_set1_epi8(15);
    __m256 sums[3][2] = {0};
    for (int b = 0; b < n/32; b += 2) {
        for (int half = 0; half < 2; ++half) {
            const int i = b + half;
            __m128i q = _mm_loadu_si128((const __m128i *) x[i].qs);
            __m256i a = _mm256_set_m128i(
                _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q,4),mask)),
                _mm_shuffle_epi8(lut, _mm_and_si128(q,mask)));
            __m256i ax = _mm256_sign_epi8(a,a);
            float scale = GGML_CPU_E8M0_TO_FP32_HALF(x[i].e);
            for (int j = 0; j < r; ++j) {
                __m256i z = _mm256_loadu_si256((const __m256i *) y[j][i].qs);
                __m256i pairs = _mm256_maddubs_epi16(ax,_mm256_sign_epi8(z,a));
                __m256i p = _mm256_madd_epi16(pairs,_mm256_set1_epi16(1));
                __m256 d = _mm256_set1_ps(GGML_CPU_FP16_TO_FP32(y[j][i].d)*scale);
                sums[j][half] = _mm256_fmadd_ps(d,_mm256_cvtepi32_ps(p),sums[j][half]);
            }
        }
    }
    for (int j = 0; j < r; ++j) {
        __m256 z = _mm256_add_ps(sums[j][0],sums[j][1]);
        __m128 s = _mm_add_ps(_mm256_extractf128_ps(z,1),_mm256_castps256_ps128(z));
        s = _mm_add_ps(s,_mm_movehl_ps(s,s));
        result[j] = _mm_cvtss_f32(_mm_add_ss(s,_mm_movehdup_ps(s)));
    }
}

static __attribute__((noinline)) void pp_two(int n, const block_mxfp4 * x,
        const block_q8_0 * const * y, float * out) {
    pp_dot(n,2,x,y,out);
}

static __attribute__((noinline)) void pp_three(int n, const block_mxfp4 * x,
        const block_q8_0 * const * y, float * out) {
    pp_dot(n,3,x,y,out);
}
