/* AVX2 INT8 packed projections: vector lanes are independent OUTPUT
 * channels, not reduction lanes. Float64 input-order accumulation matches
 * the established scalar path; no activation quantization or weight copy. */
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#include <stdint.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma"),always_inline))
#endif
static inline __m256d four_codes(__m128i codes) {
  return _mm256_cvtepi32_pd(_mm_cvtepi8_epi32(codes));
}
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma"),always_inline))
#endif
static inline void exact_projection(float* y0, float* y1,
    const float* x0, const float* x1, const int8_t* w,
    const float* scale, const float* bias, long long inF, long long outF,
    int pair) {
  long long j = 0;
  for (; j + 4 <= outF; j += 4) {
    const int8_t* w0 = w + j*inF;
    const int8_t* w1 = w0 + inF;
    const int8_t* w2 = w1 + inF;
    const int8_t* w3 = w2 + inF;
    __m256d a = _mm256_setzero_pd(), b = a;
    long long i = 0;
    for (; i + 8 <= inF; i += 8) {
      /* 4x8 byte tile -> eight sets of four output-channel codes.
       * Each load is exactly 8 valid bytes, including unaligned rows. */
      __m128i lo = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(w0+i)),
                                    _mm_loadl_epi64((const __m128i*)(w1+i)));
      __m128i hi = _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(w2+i)),
                                    _mm_loadl_epi64((const __m128i*)(w3+i)));
      __m128i low = _mm_unpacklo_epi16(lo,hi);
      __m128i high = _mm_unpackhi_epi16(lo,hi);
      /* binary32 * signed byte is exactly representable in binary64.
       * FMA therefore matches a separate exact product + rounded sum,
       * with exactly the same order within each output channel. */
#define STEP(v,k) do { \
  __m256d weight = four_codes(v); \
  a = _mm256_fmadd_pd(_mm256_set1_pd((double)x0[i+(k)]),weight,a); \
  if (pair) b = _mm256_fmadd_pd(_mm256_set1_pd((double)x1[i+(k)]),weight,b); \
} while(0)
      STEP(low,0); STEP(_mm_srli_si128(low,4),1);
      STEP(_mm_srli_si128(low,8),2); STEP(_mm_srli_si128(low,12),3);
      STEP(high,4); STEP(_mm_srli_si128(high,4),5);
      STEP(_mm_srli_si128(high,8),6); STEP(_mm_srli_si128(high,12),7);
#undef STEP
    }
    for (; i < inF; ++i) {
      __m256d weight = _mm256_cvtepi32_pd(_mm_set_epi32(w3[i],w2[i],w1[i],w0[i]));
      a = _mm256_fmadd_pd(_mm256_set1_pd((double)x0[i]),weight,a);
      if (pair) b = _mm256_fmadd_pd(_mm256_set1_pd((double)x1[i]),weight,b);
    }
    double sums0[4], sums1[4];
    _mm256_storeu_pd(sums0,a);
    if (pair) _mm256_storeu_pd(sums1,b);
    for (int k = 0; k < 4; ++k) {
      /* Preserve the scalar scale-then-bias rounding, even under FMA. */
      volatile double scaled0 = sums0[k]*(double)scale[j+k];
      y0[j+k] = (float)(scaled0+(double)bias[j+k]);
      if (pair) {
        volatile double scaled1 = sums1[k]*(double)scale[j+k];
        y1[j+k] = (float)(scaled1+(double)bias[j+k]);
      }
    }
  }
  for (; j < outF; ++j) {
    const int8_t* wrow = w+j*inF;
    double a=0, b=0;
    for (long long i=0; i<inF; ++i) {
      double weight = (double)wrow[i];
      a += (double)x0[i]*weight;
      if (pair) b += (double)x1[i]*weight;
    }
    volatile double scaled0 = a*(double)scale[j];
    y0[j] = (float)(scaled0+(double)bias[j]);
    if (pair) {
      volatile double scaled1 = b*(double)scale[j];
      y1[j] = (float)(scaled1+(double)bias[j]);
    }
  }
}
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void nml_avx2_int8_exact_f32(float* y, const float* x, const int8_t* w,
    const float* scale, const float* bias, long long inF, long long outF) {
  exact_projection(y,0,x,0,w,scale,bias,inF,outF,0);
}
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void nml_avx2_int8_exact_pair_f32(float* y0, float* y1,
    const float* x0, const float* x1, const int8_t* w,
    const float* scale, const float* bias, long long inF, long long outF) {
  exact_projection(y0,y1,x0,x1,w,scale,bias,inF,outF,1);
}
#endif
