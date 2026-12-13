/* Noyaux INT8 x86 pour QuantLinear (cvt epi8→f32 + FMA ; VNNI dispo). TU isolée. */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#if defined(__GNUC__) || defined(__clang__)
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512vnni,fma")
#endif

#include <immintrin.h>
#include <stdint.h>

/* y[outF] = (x_f32 · W_i8_rowmajor[out][in]) * scales + bias */
void nml_int8_gemv_f32(float* y, const float* x, const int8_t* w,
                       const float* scales, const float* bias,
                       long long inF, long long outF) {
  for (long long j = 0; j < outF; ++j) {
    const int8_t* wrow = w + j * inF;
    long long i = 0;
    __m512 vacc0 = _mm512_setzero_ps();
    __m512 vacc1 = _mm512_setzero_ps();
    for (; i + 32 <= inF; i += 32) {
      __m128i wi = _mm_loadu_si128((const __m128i*)(wrow + i));
      __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(wi));
      vacc0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i), wf, vacc0);
      __m128i wi2 = _mm_loadu_si128((const __m128i*)(wrow + i + 16));
      __m512 wfb = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(wi2));
      vacc1 = _mm512_fmadd_ps(_mm512_loadu_ps(x + i + 16), wfb, vacc1);
    }
    vacc0 = _mm512_add_ps(vacc0, vacc1);
    float acc = _mm512_reduce_add_ps(vacc0);
    for (; i < inF; ++i) acc += x[i] * (float)wrow[i];
    y[j] = acc * scales[j] + bias[j];
  }
}

void nml_vnni_gemv_u8i8(float* y, const uint8_t* x_u8, const int8_t* w,
                        const float* scales, const float* bias,
                        long long inF, long long outF, float xScale) {
  for (long long j = 0; j < outF; ++j) {
    const int8_t* wrow = w + j * inF;
    long long i = 0;
    __m512i vacc = _mm512_setzero_si512();
    for (; i + 64 <= inF; i += 64) {
      __m512i vx = _mm512_loadu_si512((const void*)(x_u8 + i));
      __m512i vw = _mm512_loadu_si512((const void*)(wrow + i));
      vacc = _mm512_dpbusd_epi32(vacc, vx, vw);
    }
    int32_t tmp[16] __attribute__((aligned(64)));
    _mm512_storeu_si512((void*)tmp, vacc);
    int32_t acc = 0;
    for (int k = 0; k < 16; ++k) acc += tmp[k];
    for (; i < inF; ++i) acc += (int32_t)x_u8[i] * (int32_t)wrow[i];
    y[j] = (float)acc * xScale * scales[j] + bias[j];
  }
}

#endif
