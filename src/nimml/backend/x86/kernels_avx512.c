/* Noyaux AVX-512F/DQ/BW/VL isolés. Compilés seulement sur x86_64/i386.
 * #pragma GCC target confine l'ISA à cette TU — le reste du binaire reste portable.
 * Commentaires en français (contrat backends). */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx512f,avx512dq,avx512bw,avx512vl,fma")
#endif

#include <immintrin.h>
#include <math.h>
#include <stdint.h>

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma"))), apply_to=function)
#endif

static inline __m512 exp512_ps(__m512 x) {
  const __m512 hi = _mm512_set1_ps(88.3762626647949f);
  const __m512 lo = _mm512_set1_ps(-88.3762626647949f);
  const __m512 L2E = _mm512_set1_ps(1.44269504088896341f);
  const __m512 C1 = _mm512_set1_ps(0.693359375f);
  const __m512 C2 = _mm512_set1_ps(-2.12194440e-4f);
  x = _mm512_min_ps(x, hi);
  x = _mm512_max_ps(x, lo);
  __m512 fx = _mm512_floor_ps(_mm512_fmadd_ps(x, L2E, _mm512_set1_ps(0.5f)));
  x = _mm512_fnmadd_ps(fx, C1, x);
  x = _mm512_fnmadd_ps(fx, C2, x);
  __m512 z = _mm512_mul_ps(x, x);
  __m512 y = _mm512_set1_ps(1.9875691500e-4f);
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(1.3981999507e-3f));
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(8.3334519073e-3f));
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(4.1665795894e-2f));
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(1.6666665459e-1f));
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(5.0000001201e-1f));
  y = _mm512_fmadd_ps(y, z, x);
  y = _mm512_add_ps(y, _mm512_set1_ps(1.0f));
  __m512i e = _mm512_slli_epi32(
      _mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(0x7f)), 23);
  return _mm512_mul_ps(y, _mm512_castsi512_ps(e));
}

static inline __m512 log512_ps(__m512 x) {
  const __m512 one = _mm512_set1_ps(1.0f);
  __mmask16 invalid = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LE_OS);
  x = _mm512_max_ps(x, _mm512_set1_ps(1.17549435e-38f));
  __m512i emm0 = _mm512_srli_epi32(_mm512_castps_si512(x), 23);
  x = _mm512_and_ps(x, _mm512_castsi512_ps(_mm512_set1_epi32(~0x7f800000)));
  x = _mm512_or_ps(x, _mm512_castsi512_ps(_mm512_set1_epi32(0x3f000000)));
  emm0 = _mm512_sub_epi32(emm0, _mm512_set1_epi32(0x7f));
  __m512 e = _mm512_add_ps(_mm512_cvtepi32_ps(emm0), one);
  __mmask16 mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(0.707106781186547524f), _CMP_LT_OS);
  __m512 tmp = _mm512_maskz_mov_ps(mask, x);
  x = _mm512_sub_ps(x, one);
  e = _mm512_mask_sub_ps(e, mask, e, one);
  x = _mm512_add_ps(x, tmp);
  __m512 z = _mm512_mul_ps(x, x);
  __m512 y = _mm512_set1_ps(7.0376836292e-2f);
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(-1.1514610310e-1f));
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(1.1676998740e-1f));
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(-1.2420140846e-1f));
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(1.4249322787e-1f));
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(-1.6668057665e-1f));
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(2.0000714765e-1f));
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(-2.49999940419e-1f));
  y = _mm512_fmadd_ps(y, x, _mm512_set1_ps(3.3333331174e-1f));
  y = _mm512_mul_ps(y, x);
  y = _mm512_mul_ps(y, z);
  tmp = _mm512_mul_ps(e, _mm512_set1_ps(-2.12194440e-4f));
  y = _mm512_add_ps(y, tmp);
  tmp = _mm512_mul_ps(z, _mm512_set1_ps(0.5f));
  y = _mm512_sub_ps(y, tmp);
  tmp = _mm512_mul_ps(e, _mm512_set1_ps(0.693359375f));
  x = _mm512_add_ps(x, y);
  x = _mm512_add_ps(x, tmp);
  return _mm512_mask_blend_ps(invalid, x, _mm512_set1_ps(NAN));
}

static inline __m512 sigmoid512_ps(__m512 x) {
  __m512 e = exp512_ps(_mm512_sub_ps(_mm512_setzero_ps(), x));
  return _mm512_div_ps(_mm512_set1_ps(1.0f), _mm512_add_ps(_mm512_set1_ps(1.0f), e));
}

static inline __m512 tanh512_ps(__m512 x) {
  __m512 e = exp512_ps(_mm512_mul_ps(_mm512_set1_ps(-2.0f), x));
  return _mm512_sub_ps(
      _mm512_div_ps(_mm512_set1_ps(2.0f), _mm512_add_ps(_mm512_set1_ps(1.0f), e)),
      _mm512_set1_ps(1.0f));
}

static inline float hsum512_ps(__m512 v) {
  return _mm512_reduce_add_ps(v);
}

#define NML_POINTWISE_WIDTH 16
#include "pointwise_tail.h"

void nml_avx512_add_ps(float* d, const float* a, const float* b, long long n) {
  long long i = 0;
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(d + i, _mm512_add_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
  NML_BINARY_TAIL(add,+,d,a,b,i,n);
}

void nml_avx512_sub_ps(float* d, const float* a, const float* b, long long n) {
  long long i = 0;
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(d + i, _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
  NML_BINARY_TAIL(sub,-,d,a,b,i,n);
}

void nml_avx512_mul_ps(float* d, const float* a, const float* b, long long n) {
  long long i = 0;
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(d + i, _mm512_mul_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i)));
  NML_BINARY_TAIL(mul,*,d,a,b,i,n);
}

void nml_avx512_scale_ps(float* d, const float* a, float s, long long n) {
  long long i = 0;
  __m512 vs = _mm512_set1_ps(s);
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(d + i, _mm512_mul_ps(_mm512_loadu_ps(a + i), vs));
  NML_SCALE_TAIL(d,a,vs,s,i,n);
}

void nml_avx512_axpy_ps(float* y, const float* x, float a, long long n) {
  long long i = 0;
  __m512 va = _mm512_set1_ps(a);
  for (; i + 16 <= n; i += 16) {
    __m512 vx = _mm512_loadu_ps(x + i), vy = _mm512_loadu_ps(y + i);
    _mm512_storeu_ps(y + i, _mm512_fmadd_ps(vx, va, vy));
  }
  for (; i < n; ++i) y[i] += a * x[i];
}

float nml_avx512_sum_range_ps(const float* p, long long n) {
  long long i = 0;
  __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
  __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
  for (; i + 64 <= n; i += 64) {
    s0 = _mm512_add_ps(s0, _mm512_loadu_ps(p + i));
    s1 = _mm512_add_ps(s1, _mm512_loadu_ps(p + i + 16));
    s2 = _mm512_add_ps(s2, _mm512_loadu_ps(p + i + 32));
    s3 = _mm512_add_ps(s3, _mm512_loadu_ps(p + i + 48));
  }
  s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
  for (; i + 16 <= n; i += 16)
    s0 = _mm512_add_ps(s0, _mm512_loadu_ps(p + i));
  float acc = hsum512_ps(s0);
  for (; i < n; ++i) acc += p[i];
  return acc;
}

float nml_avx512_dot_range_ps(const float* a, const float* b, long long n) {
  long long i = 0;
  __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
  __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
  for (; i + 64 <= n; i += 64) {
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
  }
  s0 = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
  for (; i + 16 <= n; i += 16)
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
  float acc = hsum512_ps(s0);
  for (; i < n; ++i) acc += a[i] * b[i];
  return acc;
}

void nml_avx512_exp_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(d + i, exp512_ps(_mm512_loadu_ps(a + i)));
  for (; i < n; ++i) d[i] = expf(a[i]);
}

void nml_avx512_log_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(d + i, log512_ps(_mm512_loadu_ps(a + i)));
  for (; i < n; ++i) d[i] = logf(a[i]);
}

void nml_avx512_sigmoid_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(d + i, sigmoid512_ps(_mm512_loadu_ps(a + i)));
  for (; i < n; ++i) d[i] = 1.f / (1.f + expf(-a[i]));
}

void nml_avx512_tanh_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(d + i, tanh512_ps(_mm512_loadu_ps(a + i)));
  for (; i < n; ++i) d[i] = tanhf(a[i]);
}

void nml_avx512_relu_ps(float* d, const float* a, long long n) {
  long long i = 0;
  __m512 z = _mm512_setzero_ps();
  for (; i + 16 <= n; i += 16)
    _mm512_storeu_ps(d + i, _mm512_max_ps(_mm512_loadu_ps(a + i), z));
  for (; i < n; ++i) d[i] = fmaxf(a[i], 0.f);
}

#include "bias_rows.h"

void nml_avx512_add_bias_rows_ps(float* y, const float* bias, long long rows, long long cols) {
#if !defined(NML_FREEZE_73)
  if(nml_short_rows(y,bias,rows,cols)) {
    nml_bias_tile(y,bias,rows,cols);
    return;
  }
#if defined(NML_WIDE_ROWS)
  if(cols>4*NML_POINTWISE_WIDTH && cols<=512 && rows<=512 &&
     nml_disjoint_rows(y,bias,rows,cols)) {
    nml_bias_wide(y,bias,rows,cols);
    return;
  }
#endif
#endif
  for (long long r = 0; r < rows; ++r) {
    float* row = y + r * cols;
    long long j = 0;
    for (; j + 16 <= cols; j += 16)
      _mm512_storeu_ps(row + j,
        _mm512_add_ps(_mm512_loadu_ps(row + j), _mm512_loadu_ps(bias + j)));
    for (; j < cols; ++j) row[j] += bias[j];
  }
}

void nml_avx512_add_bias_rows_grad_ps(float* gb, const float* gy, long long rows, long long cols) {
#if !defined(NML_FREEZE_73)
  if(nml_short_rows(gy,gb,rows,cols)) {
    nml_grad_tile(gb,gy,rows,cols);
    return;
  }
#if defined(NML_WIDE_ROWS)
  /* Limit strided column passes to the measured working sets. */
  if(cols>4*NML_POINTWISE_WIDTH && cols<=1024 && rows<=512 &&
     nml_disjoint_rows(gy,gb,rows,cols)) {
    nml_grad_wide(gb,gy,rows,cols);
    return;
  }
#endif
#endif
  for (long long r = 0; r < rows; ++r) {
    const float* row = gy + r * cols;
    long long j = 0;
    for (; j + 16 <= cols; j += 16)
      _mm512_storeu_ps(gb + j,
        _mm512_add_ps(_mm512_loadu_ps(gb + j), _mm512_loadu_ps(row + j)));
    for (; j < cols; ++j) gb[j] += row[j];
  }
}

void nml_avx512_sgd_mom_ps(float* p, const float* g, float* buf, long long n,
                           float lr, float momentum, float wd) {
  long long i = 0;
  const __m512 vlr = _mm512_set1_ps(lr), vmom = _mm512_set1_ps(momentum);
  const __m512 vwd = _mm512_set1_ps(wd);
  for (; i + 16 <= n; i += 16) {
    const __m512 gr = _mm512_loadu_ps(g + i);
    const __m512 par = _mm512_loadu_ps(p + i);
    __m512 bb = _mm512_loadu_ps(buf + i);
    const __m512 gg = _mm512_fmadd_ps(vwd, par, gr);
    bb = _mm512_fmadd_ps(vmom, bb, gg);
    _mm512_storeu_ps(buf + i, bb);
    _mm512_storeu_ps(p + i, _mm512_fnmadd_ps(vlr, bb, par));
  }
  for (; i < n; ++i) {
    const float gg = g[i] + wd * p[i];
    buf[i] = momentum * buf[i] + gg;
    p[i] -= lr * buf[i];
  }
}

void nml_avx512_rmsprop_ps(float* p, const float* g, float* v, long long n,
                           float lr, float alpha, float eps, float wd) {
  long long i = 0;
  const __m512 vlr = _mm512_set1_ps(lr), va = _mm512_set1_ps(alpha);
  const __m512 veps = _mm512_set1_ps(eps), vwd = _mm512_set1_ps(wd);
  const __m512 vna = _mm512_set1_ps(1.0f - alpha);
  for (; i + 16 <= n; i += 16) {
    const __m512 gr = _mm512_loadu_ps(g + i);
    const __m512 par = _mm512_loadu_ps(p + i);
    __m512 vv = _mm512_loadu_ps(v + i);
    const __m512 gg = _mm512_fmadd_ps(vwd, par, gr);
    vv = _mm512_fmadd_ps(va, vv, _mm512_mul_ps(vna, _mm512_mul_ps(gg, gg)));
    _mm512_storeu_ps(v + i, vv);
    const __m512 upd = _mm512_div_ps(gg, _mm512_add_ps(_mm512_sqrt_ps(vv), veps));
    _mm512_storeu_ps(p + i, _mm512_fnmadd_ps(vlr, upd, par));
  }
  for (; i < n; ++i) {
    const float gg = g[i] + wd * p[i];
    v[i] = alpha * v[i] + (1.0f - alpha) * gg * gg;
    p[i] -= lr * gg / (sqrtf(v[i]) + eps);
  }
}

void nml_avx512_adam_ps(float* p, const float* g, float* m, float* v, long long n,
                        float lr, float b1, float b2, float eps,
                        float bc1, float bc2, float wd, int decoupled) {
  long long i = 0;
  const __m512 vlr = _mm512_set1_ps(lr), vlrwd = _mm512_set1_ps(lr * wd);
  const __m512 vb1 = _mm512_set1_ps(b1), vb2 = _mm512_set1_ps(b2);
  const __m512 vnb1 = _mm512_set1_ps(1.0f - b1), vnb2 = _mm512_set1_ps(1.0f - b2);
  const __m512 veps = _mm512_set1_ps(eps);
  const __m512 vbc1 = _mm512_set1_ps(bc1), vbc2 = _mm512_set1_ps(bc2);
  for (; i + 16 <= n; i += 16) {
    __m512 gr = _mm512_loadu_ps(g + i);
    if (!decoupled && wd != 0.0f)
      gr = _mm512_fmadd_ps(_mm512_set1_ps(wd), _mm512_loadu_ps(p + i), gr);
    __m512 mm = _mm512_loadu_ps(m + i);
    __m512 vv = _mm512_loadu_ps(v + i);
    mm = _mm512_fmadd_ps(vb1, mm, _mm512_mul_ps(vnb1, gr));
    vv = _mm512_fmadd_ps(vb2, vv, _mm512_mul_ps(vnb2, _mm512_mul_ps(gr, gr)));
    _mm512_storeu_ps(m + i, mm);
    _mm512_storeu_ps(v + i, vv);
    const __m512 mhat = _mm512_div_ps(mm, vbc1);
    const __m512 vhat = _mm512_div_ps(vv, vbc2);
    const __m512 upd = _mm512_div_ps(mhat, _mm512_add_ps(_mm512_sqrt_ps(vhat), veps));
    __m512 par = _mm512_loadu_ps(p + i);
    if (decoupled) par = _mm512_fnmadd_ps(vlrwd, par, par);
    _mm512_storeu_ps(p + i, _mm512_fnmadd_ps(vlr, upd, par));
  }
  for (; i < n; ++i) {
    const float gr = g[i] + ((!decoupled && wd != 0.0f) ? wd * p[i] : 0.0f);
    const float mm = b1 * m[i] + (1.0f - b1) * gr;
    const float vv = b2 * v[i] + (1.0f - b2) * gr * gr;
    m[i] = mm; v[i] = vv;
    const float upd = (mm / bc1) / (sqrtf(vv / bc2) + eps);
    float par = p[i];
    if (decoupled) par -= lr * wd * par;
    p[i] = par - lr * upd;
  }
}

/* Micro-noyau GEMM 8×8 : conserve le contrat packing MR=NR=8.
 * Accumulators YMM + déroulage k×2 pour mieux saturer les ports FMA. */
void nml_avx512_micro8x8(float* c, long ldc, const float* ap, const float* b,
                         long ldb, long kc) {
  __m256 acc[8];
  for (int r = 0; r < 8; ++r) acc[r] = _mm256_loadu_ps(c + r * ldc);
  long k = 0;
  for (; k + 1 < kc; k += 2) {
#if defined(__GNUC__) || defined(__clang__)
    if (k + 2 < kc) {
      _mm_prefetch((const char*)(b + (k + 2) * ldb), _MM_HINT_T0);
      _mm_prefetch((const char*)(ap + (k + 2) * 8), _MM_HINT_T0);
    }
#endif
    const __m256 vb0 = _mm256_loadu_ps(b + k * ldb);
    const __m256 vb1 = _mm256_loadu_ps(b + (k + 1) * ldb);
    for (int r = 0; r < 8; ++r) {
      acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(ap[k * 8 + r]), vb0, acc[r]);
      acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(ap[(k + 1) * 8 + r]), vb1, acc[r]);
    }
  }
  for (; k < kc; ++k) {
    const __m256 vb = _mm256_loadu_ps(b + k * ldb);
    for (int r = 0; r < 8; ++r)
      acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(ap[k * 8 + r]), vb, acc[r]);
  }
  for (int r = 0; r < 8; ++r) _mm256_storeu_ps(c + r * ldc, acc[r]);
}

/* Two existing packed NR=8 panels, one ZMM accumulator per output row.
 * Full 8x16 only; each coefficient keeps the same ordered FP32 FMA chain
 * as the two 8x8 calls. No padding reads or writes outside the tile.
 * K>=64 selection belongs to the blocked GEMM caller. */
void nml_avx512_micro8x16(float* c, int64_t ldc, const float* ap,
                         const float* b0, const float* b1, int64_t kc) {
  __m512 acc[8];
  for (int r = 0; r < 8; ++r) acc[r] = _mm512_loadu_ps(c + r * ldc);
  for (int64_t k = 0; k < kc; ++k) {
    const __m256 low = _mm256_loadu_ps(b0 + k * 8);
    const __m256 high = _mm256_loadu_ps(b1 + k * 8);
    const __m512 vb = _mm512_insertf32x8(_mm512_castps256_ps512(low), high, 1);
    for (int r = 0; r < 8; ++r)
      acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(ap[k * 8 + r]), vb, acc[r]);
  }
  for (int r = 0; r < 8; ++r) _mm512_storeu_ps(c + r * ldc, acc[r]);
}

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* x86 */
