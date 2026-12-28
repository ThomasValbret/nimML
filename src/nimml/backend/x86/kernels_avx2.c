/* Noyaux AVX2/FMA isolés (audit M9). Compilés seulement sur x86_64/i386.
 * #pragma GCC target confine l'ISA à cette TU — le reste du binaire reste portable. */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("avx2,fma")
#endif

#include <immintrin.h>
#include <math.h>
#include <stdint.h>

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to=function)
#endif

static inline __m256 exp256_ps(__m256 x) {
  const __m256 hi = _mm256_set1_ps(88.3762626647949f);
  const __m256 lo = _mm256_set1_ps(-88.3762626647949f);
  const __m256 L2E= _mm256_set1_ps(1.44269504088896341f);
  const __m256 C1 = _mm256_set1_ps(0.693359375f);
  const __m256 C2 = _mm256_set1_ps(-2.12194440e-4f);
  x = _mm256_min_ps(x, hi); x = _mm256_max_ps(x, lo);
  __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(x, L2E, _mm256_set1_ps(0.5f)));
  x = _mm256_fnmadd_ps(fx, C1, x);
  x = _mm256_fnmadd_ps(fx, C2, x);
  __m256 z = _mm256_mul_ps(x, x);
  __m256 y = _mm256_set1_ps(1.9875691500e-4f);
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
  y = _mm256_fmadd_ps(y, z, x);
  y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
  __m256i e = _mm256_slli_epi32(
      _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(0x7f)), 23);
  return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

static inline __m256 log256_ps(__m256 x) {
  const __m256 one = _mm256_set1_ps(1.0f);
  __m256 invalid = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LE_OS);
  x = _mm256_max_ps(x, _mm256_set1_ps(1.17549435e-38f));
  __m256i emm0 = _mm256_srli_epi32(_mm256_castps_si256(x), 23);
  x = _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(~0x7f800000)));
  x = _mm256_or_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x3f000000)));
  emm0 = _mm256_sub_epi32(emm0, _mm256_set1_epi32(0x7f));
  __m256 e = _mm256_add_ps(_mm256_cvtepi32_ps(emm0), one);
  __m256 mask = _mm256_cmp_ps(x, _mm256_set1_ps(0.707106781186547524f), _CMP_LT_OS);
  __m256 tmp = _mm256_and_ps(x, mask);
  x = _mm256_sub_ps(x, one);
  e = _mm256_sub_ps(e, _mm256_and_ps(one, mask));
  x = _mm256_add_ps(x, tmp);
  __m256 z = _mm256_mul_ps(x, x);
  __m256 y = _mm256_set1_ps(7.0376836292e-2f);
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(-1.1514610310e-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps( 1.1676998740e-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(-1.2420140846e-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps( 1.4249322787e-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(-1.6668057665e-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps( 2.0000714765e-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(-2.49999940419e-1f));
  y = _mm256_fmadd_ps(y, x, _mm256_set1_ps( 3.3333331174e-1f));
  y = _mm256_mul_ps(y, x);
  y = _mm256_mul_ps(y, z);
  tmp = _mm256_mul_ps(e, _mm256_set1_ps(-2.12194440e-4f));
  y = _mm256_add_ps(y, tmp);
  tmp = _mm256_mul_ps(z, _mm256_set1_ps(0.5f));
  y = _mm256_sub_ps(y, tmp);
  tmp = _mm256_mul_ps(e, _mm256_set1_ps(0.693359375f));
  x = _mm256_add_ps(x, y);
  x = _mm256_add_ps(x, tmp);
  return _mm256_or_ps(x, invalid);
}

static inline __m256 sigmoid256_ps(__m256 x) {
  __m256 e = exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), x));
  return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}
static inline __m256 tanh256_ps(__m256 x) {
  __m256 e = exp256_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0f), x));
  return _mm256_sub_ps(
      _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), e)),
      _mm256_set1_ps(1.0f));
}
static inline __m256 relu256_ps(__m256 x) {
  return _mm256_max_ps(x, _mm256_setzero_ps());
}

#define NML_POINTWISE_WIDTH 8
#include "pointwise_tail.h"

void nml_avx2_add_ps(float* d, const float* a, const float* b, long long n) {
  long long i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(d + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
  NML_BINARY_TAIL(add,+,d,a,b,i,n);
}

void nml_avx2_sub_ps(float* d, const float* a, const float* b, long long n) {
  long long i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(d + i, _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
  NML_BINARY_TAIL(sub,-,d,a,b,i,n);
}

void nml_avx2_mul_ps(float* d, const float* a, const float* b, long long n) {
  long long i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(d + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
  NML_BINARY_TAIL(mul,*,d,a,b,i,n);
}

void nml_avx2_scale_ps(float* d, const float* a, float s, long long n) {
  long long i = 0;
  __m256 vs = _mm256_set1_ps(s);
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(d + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), vs));
  NML_SCALE_TAIL(d,a,vs,s,i,n);
}

void nml_avx2_axpy_ps(float* y, const float* x, float a, long long n) {
  long long i = 0;
  __m256 va = _mm256_set1_ps(a);
  for (; i + 8 <= n; i += 8) {
    __m256 vx = _mm256_loadu_ps(x + i), vy = _mm256_loadu_ps(y + i);
    _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vx, va, vy));
  }
  for (; i < n; ++i) y[i] += a * x[i];
}

float nml_avx2_sum_range_ps(const float* p, long long n) {
  long long i = 0;
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
  for (; i + 32 <= n; i += 32) {
    s0 = _mm256_add_ps(s0, _mm256_loadu_ps(p + i));
    s1 = _mm256_add_ps(s1, _mm256_loadu_ps(p + i + 8));
    s2 = _mm256_add_ps(s2, _mm256_loadu_ps(p + i + 16));
    s3 = _mm256_add_ps(s3, _mm256_loadu_ps(p + i + 24));
  }
  s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  float t[8]; _mm256_storeu_ps(t, s0);
  float acc = t[0]+t[1]+t[2]+t[3]+t[4]+t[5]+t[6]+t[7];
  for (; i < n; ++i) acc += p[i];
  return acc;
}

float nml_avx2_dot_range_ps(const float* a, const float* b, long long n) {
  long long i = 0;
  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
  __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
  for (; i + 32 <= n; i += 32) {
    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
    s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
  }
  s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
  float t[8]; _mm256_storeu_ps(t, s0);
  float acc = t[0]+t[1]+t[2]+t[3]+t[4]+t[5]+t[6]+t[7];
  for (; i < n; ++i) acc += a[i] * b[i];
  return acc;
}

void nml_avx2_exp_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(d + i, exp256_ps(_mm256_loadu_ps(a + i)));
  for (; i < n; ++i) d[i] = expf(a[i]);
}

void nml_avx2_log_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(d + i, log256_ps(_mm256_loadu_ps(a + i)));
  for (; i < n; ++i) d[i] = logf(a[i]);
}

void nml_avx2_sigmoid_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(d + i, sigmoid256_ps(_mm256_loadu_ps(a + i)));
  for (; i < n; ++i) d[i] = 1.f / (1.f + expf(-a[i]));
}

void nml_avx2_tanh_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(d + i, tanh256_ps(_mm256_loadu_ps(a + i)));
  for (; i < n; ++i) d[i] = tanhf(a[i]);
}

void nml_avx2_relu_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(d + i, relu256_ps(_mm256_loadu_ps(a + i)));
  for (; i < n; ++i) d[i] = fmaxf(a[i], 0.f);
}

#include "bias_rows.h"

void nml_avx2_add_bias_rows_ps(float* y, const float* bias, long long rows, long long cols) {
#if !defined(NML_FREEZE_73)
  if(nml_short_rows(y,bias,rows,cols)) {
    nml_bias_tile(y,bias,rows,cols);
    return;
  }
#if !defined(NML_FREEZE_74)
  if(cols>4*NML_POINTWISE_WIDTH && cols<=128 && rows<=512 &&
     nml_disjoint_rows(y,bias,rows,cols)) {
    nml_bias_wide(y,bias,rows,cols);
    return;
  }
#endif
#endif
  for (long long r = 0; r < rows; ++r) {
    float* row = y + r * cols;
    long long j = 0;
    for (; j + 8 <= cols; j += 8)
      _mm256_storeu_ps(row + j,
        _mm256_add_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(bias + j)));
    for (; j < cols; ++j) row[j] += bias[j];
  }
}

void nml_avx2_add_bias_rows_grad_ps(float* gb, const float* gy, long long rows, long long cols) {
#if !defined(NML_FREEZE_73)
  if(nml_short_rows(gy,gb,rows,cols)) {
    nml_grad_tile(gb,gy,rows,cols);
    return;
  }
#if !defined(NML_FREEZE_74)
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
    for (; j + 8 <= cols; j += 8)
      _mm256_storeu_ps(gb + j,
        _mm256_add_ps(_mm256_loadu_ps(gb + j), _mm256_loadu_ps(row + j)));
    for (; j < cols; ++j) gb[j] += row[j];
  }
}

void nml_avx2_sgd_mom_ps(float* p, const float* g, float* buf, long long n,
                          float lr, float momentum, float wd) {
  long long i = 0;
  const __m256 vlr = _mm256_set1_ps(lr), vmom = _mm256_set1_ps(momentum);
  const __m256 vwd = _mm256_set1_ps(wd);
  for (; i + 8 <= n; i += 8) {
    const __m256 gr = _mm256_loadu_ps(g + i);
    const __m256 par = _mm256_loadu_ps(p + i);
    __m256 bb = _mm256_loadu_ps(buf + i);
    const __m256 gg = _mm256_fmadd_ps(vwd, par, gr);
    bb = _mm256_fmadd_ps(vmom, bb, gg);
    _mm256_storeu_ps(buf + i, bb);
    _mm256_storeu_ps(p + i, _mm256_fnmadd_ps(vlr, bb, par));
  }
  for (; i < n; ++i) {
    const float gg = g[i] + wd * p[i];
    buf[i] = momentum * buf[i] + gg;
    p[i] -= lr * buf[i];
  }
}

void nml_avx2_rmsprop_ps(float* p, const float* g, float* v, long long n,
                         float lr, float alpha, float eps, float wd) {
  long long i = 0;
  const __m256 vlr = _mm256_set1_ps(lr), va = _mm256_set1_ps(alpha);
  const __m256 veps = _mm256_set1_ps(eps), vwd = _mm256_set1_ps(wd);
  const __m256 vna = _mm256_set1_ps(1.0f - alpha);
  for (; i + 8 <= n; i += 8) {
    const __m256 gr = _mm256_loadu_ps(g + i);
    const __m256 par = _mm256_loadu_ps(p + i);
    __m256 vv = _mm256_loadu_ps(v + i);
    const __m256 gg = _mm256_fmadd_ps(vwd, par, gr);
    vv = _mm256_fmadd_ps(va, vv, _mm256_mul_ps(vna, _mm256_mul_ps(gg, gg)));
    _mm256_storeu_ps(v + i, vv);
    const __m256 upd = _mm256_div_ps(gg, _mm256_add_ps(_mm256_sqrt_ps(vv), veps));
    _mm256_storeu_ps(p + i, _mm256_fnmadd_ps(vlr, upd, par));
  }
  for (; i < n; ++i) {
    const float gg = g[i] + wd * p[i];
    v[i] = alpha * v[i] + (1.0f - alpha) * gg * gg;
    p[i] -= lr * gg / (sqrtf(v[i]) + eps);
  }
}

void nml_avx2_adam_ps(float* p, const float* g, float* m, float* v, long long n,
                      float lr, float b1, float b2, float eps,
                      float bc1, float bc2, float wd, int decoupled) {
  long long i = 0;
  const __m256 vlr = _mm256_set1_ps(lr), vlrwd = _mm256_set1_ps(lr * wd);
  const __m256 vb1 = _mm256_set1_ps(b1), vb2 = _mm256_set1_ps(b2);
  const __m256 vnb1 = _mm256_set1_ps(1.0f - b1), vnb2 = _mm256_set1_ps(1.0f - b2);
  const __m256 veps = _mm256_set1_ps(eps);
  const __m256 vbc1 = _mm256_set1_ps(bc1), vbc2 = _mm256_set1_ps(bc2);
  for (; i + 8 <= n; i += 8) {
    __m256 gr = _mm256_loadu_ps(g + i);
    if (!decoupled && wd != 0.0f)
      gr = _mm256_fmadd_ps(_mm256_set1_ps(wd), _mm256_loadu_ps(p + i), gr);
    __m256 mm = _mm256_loadu_ps(m + i);
    __m256 vv = _mm256_loadu_ps(v + i);
    mm = _mm256_fmadd_ps(vb1, mm, _mm256_mul_ps(vnb1, gr));
    vv = _mm256_fmadd_ps(vb2, vv, _mm256_mul_ps(vnb2, _mm256_mul_ps(gr, gr)));
    _mm256_storeu_ps(m + i, mm);
    _mm256_storeu_ps(v + i, vv);
    const __m256 mhat = _mm256_div_ps(mm, vbc1);
    const __m256 vhat = _mm256_div_ps(vv, vbc2);
    const __m256 upd = _mm256_div_ps(mhat, _mm256_add_ps(_mm256_sqrt_ps(vhat), veps));
    __m256 par = _mm256_loadu_ps(p + i);
    if (decoupled) par = _mm256_fnmadd_ps(vlrwd, par, par);
    _mm256_storeu_ps(p + i, _mm256_fnmadd_ps(vlr, upd, par));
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

void nml_avx2_micro8x8(float* c, long ldc, const float* ap, const float* b,
                       long ldb, long kc) {
  __m256 acc[8];
  for (int r = 0; r < 8; ++r) acc[r] = _mm256_loadu_ps(c + r * ldc);
  for (long k = 0; k < kc; ++k) {
#if defined(__GNUC__) || defined(__clang__)
    if (k + 1 < kc) {
      _mm_prefetch((const char*)(b + (k + 1) * ldb), _MM_HINT_T0);
      _mm_prefetch((const char*)(ap + (k + 1) * 8), _MM_HINT_T0);
    }
#endif
    const __m256 vb = _mm256_loadu_ps(b + k * ldb);
    for (int r = 0; r < 8; ++r)
      acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(ap[k * 8 + r]), vb, acc[r]);
  }
  for (int r = 0; r < 8; ++r) _mm256_storeu_ps(c + r * ldc, acc[r]);
}

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif /* x86 */
