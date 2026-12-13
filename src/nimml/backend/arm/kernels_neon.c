/* Noyaux ARM NEON (aarch64). Compilés seulement sur ARM64.
 * Commentaires en français. Repli scalaire hors de cette TU. */
#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>
#include <math.h>
#include <stdint.h>

static inline float32x4_t exp_ps_f32(float32x4_t x) {
  const float32x4_t hi = vdupq_n_f32(88.3762626647949f);
  const float32x4_t lo = vdupq_n_f32(-88.3762626647949f);
  const float32x4_t L2E = vdupq_n_f32(1.44269504088896341f);
  const float32x4_t C1 = vdupq_n_f32(0.693359375f);
  const float32x4_t C2 = vdupq_n_f32(-2.12194440e-4f);
  x = vminq_f32(x, hi);
  x = vmaxq_f32(x, lo);
  float32x4_t fx = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5f), x, L2E));
  x = vfmsq_f32(x, fx, C1);
  x = vfmsq_f32(x, fx, C2);
  float32x4_t z = vmulq_f32(x, x);
  float32x4_t y = vdupq_n_f32(1.9875691500e-4f);
  y = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), y, x);
  y = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), y, x);
  y = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), y, x);
  y = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), y, x);
  y = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), y, x);
  y = vfmaq_f32(x, y, z);
  y = vaddq_f32(y, vdupq_n_f32(1.0f));
  int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(0x7f)), 23);
  return vmulq_f32(y, vreinterpretq_f32_s32(e));
}

void nml_neon_add_ps(float* d, const float* a, const float* b, long long n) {
  long long i = 0;
  for (; i + 4 <= n; i += 4)
    vst1q_f32(d + i, vaddq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
  for (; i < n; ++i) d[i] = a[i] + b[i];
}

void nml_neon_sub_ps(float* d, const float* a, const float* b, long long n) {
  long long i = 0;
  for (; i + 4 <= n; i += 4)
    vst1q_f32(d + i, vsubq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
  for (; i < n; ++i) d[i] = a[i] - b[i];
}

void nml_neon_mul_ps(float* d, const float* a, const float* b, long long n) {
  long long i = 0;
  for (; i + 4 <= n; i += 4)
    vst1q_f32(d + i, vmulq_f32(vld1q_f32(a + i), vld1q_f32(b + i)));
  for (; i < n; ++i) d[i] = a[i] * b[i];
}

void nml_neon_scale_ps(float* d, const float* a, float s, long long n) {
  long long i = 0;
  float32x4_t vs = vdupq_n_f32(s);
  for (; i + 4 <= n; i += 4)
    vst1q_f32(d + i, vmulq_f32(vld1q_f32(a + i), vs));
  for (; i < n; ++i) d[i] = s * a[i];
}

void nml_neon_axpy_ps(float* y, const float* x, float a, long long n) {
  long long i = 0;
  float32x4_t va = vdupq_n_f32(a);
  for (; i + 4 <= n; i += 4) {
    float32x4_t vy = vld1q_f32(y + i);
    vst1q_f32(y + i, vfmaq_f32(vy, vld1q_f32(x + i), va));
  }
  for (; i < n; ++i) y[i] += a * x[i];
}

float nml_neon_sum_range_ps(const float* p, long long n) {
  long long i = 0;
  float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
  for (; i + 8 <= n; i += 8) {
    s0 = vaddq_f32(s0, vld1q_f32(p + i));
    s1 = vaddq_f32(s1, vld1q_f32(p + i + 4));
  }
  s0 = vaddq_f32(s0, s1);
  for (; i + 4 <= n; i += 4) s0 = vaddq_f32(s0, vld1q_f32(p + i));
  float acc = vaddvq_f32(s0);
  for (; i < n; ++i) acc += p[i];
  return acc;
}

float nml_neon_dot_range_ps(const float* a, const float* b, long long n) {
  long long i = 0;
  float32x4_t s0 = vdupq_n_f32(0.f), s1 = vdupq_n_f32(0.f);
  for (; i + 8 <= n; i += 8) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
    s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  s0 = vaddq_f32(s0, s1);
  for (; i + 4 <= n; i += 4)
    s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
  float acc = vaddvq_f32(s0);
  for (; i < n; ++i) acc += a[i] * b[i];
  return acc;
}

void nml_neon_exp_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 4 <= n; i += 4)
    vst1q_f32(d + i, exp_ps_f32(vld1q_f32(a + i)));
  for (; i < n; ++i) d[i] = expf(a[i]);
}

void nml_neon_log_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i < n; ++i) d[i] = logf(a[i]);
}

void nml_neon_sigmoid_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t x = vld1q_f32(a + i);
    float32x4_t e = exp_ps_f32(vnegq_f32(x));
    vst1q_f32(d + i, vdivq_f32(vdupq_n_f32(1.f), vaddq_f32(vdupq_n_f32(1.f), e)));
  }
  for (; i < n; ++i) d[i] = 1.f / (1.f + expf(-a[i]));
}

void nml_neon_tanh_ps(float* d, const float* a, long long n) {
  long long i = 0;
  for (; i + 4 <= n; i += 4) {
    float32x4_t x = vld1q_f32(a + i);
    float32x4_t e = exp_ps_f32(vmulq_n_f32(x, -2.f));
    float32x4_t t = vdivq_f32(vdupq_n_f32(2.f), vaddq_f32(vdupq_n_f32(1.f), e));
    vst1q_f32(d + i, vsubq_f32(t, vdupq_n_f32(1.f)));
  }
  for (; i < n; ++i) d[i] = tanhf(a[i]);
}

void nml_neon_relu_ps(float* d, const float* a, long long n) {
  long long i = 0;
  float32x4_t z = vdupq_n_f32(0.f);
  for (; i + 4 <= n; i += 4)
    vst1q_f32(d + i, vmaxq_f32(vld1q_f32(a + i), z));
  for (; i < n; ++i) d[i] = fmaxf(a[i], 0.f);
}

void nml_neon_add_bias_rows_ps(float* y, const float* bias, long long rows, long long cols) {
  for (long long r = 0; r < rows; ++r) {
    float* row = y + r * cols;
    long long j = 0;
    for (; j + 4 <= cols; j += 4)
      vst1q_f32(row + j, vaddq_f32(vld1q_f32(row + j), vld1q_f32(bias + j)));
    for (; j < cols; ++j) row[j] += bias[j];
  }
}

void nml_neon_add_bias_rows_grad_ps(float* gb, const float* gy, long long rows, long long cols) {
  for (long long r = 0; r < rows; ++r) {
    const float* row = gy + r * cols;
    long long j = 0;
    for (; j + 4 <= cols; j += 4)
      vst1q_f32(gb + j, vaddq_f32(vld1q_f32(gb + j), vld1q_f32(row + j)));
    for (; j < cols; ++j) gb[j] += row[j];
  }
}

void nml_neon_sgd_mom_ps(float* p, const float* g, float* buf, long long n,
                         float lr, float momentum, float wd) {
  long long i = 0;
  float32x4_t vlr = vdupq_n_f32(lr), vmom = vdupq_n_f32(momentum), vwd = vdupq_n_f32(wd);
  for (; i + 4 <= n; i += 4) {
    float32x4_t gr = vld1q_f32(g + i);
    float32x4_t par = vld1q_f32(p + i);
    float32x4_t bb = vld1q_f32(buf + i);
    float32x4_t gg = vfmaq_f32(gr, vwd, par);
    bb = vfmaq_f32(gg, vmom, bb);
    vst1q_f32(buf + i, bb);
    vst1q_f32(p + i, vfmsq_f32(par, vlr, bb));
  }
  for (; i < n; ++i) {
    float gg = g[i] + wd * p[i];
    buf[i] = momentum * buf[i] + gg;
    p[i] -= lr * buf[i];
  }
}

void nml_neon_rmsprop_ps(float* p, const float* g, float* v, long long n,
                         float lr, float alpha, float eps, float wd) {
  for (long long i = 0; i < n; ++i) {
    float gg = g[i] + wd * p[i];
    v[i] = alpha * v[i] + (1.0f - alpha) * gg * gg;
    p[i] -= lr * gg / (sqrtf(v[i]) + eps);
  }
}

void nml_neon_adam_ps(float* p, const float* g, float* m, float* v, long long n,
                      float lr, float b1, float b2, float eps,
                      float bc1, float bc2, float wd, int decoupled) {
  for (long long i = 0; i < n; ++i) {
    float gr = g[i] + ((!decoupled && wd != 0.0f) ? wd * p[i] : 0.0f);
    float mm = b1 * m[i] + (1.0f - b1) * gr;
    float vv = b2 * v[i] + (1.0f - b2) * gr * gr;
    m[i] = mm; v[i] = vv;
    float upd = (mm / bc1) / (sqrtf(vv / bc2) + eps);
    float par = p[i];
    if (decoupled) par -= lr * wd * par;
    p[i] = par - lr * upd;
  }
}

/* Micro 8×8 : 2× float32x4 par ligne C (NR=8). */
void nml_neon_micro8x8(float* c, long ldc, const float* ap, const float* b,
                       long ldb, long kc) {
  float32x4_t accL[8], accR[8];
  for (int r = 0; r < 8; ++r) {
    accL[r] = vld1q_f32(c + r * ldc);
    accR[r] = vld1q_f32(c + r * ldc + 4);
  }
  for (long k = 0; k < kc; ++k) {
    float32x4_t bL = vld1q_f32(b + k * ldb);
    float32x4_t bR = vld1q_f32(b + k * ldb + 4);
    for (int r = 0; r < 8; ++r) {
      float32x4_t av = vdupq_n_f32(ap[k * 8 + r]);
      accL[r] = vfmaq_f32(accL[r], av, bL);
      accR[r] = vfmaq_f32(accR[r], av, bR);
    }
  }
  for (int r = 0; r < 8; ++r) {
    vst1q_f32(c + r * ldc, accL[r]);
    vst1q_f32(c + r * ldc + 4, accR[r]);
  }
}

#endif /* aarch64 */
