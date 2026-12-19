/* INT8 DotProd ARM (ASIMDDP) pour QuantLinear. aarch64 only. */
#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>
#include <stdint.h>

void nml_neon_int8_gemv_f32(float* y, const float* x, const int8_t* w,
                            const float* scales, const float* bias,
                            long long inF, long long outF) {
  for (long long j = 0; j < outF; ++j) {
    const int8_t* wrow = w + j * inF;
    long long i = 0;
    float32x4_t vacc0 = vdupq_n_f32(0.f);
    float32x4_t vacc1 = vdupq_n_f32(0.f);
    for (; i + 8 <= inF; i += 8) {
      int16x8_t wi = vmovl_s8(vld1_s8(wrow + i));
      float32x4_t w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(wi)));
      float32x4_t w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(wi)));
      vacc0 = vfmaq_f32(vacc0, vld1q_f32(x + i), w0);
      vacc1 = vfmaq_f32(vacc1, vld1q_f32(x + i + 4), w1);
    }
    vacc0 = vaddq_f32(vacc0, vacc1);
    float acc = vaddvq_f32(vacc0);
    for (; i < inF; ++i) acc += x[i] * (float)wrow[i];
    y[j] = acc * scales[j] + bias[j];
  }
}

/* Two independent rows, weight widening shared, identical reduction order. */
void nml_neon_int8_pair_f32(float* y0, float* y1, const float* x0, const float* x1,
                            const int8_t* w, const float* scales, const float* bias,
                            long long inF, long long outF) {
  for (long long j = 0; j < outF; ++j) {
    const int8_t* wrow = w + j * inF;
    long long i = 0;
    float32x4_t a0 = vdupq_n_f32(0.f), a1 = a0, b0 = a0, b1 = a0;
    for (; i + 8 <= inF; i += 8) {
      int16x8_t wi = vmovl_s8(vld1_s8(wrow+i));
      float32x4_t w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(wi)));
      float32x4_t w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(wi)));
      a0 = vfmaq_f32(a0,vld1q_f32(x0+i),w0);
      a1 = vfmaq_f32(a1,vld1q_f32(x0+i+4),w1);
      b0 = vfmaq_f32(b0,vld1q_f32(x1+i),w0);
      b1 = vfmaq_f32(b1,vld1q_f32(x1+i+4),w1);
    }
    float a = vaddvq_f32(vaddq_f32(a0,a1));
    float b = vaddvq_f32(vaddq_f32(b0,b1));
    for (; i < inF; ++i) {
      a += x0[i]*(float)wrow[i];
      b += x1[i]*(float)wrow[i];
    }
    y0[j] = a*scales[j]+bias[j];
    y1[j] = b*scales[j]+bias[j];
  }
}

#endif
