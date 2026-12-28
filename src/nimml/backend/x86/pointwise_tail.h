/* Last 1..7 or 1..15 FP32 elements, inside an ISA-specific translation
 * unit. Full vectors and reduction order are unaffected. The high-level
 * Into operations reject partial overlap. Raw entry points still preserve
 * the old forward loop when a store may feed a later load in this tail. */
#ifndef NML_POINTWISE_TAIL_H
#define NML_POINTWISE_TAIL_H
#include <stdint.h>

static inline int nml_tail_independent(const float *out, const float *src) {
  uintptr_t delta = (uintptr_t)out - (uintptr_t)src;
  /* Unsigned subtraction accepts exact aliases and a destination below
   * the source. Conservatively route every small positive offset through
   * scalar instructions, even if this particular tail is shorter. */
  return delta-1 >= (NML_POINTWISE_WIDTH-1)*sizeof(float);
}

#if NML_POINTWISE_WIDTH == 16
#define NML_TAIL_MASK(rem) __mmask16 m = (__mmask16)((1u << (rem)) - 1u)
#define NML_TAIL_LOAD(p) _mm512_maskz_loadu_ps(m, (p))
#define NML_TAIL_STORE(p,v) _mm512_mask_storeu_ps((p), m, (v))
#define NML_TAIL_OP(op,x,y) _mm512_##op##_ps((x),(y))
/* Inactive lanes must not evaluate 0 * infinity. */
#define NML_TAIL_SCALE(vs,x) _mm512_maskz_mul_ps(m, (vs), (x))
#elif NML_POINTWISE_WIDTH == 8
#define NML_TAIL_MASK(rem) __m256i m = _mm256_cmpgt_epi32( \
  _mm256_set1_epi32((int)(rem)), _mm256_setr_epi32(0,1,2,3,4,5,6,7))
#define NML_TAIL_LOAD(p) _mm256_maskload_ps((p), m)
#define NML_TAIL_STORE(p,v) _mm256_maskstore_ps((p), m, (v))
#define NML_TAIL_OP(op,x,y) _mm256_##op##_ps((x),(y))
#define NML_TAIL_SCALE(vs,x) _mm256_mul_ps(_mm256_and_ps((vs),_mm256_castsi256_ps(m)),(x))
#else
#error "Unsupported SIMD tail width"
#endif

#if defined(NML_SCALAR_TAIL74) || defined(NML_FREEZE_73)
#define NML_BINARY_TAIL(op,symbol,d,a,b,i,n) \
  for (;(i)<(n);++(i)) (d)[i]=(a)[i] symbol (b)[i]
#define NML_SCALE_TAIL(d,a,vs,s,i,n) \
  for (;(i)<(n);++(i)) (d)[i]=(s)*(a)[i]
#else
#define NML_BINARY_TAIL(op,symbol,d,a,b,i,n) do { \
  if ((i)<(n)) { \
    long long rem=(n)-(i); \
    if (nml_tail_independent((d),(a)) && nml_tail_independent((d),(b))) { \
      NML_TAIL_MASK(rem); \
      NML_TAIL_STORE((d)+(i),NML_TAIL_OP(op,NML_TAIL_LOAD((a)+(i)),NML_TAIL_LOAD((b)+(i)))); \
    } else for (;(i)<(n);++(i)) { \
      (d)[i]=_mm_cvtss_f32(_mm_##op##_ss(_mm_set_ss((a)[i]),_mm_set_ss((b)[i]))); \
    } \
  } \
} while (0)

#define NML_SCALE_TAIL(d,a,vs,s,i,n) do { \
  if ((i)<(n)) { \
    long long rem=(n)-(i); \
    if (nml_tail_independent((d),(a))) { \
      NML_TAIL_MASK(rem); \
      NML_TAIL_STORE((d)+(i),NML_TAIL_SCALE(vs,NML_TAIL_LOAD((a)+(i)))); \
    } else for (;(i)<(n);++(i)) (d)[i]=(s)*(a)[i]; \
  } \
} while (0)
#endif
#endif
