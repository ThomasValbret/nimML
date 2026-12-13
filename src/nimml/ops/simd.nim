## Micro-noyaux SIMD via {.emit.} AVX2/FMA + fallback scalaire.
## Include immintrin dans chaque emit pour rester correct après inline inter-modules.
import ../core/alloc

{.emit: """
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
#include <math.h>

#if defined(__AVX2__) && defined(__FMA__)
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

/* Cephes log on mantissa in [0.5,1). IEEE unbiased exp must be converted to
   frexp convention (+1) after forcing the exponent field to 126; missing that
   shift yields a systematic −ln2 error (the old “~1.6 on ln2” failure mode). */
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
#endif

static inline float nml_sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
static inline float nml_reluf(float x) { return fmaxf(x, 0.f); }
""".}

type P = ptr UncheckedArray[Scalar]

const EmitInc = """
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif
"""

# Avoid depending on cross-TU inlines of AVX helpers: keep kernels OUT OF LINE
# so they compile in simd.c (where Cephes helpers + immintrin live). Call cost
# is negligible vs ML vector lengths; GEMM micro8x8 stays local-inline in gemm.nim.

proc addPS*(d, a, b: P, n: int) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* pa=(const float*)`a`; const float* pb=(const float*)`b`;
    float* pd=(float*)`d`; long long N=(long long)`n`, i=0;
    #if defined(__AVX2__) && defined(__FMA__)
    for(; i+8<=N; i+=8)
      _mm256_storeu_ps(pd+i, _mm256_add_ps(_mm256_loadu_ps(pa+i), _mm256_loadu_ps(pb+i)));
    #endif
    for(; i<N; ++i) pd[i]=pa[i]+pb[i];
  }""".}

proc subPS*(d, a, b: P, n: int) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* pa=(const float*)`a`; const float* pb=(const float*)`b`;
    float* pd=(float*)`d`; long long N=(long long)`n`, i=0;
    #if defined(__AVX2__) && defined(__FMA__)
    for(; i+8<=N; i+=8)
      _mm256_storeu_ps(pd+i, _mm256_sub_ps(_mm256_loadu_ps(pa+i), _mm256_loadu_ps(pb+i)));
    #endif
    for(; i<N; ++i) pd[i]=pa[i]-pb[i];
  }""".}

proc mulPS*(d, a, b: P, n: int) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* pa=(const float*)`a`; const float* pb=(const float*)`b`;
    float* pd=(float*)`d`; long long N=(long long)`n`, i=0;
    #if defined(__AVX2__) && defined(__FMA__)
    for(; i+8<=N; i+=8)
      _mm256_storeu_ps(pd+i, _mm256_mul_ps(_mm256_loadu_ps(pa+i), _mm256_loadu_ps(pb+i)));
    #endif
    for(; i<N; ++i) pd[i]=pa[i]*pb[i];
  }""".}

proc scalePS*(d, a: P, s: Scalar, n: int) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* pa=(const float*)`a`; float* pd=(float*)`d`;
    long long N=(long long)`n`, i=0; float S=(float)`s`;
    #if defined(__AVX2__) && defined(__FMA__)
    __m256 vs=_mm256_set1_ps(S);
    for(; i+8<=N; i+=8)
      _mm256_storeu_ps(pd+i, _mm256_mul_ps(_mm256_loadu_ps(pa+i), vs));
    #endif
    for(; i<N; ++i) pd[i]=S*pa[i];
  }""".}

proc axpyPS*(y, x: P, a: Scalar, n: int) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* px=(const float*)`x`; float* py=(float*)`y`;
    long long N=(long long)`n`, i=0; float A=(float)`a`;
    #if defined(__AVX2__) && defined(__FMA__)
    __m256 va=_mm256_set1_ps(A);
    for(; i+8<=N; i+=8) {
      __m256 vx=_mm256_loadu_ps(px+i), vy=_mm256_loadu_ps(py+i);
      _mm256_storeu_ps(py+i, _mm256_fmadd_ps(vx, va, vy));
    }
    #endif
    for(; i<N; ++i) py[i]+=A*px[i];
  }""".}

proc sumRangePS*(p: P, n: int): Scalar =
  var res: Scalar
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* p=(const float*)`p`; long long N=(long long)`n`, i=0;
    #if defined(__AVX2__) && defined(__FMA__)
    __m256 s0=_mm256_setzero_ps(), s1=_mm256_setzero_ps();
    __m256 s2=_mm256_setzero_ps(), s3=_mm256_setzero_ps();
    for(; i+32<=N; i+=32) {
      s0=_mm256_add_ps(s0,_mm256_loadu_ps(p+i));
      s1=_mm256_add_ps(s1,_mm256_loadu_ps(p+i+8));
      s2=_mm256_add_ps(s2,_mm256_loadu_ps(p+i+16));
      s3=_mm256_add_ps(s3,_mm256_loadu_ps(p+i+24));
    }
    s0=_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3));
    float t[8]; _mm256_storeu_ps(t,s0);
    float acc=t[0]+t[1]+t[2]+t[3]+t[4]+t[5]+t[6]+t[7];
    #else
    float acc=0.f;
    #endif
    for(; i<N; ++i) acc+=p[i];
    `res`=acc;
  }""".}
  res

proc dotRangePS*(a, b: P, n: int): Scalar =
  var res: Scalar
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* pa=(const float*)`a`; const float* pb=(const float*)`b`;
    long long N=(long long)`n`, i=0;
    #if defined(__AVX2__) && defined(__FMA__)
    __m256 s0=_mm256_setzero_ps(), s1=_mm256_setzero_ps();
    __m256 s2=_mm256_setzero_ps(), s3=_mm256_setzero_ps();
    for(; i+32<=N; i+=32) {
      s0=_mm256_fmadd_ps(_mm256_loadu_ps(pa+i),   _mm256_loadu_ps(pb+i),   s0);
      s1=_mm256_fmadd_ps(_mm256_loadu_ps(pa+i+8), _mm256_loadu_ps(pb+i+8), s1);
      s2=_mm256_fmadd_ps(_mm256_loadu_ps(pa+i+16),_mm256_loadu_ps(pb+i+16),s2);
      s3=_mm256_fmadd_ps(_mm256_loadu_ps(pa+i+24),_mm256_loadu_ps(pb+i+24),s3);
    }
    s0=_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3));
    float t[8]; _mm256_storeu_ps(t,s0);
    float acc=t[0]+t[1]+t[2]+t[3]+t[4]+t[5]+t[6]+t[7];
    #else
    float acc=0.f;
    #endif
    for(; i<N; ++i) acc+=pa[i]*pb[i];
    `res`=acc;
  }""".}
  res

proc dotPS*(a, b: P, n: int): Scalar = dotRangePS(a, b, n)

proc expPS*(d, a: P, n: int) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* pa=(const float*)`a`; float* pd=(float*)`d`;
    long long N=(long long)`n`, i=0;
    #if defined(__AVX2__) && defined(__FMA__)
    for(; i+8<=N; i+=8)
      _mm256_storeu_ps(pd+i, exp256_ps(_mm256_loadu_ps(pa+i)));
    #endif
    for(; i<N; ++i) pd[i]=expf(pa[i]);
  }""".}

proc logPS*(d, a: P, n: int) =
  ## AVX2 Cephes log when available; scalar libm fallback (and for tails).
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* pa=(const float*)`a`; float* pd=(float*)`d`;
    long long N=(long long)`n`, i=0;
    #if defined(__AVX2__) && defined(__FMA__)
    for(; i+8<=N; i+=8)
      _mm256_storeu_ps(pd+i, log256_ps(_mm256_loadu_ps(pa+i)));
    #endif
    for(; i<N; ++i) pd[i]=logf(pa[i]);
  }""".}

proc sigmoidPS*(d, a: P, n: int) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* pa=(const float*)`a`; float* pd=(float*)`d`;
    long long N=(long long)`n`, i=0;
    #if defined(__AVX2__) && defined(__FMA__)
    for(; i+8<=N; i+=8)
      _mm256_storeu_ps(pd+i, sigmoid256_ps(_mm256_loadu_ps(pa+i)));
    #endif
    for(; i<N; ++i) pd[i]=nml_sigmoidf(pa[i]);
  }""".}

proc tanhPS*(d, a: P, n: int) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* pa=(const float*)`a`; float* pd=(float*)`d`;
    long long N=(long long)`n`, i=0;
    #if defined(__AVX2__) && defined(__FMA__)
    for(; i+8<=N; i+=8)
      _mm256_storeu_ps(pd+i, tanh256_ps(_mm256_loadu_ps(pa+i)));
    #endif
    for(; i<N; ++i) pd[i]=tanhf(pa[i]);
  }""".}

proc reluPS*(d, a: P, n: int) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    const float* pa=(const float*)`a`; float* pd=(float*)`d`;
    long long N=(long long)`n`, i=0;
    #if defined(__AVX2__) && defined(__FMA__)
    for(; i+8<=N; i+=8)
      _mm256_storeu_ps(pd+i, relu256_ps(_mm256_loadu_ps(pa+i)));
    #endif
    for(; i<N; ++i) pd[i]=nml_reluf(pa[i]);
  }""".}

proc addBiasRowsPS*(y, bias: P, rows, cols: int) =
  ## y[r*cols + j] += bias[j] for r in 0..<rows (SIMD).
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    float* py=(float*)`y`; const float* pb=(const float*)`bias`;
    long long R=(long long)`rows`, C=(long long)`cols`;
    for (long long r=0; r<R; ++r) {
      float* row = py + r*C;
      long long j=0;
      #if defined(__AVX2__) && defined(__FMA__)
      for (; j+8<=C; j+=8)
        _mm256_storeu_ps(row+j,
          _mm256_add_ps(_mm256_loadu_ps(row+j), _mm256_loadu_ps(pb+j)));
      #endif
      for (; j<C; ++j) row[j] += pb[j];
    }
  }""".}

proc addBiasRowsGradPS*(gb, gy: P, rows, cols: int) =
  ## gb[j] += sum_r gy[r*cols + j]
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    float* pgb=(float*)`gb`; const float* pgy=(const float*)`gy`;
    long long R=(long long)`rows`, C=(long long)`cols`;
    for (long long r=0; r<R; ++r) {
      const float* row = pgy + r*C;
      long long j=0;
      #if defined(__AVX2__) && defined(__FMA__)
      for (; j+8<=C; j+=8)
        _mm256_storeu_ps(pgb+j,
          _mm256_add_ps(_mm256_loadu_ps(pgb+j), _mm256_loadu_ps(row+j)));
      #endif
      for (; j<C; ++j) pgb[j] += row[j];
    }
  }""".}


# ---------- SGD + momentum ----------
proc sgdMomPS*(p, g, buf: ptr UncheckedArray[Scalar], n: int,
               lr, momentum, wd: Scalar) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    float* pp=(float*)`p`; const float* gp=(const float*)`g`;
    float* bp=(float*)`buf`; long long N=(long long)`n`, i=0;
    const float LR=(float)`lr`, MOM=(float)`momentum`, WD=(float)`wd`;
    #if defined(__AVX2__) && defined(__FMA__)
    {
      const __m256 vlr=_mm256_set1_ps(LR), vmom=_mm256_set1_ps(MOM);
      const __m256 vwd=_mm256_set1_ps(WD);
      for(; i+8<=N; i+=8){
        const __m256 gr=_mm256_loadu_ps(gp+i);
        const __m256 par=_mm256_loadu_ps(pp+i);
        __m256 bb=_mm256_loadu_ps(bp+i);
        const __m256 gg=_mm256_fmadd_ps(vwd, par, gr);
        bb=_mm256_fmadd_ps(vmom, bb, gg);
        _mm256_storeu_ps(bp+i, bb);
        _mm256_storeu_ps(pp+i, _mm256_fnmadd_ps(vlr, bb, par));
      }
    }
    #endif
    for(; i<N; ++i){
      const float gg = gp[i] + WD*pp[i];
      bp[i] = MOM*bp[i] + gg;
      pp[i] -= LR*bp[i];
    }
  }""".}

proc rmspropPS*(p, g, v: ptr UncheckedArray[Scalar], n: int,
                lr, alpha, eps, wd: Scalar) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    float* pp=(float*)`p`; const float* gp=(const float*)`g`;
    float* vp=(float*)`v`; long long N=(long long)`n`, i=0;
    const float LR=(float)`lr`, A=(float)`alpha`, EPS=(float)`eps`, WD=(float)`wd`;
    #if defined(__AVX2__) && defined(__FMA__)
    {
      const __m256 vlr=_mm256_set1_ps(LR), va=_mm256_set1_ps(A);
      const __m256 veps=_mm256_set1_ps(EPS), vwd=_mm256_set1_ps(WD);
      const __m256 vna=_mm256_set1_ps(1.0f-A);
      for(; i+8<=N; i+=8){
        const __m256 gr=_mm256_loadu_ps(gp+i);
        const __m256 par=_mm256_loadu_ps(pp+i);
        __m256 vv=_mm256_loadu_ps(vp+i);
        const __m256 gg=_mm256_fmadd_ps(vwd, par, gr);
        vv=_mm256_fmadd_ps(va, vv, _mm256_mul_ps(vna, _mm256_mul_ps(gg, gg)));
        _mm256_storeu_ps(vp+i, vv);
        const __m256 upd=_mm256_div_ps(gg, _mm256_add_ps(_mm256_sqrt_ps(vv), veps));
        _mm256_storeu_ps(pp+i, _mm256_fnmadd_ps(vlr, upd, par));
      }
    }
    #endif
    for(; i<N; ++i){
      const float gg = gp[i] + WD*pp[i];
      vp[i] = A*vp[i] + (1.0f-A)*gg*gg;
      pp[i] -= LR*gg/(sqrtf(vp[i]) + EPS);
    }
  }""".}

proc adamPS*(p, g, m, v: ptr UncheckedArray[Scalar], n: int,
             lr, b1, b2, eps, bc1, bc2, wd: Scalar,
             decoupled: bool) =
  {.emit: """{
    #if defined(__AVX2__) && defined(__FMA__)
    #include <immintrin.h>
    #endif
    float* pp=(float*)`p`; const float* gp=(const float*)`g`;
    float* mp=(float*)`m`; float* vp=(float*)`v`;
    long long N=(long long)`n`, i=0;
    const float LR=(float)`lr`, B1=(float)`b1`, B2=(float)`b2`;
    const float EPS=(float)`eps`, BC1=(float)`bc1`, BC2=(float)`bc2`;
    const float WD=(float)`wd`; const int DEC=(int)`decoupled`;
    #if defined(__AVX2__) && defined(__FMA__)
    {
      const __m256 vlr=_mm256_set1_ps(LR), vlrwd=_mm256_set1_ps(LR*WD);
      const __m256 vb1=_mm256_set1_ps(B1), vb2=_mm256_set1_ps(B2);
      const __m256 vnb1=_mm256_set1_ps(1.0f-B1), vnb2=_mm256_set1_ps(1.0f-B2);
      const __m256 veps=_mm256_set1_ps(EPS);
      const __m256 vbc1=_mm256_set1_ps(BC1), vbc2=_mm256_set1_ps(BC2);
      for(; i+8<=N; i+=8){
        __m256 gr=_mm256_loadu_ps(gp+i);
         if(!DEC && WD != 0.0f) gr=_mm256_fmadd_ps(_mm256_set1_ps(WD),_mm256_loadu_ps(pp+i),gr);
        __m256 mm=_mm256_loadu_ps(mp+i);
        __m256 vv=_mm256_loadu_ps(vp+i);
        mm=_mm256_fmadd_ps(vb1, mm, _mm256_mul_ps(vnb1, gr));
        vv=_mm256_fmadd_ps(vb2, vv, _mm256_mul_ps(vnb2, _mm256_mul_ps(gr, gr)));
        _mm256_storeu_ps(mp+i, mm);
        _mm256_storeu_ps(vp+i, vv);
        const __m256 mhat=_mm256_div_ps(mm, vbc1);
        const __m256 vhat=_mm256_div_ps(vv, vbc2);
        const __m256 upd =_mm256_div_ps(mhat, _mm256_add_ps(_mm256_sqrt_ps(vhat), veps));
        __m256 par=_mm256_loadu_ps(pp+i);
        if(DEC) par=_mm256_fnmadd_ps(vlrwd, par, par);
        _mm256_storeu_ps(pp+i, _mm256_fnmadd_ps(vlr, upd, par));
      }
    }
    #endif
    for(; i<N; ++i){
      const float gr=gp[i]+((!DEC && WD != 0.0f) ? WD*pp[i] : 0.0f);
      const float mm=B1*mp[i] + (1.0f-B1)*gr;
      const float vv=B2*vp[i] + (1.0f-B2)*gr*gr;
      mp[i]=mm; vp[i]=vv;
      const float upd=(mm/BC1)/(sqrtf(vv/BC2)+EPS);
      float par=pp[i];
      if(DEC) par -= LR*WD*par;
      pp[i] = par - LR*upd;
    }
  }""".}
