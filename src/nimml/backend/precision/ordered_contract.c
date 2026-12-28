/*
 * Ordered compensated contraction microkernels. One lane = one output cell;
 * K order never changes. Separate multiply, no contraction/reassociation.
 * A lane with nonfinite final state is deliberately NOT written: the Nim
 * scalar oracle replays that lane with its exact IEEE/scaling semantics.
 * All memory accesses are supplied by validated tensor views; no loads beyond
 * the row, no speculative reads or heap scratch.
 */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>

#if defined(__FAST_MATH__)
#error "ordered contraction requires strict FP arithmetic"
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif

#define CAT2_(a,b) a##b
#define CAT2(a,b) CAT2_(a,b)

/* A lane-fill loop can turn into a chain of inserts or masked broadcasts
 * in every iteration of K. Request a single splat in the operand dtype.
 * The caller still owns the scalar load, including its stride and offset. */
#if defined(__x86_64__)
#include <immintrin.h>
#define SPLAT_f4(x)   _mm_set1_ps(x)
#define SPLAT_f8(x)   _mm256_set1_ps(x)
#define SPLAT_sf8(x)  _mm256_set1_ps(x)
#define SPLAT_sf16(x) _mm512_set1_ps(x)
#define SPLAT_d4(x)   _mm256_set1_pd(x)
#define SPLAT_d8(x)   _mm512_set1_pd(x)
#elif defined(__aarch64__)
#include <arm_neon.h>
#define SPLAT_f2(x)  vdup_n_f32(x)
#define SPLAT_sf4(x) vdupq_n_f32(x)
#define SPLAT_d2(x)  vdupq_n_f64(x)
#endif
#if defined(NML_FREEZE_72) || defined(NML_OLD_SPLAT)
#define BROADCAST(F,L,v,x) do { for(int l=0;l<L;l++) (v)[l]=(x); } while(0)
#else
#define BROADCAST(F,L,v,x) ((v)=CAT2(SPLAT_,F)(x))
#endif

#define SELECT(V,U,mask,a,b) ((V)(((U)(a)&(mask))|((U)(b)&~(mask))))
#define ORDER_PORTABLE(V,U,hi,lo,a,b) do { \
    U absmask = (U){0}; \
    absmask = ~absmask >> 1; \
    V as = (V)((U)(a)&absmask), ax = (V)((U)(b)&absmask); \
    U mask = (U)(as >= ax); \
    (hi) = SELECT(V,U,mask,a,b); (lo) = SELECT(V,U,mask,b,a); \
} while (0)

/* Register-only magnitude ordering for Neumaier's correction. The sum,
 * residual and K traversal stay in the same order. No memory operand,
 * clobber or compiler barrier between independent accumulators. */
#if defined(NML_FREEZE_72) || defined(NML_OLD_ORDER)
#define ORDER_PAIR ORDER_PORTABLE
#else
#define ORDER_PAIR(V,U,hi,lo,a,b) CAT2(ORDER_,V)(V,U,hi,lo,a,b)
#if defined(__x86_64__)
#define ORDER_sf8 ORDER_PORTABLE
#define ORDER_d4 ORDER_PORTABLE
/* AVX-512DQ is checked together with OS ZMM state. 7 selects the operand
 * of greater magnitude WITH its sign. XOR3 (truth table 0x96) recovers
 * the other operand exactly. Opposite-sign ties cancel exactly in either
 * order. A nonfinite operand poisons t and still triggers scalar replay.
 * Early clobber protects both inputs until the second instruction. */
#define ORDER_512(suffix,hi,lo,a,b) do { \
    (lo)=(a); \
    __asm__("vrange" suffix " {$7, %2, %1, %0|%0, %1, %2, 7}\n\t" \
            "vpternlogd {$0x96, %2, %0, %1|%1, %0, %2, 0x96}" \
            : "=&v"(hi), "+v"(lo) : "v"(b)); \
} while (0)
#define ORDER_sf16(V,U,hi,lo,a,b) ORDER_512("ps",hi,lo,a,b)
#define ORDER_d8(V,U,hi,lo,a,b)   ORDER_512("pd",hi,lo,a,b)
#elif defined(__aarch64__)
/* FACGE compares absolute values directly. Select the original bits,
 * including the sign of zero, and recover the complement by XOR. */
#define ORDER_ARM(shape,hi,lo,a,b) \
    __asm__("facge %0." shape ", %2." shape ", %3." shape "\n\t" \
            "eor %1.16b, %2.16b, %3.16b\n\t" \
            "bsl %0.16b, %2.16b, %3.16b\n\t" \
            "eor %1.16b, %1.16b, %0.16b" \
            : "=&w"(hi), "=&w"(lo) : "w"(a), "w"(b))
#define ORDER_sf4(V,U,hi,lo,a,b) ORDER_ARM("4s",hi,lo,a,b)
#define ORDER_d2(V,U,hi,lo,a,b)  ORDER_ARM("2d",hi,lo,a,b)
#endif
#endif

#define STEP(V,U,sum,corr,x) do { \
    V t = (sum) + (x), hi, lo; \
    ORDER_PAIR(V,U,hi,lo,sum,x); \
    (corr) += (hi-t)+lo; \
    (sum) = t; \
} while (0)

/* Test the actual storage vector, AFTER narrowing a widened FP32 dot.
 * The full-store path requires a contiguous, complete, all-finite group.
 * A strided view or even one failed lane keeps the original lane stores. */
#if defined(__x86_64__)
/* FPCLASS 0x99 = quiet/signalling NaN or either infinity. */
#define FINITE_sf16(y) (_mm512_fpclass_ps_mask(y,0x99)==0)
#define FINITE_d8(y) (_mm512_fpclass_pd_mask(y,0x99)==0)
#define FINITE_f8(y) (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps( \
    _mm256_set1_ps(-0.0f),y),_mm256_set1_ps(INFINITY),_CMP_LT_OQ))==255)
#define FINITE_sf8 FINITE_f8
#define FINITE_f4(y) (_mm_movemask_ps(_mm_cmp_ps(_mm_andnot_ps( \
    _mm_set1_ps(-0.0f),y),_mm_set1_ps(INFINITY),_CMP_LT_OQ))==15)
#define FINITE_d4(y) (_mm256_movemask_pd(_mm256_cmp_pd(_mm256_andnot_pd( \
    _mm256_set1_pd(-0.0),y),_mm256_set1_pd(INFINITY),_CMP_LT_OQ))==15)
#elif defined(__aarch64__)
#define FINITE_d2(y) (vminvq_u32(vreinterpretq_u32_u64(vcltq_f64( \
    vabsq_f64(y),vdupq_n_f64(INFINITY))))!=0)
#define FINITE_sf4(y) (vminvq_u32(vcltq_f32(vabsq_f32(y),vdupq_n_f32(INFINITY)))!=0)
#define FINITE_f2(y) (vminv_u32(vclt_f32(vabs_f32(y),vdup_n_f32(INFINITY)))!=0)
#endif
#define ROUND_plain(F,v) (v)
#define ROUND_f32(F,v) __builtin_convertvector(v,F)
#define ROUND_f64(F,v) (v)
#if defined(NML_FREEZE_72) || defined(NML_OLD_STORE)
#define STORE_GROUP(T,F,L,ptr,stride,base,v,mode) do { \
    for(int l=0;l<L;l++){ \
        T rounded=(T)(v)[l]; \
        if(isfinite(rounded)){(ptr)[l*(stride)]=rounded; mask|=UINT64_C(1)<<((base)+l);} \
    } \
} while(0)
#else
#define STORE_GROUP(T,F,L,ptr,stride,base,v,mode) do { \
    F rounded=CAT2(ROUND_,mode)(F,v); \
    if((stride)==1 && CAT2(FINITE_,F)(rounded)){ \
        memcpy((ptr),&rounded,sizeof(rounded)); \
        mask|=((UINT64_C(1)<<(L))-1)<<(base); \
    }else for(int l=0;l<L;l++) if(isfinite(rounded[l])){ \
        (ptr)[l*(stride)]=rounded[l]; mask|=UINT64_C(1)<<((base)+l); \
    } \
} while(0)
#endif

/* Convert from F32 only after the F32 multiply for round32. For round64,
 * widen both operands before multiplication. Neither path uses FMA. */
#define PRODUCT_f64(V,F,va,vb) ((va)*(vb))
#define PRODUCT_f32(V,F,va,vb) __builtin_convertvector((va)*(vb),V)
#define PRODUCT_wide(V,F,va,vb) (__builtin_convertvector((va),V)*__builtin_convertvector((vb),V))
#define KERNEL(ATTR, NAME, T, V, U, F, L, MODE) \
ATTR uint32_t NAME(double *out, const T *broadcast, const T *lanes, \
        int64_t k, int64_t bs, int64_t ks, int64_t ls, int64_t os, int add) { \
    V sum = {0}, corr = {0}; \
    if (add) { \
        V init; \
        for (int l=0;l<L;l++) init[l] = out[l*os]; \
        STEP(V,U,sum,corr,init); \
    } \
    for (int64_t p=0;p<k;p++) { \
        F va, vb; \
        T scalar = broadcast[p*bs]; \
        BROADCAST(F,L,va,scalar); \
        if (ls==1) memcpy(&vb,lanes+p*ks,sizeof(vb)); \
        else for (int l=0;l<L;l++) vb[l] = lanes[p*ks+l*ls]; \
        V product = CAT2(PRODUCT_,MODE)(V,F,va,vb); \
        STEP(V,U,sum,corr,product); \
    } \
    V result = sum+corr; \
    uint32_t mask = 0; \
    STORE_GROUP(double,V,L,out,os,0,result,plain); \
    return mask; \
}

#define FAMILY(ATTR,PREFIX,V,U,F,L) \
KERNEL(ATTR,CAT2(PREFIX,_f64),double,V,U,V,L,f64) \
KERNEL(ATTR,CAT2(PREFIX,_f32),float,V,U,F,L,f32) \
KERNEL(ATTR,CAT2(PREFIX,_wide),float,V,U,F,L,wide)

#if defined(__x86_64__)
typedef double d4 __attribute__((vector_size(32)));
typedef uint64_t u4 __attribute__((vector_size(32)));
typedef float f4 __attribute__((vector_size(16)));
typedef double d8 __attribute__((vector_size(64)));
typedef uint64_t u8 __attribute__((vector_size(64)));
typedef float f8 __attribute__((vector_size(32)));
FAMILY(__attribute__((target("avx2"))),nml_ordered_avx2,d4,u4,f4,4)
FAMILY(__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl"))),nml_ordered_avx512,d8,u8,f8,8)
#elif defined(__aarch64__)
typedef double d2 __attribute__((vector_size(16)));
typedef uint64_t u2 __attribute__((vector_size(16)));
typedef float f2 __attribute__((vector_size(8)));
FAMILY(,nml_ordered_neon,d2,u2,f2,2)
#endif

/* Homogeneous FP32/FP64: reuse each loaded lane vector for four complete
 * independent cells in the other dimension. Keep each K stream ordered;
 * no packing, horizontal sum, heap scratch, or speculative tail access.
 * Compile the full tile as a constant-sized body to keep accumulators in
 * registers. Partial row tiles use the same arithmetic and validity mask. */
#define STRICT_TILE(T,V,U,L,ROWS) do { \
    V sum[ROWS]={{0}},corr[ROWS]={{0}}; \
    if(add) for(int r=0;r<ROWS;r++){ \
        V init; for(int l=0;l<L;l++) init[l]=out[r*os+l*ol]; \
        STEP(V,U,sum[r],corr[r],init); \
    } \
    for(int64_t p=0;p<k;p++){ \
        V vb; const T *lp=lanes+p*ks; \
        if(ls==1) memcpy(&vb,lp,sizeof(vb)); \
        else for(int l=0;l<L;l++) vb[l]=lp[l*ls]; \
        for(int r=0;r<ROWS;r++){ \
            V va; T x=broadcast[r*rs+p*bs]; \
            BROADCAST(V,L,va,x); \
            V prod=va*vb; \
            STEP(V,U,sum[r],corr[r],prod); \
        } \
    } \
    uint64_t mask=0; \
    for(int r=0;r<ROWS;r++){ \
        V value=sum[r]+corr[r]; \
        STORE_GROUP(T,V,L,out+r*os,ol,r*L,value,plain); \
    } \
    return mask; \
} while(0)
#define STRICT_KERNEL(ATTR, NAME, T, V, U, L) \
ATTR uint64_t NAME(T *out, const T *broadcast, const T *lanes, \
        int64_t k,int64_t rs,int64_t bs,int64_t ks,int64_t ls, \
        int64_t os,int64_t ol,int rows,int add) { \
    switch(rows){ \
    case 4: STRICT_TILE(T,V,U,L,4); \
    case 3: STRICT_TILE(T,V,U,L,3); \
    case 2: STRICT_TILE(T,V,U,L,2); \
    case 1: STRICT_TILE(T,V,U,L,1); \
    default: return 0; \
    } \
}
#if defined(__x86_64__)
typedef float sf8 __attribute__((vector_size(32)));
typedef uint32_t su8 __attribute__((vector_size(32)));
typedef float sf16 __attribute__((vector_size(64)));
typedef uint32_t su16 __attribute__((vector_size(64)));
STRICT_KERNEL(__attribute__((target("avx2"))),nml_strict_avx2_f32,float,sf8,su8,8)
STRICT_KERNEL(__attribute__((target("avx2"))),nml_strict_avx2_f64,double,d4,u4,4)
STRICT_KERNEL(__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl"))),nml_strict_avx512_f32,float,sf16,su16,16)
STRICT_KERNEL(__attribute__((target("avx512f,avx512dq,avx512bw,avx512vl"))),nml_strict_avx512_f64,double,d8,u8,8)
#elif defined(__aarch64__)
typedef float sf4 __attribute__((vector_size(16)));
typedef uint32_t su4 __attribute__((vector_size(16)));
STRICT_KERNEL(,nml_strict_neon_f32,float,sf4,su4,4)
STRICT_KERNEL(,nml_strict_neon_f64,double,d2,u2,2)
#endif

/* Product-accurate VJP contractions. FP32 inputs widen BEFORE multiply;
 * FP64 uses an explicit fused residual fma(a,b,-rounded_product). The
 * latter is intentional (not contraction of the ordered summation).
 * Each lane is one independent complete dot. Results round once to T.
 * Failed lanes are never stored; the caller replays the scalar policy.
 */
#define ACC_PRODUCT_f32(V,va,vb,prod,corr) do { \
    prod=__builtin_convertvector(va,V)*__builtin_convertvector(vb,V); \
} while(0)
#define ACC_PRODUCT_f64(V,va,vb,prod,corr) do { \
    prod=va*vb; \
} while(0)
#define RESIDUAL_f32(V,va,vb,prod,corr,FMA) (void)0
#define RESIDUAL_f64(V,va,vb,prod,corr,FMA) corr+=FMA(va,vb,-prod)
#define ACC_TILE(T,V,U,F,L,R,MODE,FMA) do { \
    V sum[R]={{0}},corr[R]={{0}}; \
    for(int64_t p=0;p<k;p++){ \
        F vb; const T *lp=lanes+p*ks; \
        if(ls==1) memcpy(&vb,lp,sizeof(vb)); \
        else for(int l=0;l<L;l++) vb[l]=lp[l*ls]; \
        for(int r=0;r<R;r++){ \
            F va; T x=broadcast[r*rs+p*bs]; \
            BROADCAST(F,L,va,x); \
            V prod; CAT2(ACC_PRODUCT_,MODE)(V,va,vb,prod,corr[r]); \
            STEP(V,U,sum[r],corr[r],prod); \
            CAT2(RESIDUAL_,MODE)(V,va,vb,prod,corr[r],FMA); \
        } \
    } \
    uint64_t mask=0; \
    for(int r=0;r<R;r++){ \
        V value=sum[r]+corr[r]; \
        STORE_GROUP(T,F,L,out+r*os,ol,r*L,value,MODE); \
    } return mask; \
} while(0)
#define ACC_KERNEL(ATTR,NAME,T,V,U,F,L,MODE,FMA) \
ATTR uint64_t NAME(T *out,const T *broadcast,const T *lanes, \
 int64_t k,int64_t rs,int64_t bs,int64_t ks,int64_t ls,int64_t os,int64_t ol,int rows,int add){ \
    if(add)return 0; \
    switch(rows){ \
    case 2: ACC_TILE(T,V,U,F,L,2,MODE,FMA); \
    case 1: ACC_TILE(T,V,U,F,L,1,MODE,FMA); \
    default:return 0; \
    } \
}
#if defined(__x86_64__)
#define ACC_A2 __attribute__((target("avx2,fma")))
#define ACC_A5 __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
#define FMA4(a,b,c) ((d4)_mm256_fmadd_pd((__m256d)(a),(__m256d)(b),(__m256d)(c)))
#define FMA8(a,b,c) ((d8)_mm512_fmadd_pd((__m512d)(a),(__m512d)(b),(__m512d)(c)))
ACC_KERNEL(ACC_A2,nml_accurate_avx2_f32,float,d4,u4,f4,4,f32,FMA4)
ACC_KERNEL(ACC_A2,nml_accurate_avx2_f64,double,d4,u4,d4,4,f64,FMA4)
ACC_KERNEL(ACC_A5,nml_accurate_avx512_f32,float,d8,u8,f8,8,f32,FMA8)
ACC_KERNEL(ACC_A5,nml_accurate_avx512_f64,double,d8,u8,d8,8,f64,FMA8)
#elif defined(__aarch64__)
#define FMA2(a,b,c) ((d2)vfmaq_f64((float64x2_t)(c),(float64x2_t)(a),(float64x2_t)(b)))
ACC_KERNEL(,nml_accurate_neon_f32,float,d2,u2,f2,2,f32,FMA2)
ACC_KERNEL(,nml_accurate_neon_f64,double,d2,u2,d2,2,f64,FMA2)
#endif

/* One activation row, contiguous output lanes. Share a single broadcast
 * across G adjacent vectors per K step. G=2 on 16-register AVX2, G=4 on
 * AVX512 and AArch64. Unaligned loads are exact; the caller owns all G*L
 * complete outputs. No padding or temporary weight panel. Bit 63 is valid.
 * Keep the same STEP and explicit product residual as the matrix kernels. */
#define ACC_PRODUCT_plain(V,va,vb,prod,corr) ACC_PRODUCT_f64(V,va,vb,prod,corr)
#define RESIDUAL_plain(V,va,vb,prod,corr,FMA) (void)0
#if defined(__clang__)
#define GEMV_UNROLL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__) && __GNUC__ >= 8
#define GEMV_UNROLL _Pragma("GCC unroll 4")
#else
#define GEMV_UNROLL
#endif
#define GEMV_KERNEL(ATTR,NAME,T,V,U,F,L,G,MODE,FMA) \
ATTR uint64_t NAME(T *out,const T *x,const T *w,int64_t k,int64_t xs,int64_t ws,int add) { \
    V sum[G]={{0}},corr[G]={{0}}; \
    if(add) for(int g=0;g<G;g++){ \
        V init; for(int l=0;l<L;l++) init[l]=out[g*L+l]; \
        STEP(V,U,sum[g],corr[g],init); \
    } \
    for(int64_t p=0;p<k;p++){ \
        F va; BROADCAST(F,L,va,x[p*xs]); \
        const T *row=w+p*ws; \
        GEMV_UNROLL \
        for(int g=0;g<G;g++){ \
            F vb; memcpy(&vb,row+g*L,sizeof(vb)); \
            V prod; CAT2(ACC_PRODUCT_,MODE)(V,va,vb,prod,corr[g]); \
            STEP(V,U,sum[g],corr[g],prod); \
            CAT2(RESIDUAL_,MODE)(V,va,vb,prod,corr[g],FMA); \
        } \
    } \
    uint64_t mask=0; \
    for(int g=0;g<G;g++){ \
        V value=sum[g]+corr[g]; \
        STORE_GROUP(T,F,L,out+g*L,1,g*L,value,MODE); \
    } \
    return mask; \
}
#define GEMV_FAMILY(ATTR,P,SV,SU,V,U,F,L,G,FMA) \
GEMV_KERNEL(ATTR,CAT2(P,_f32),float,SV,SU,SV,2*L,G,plain,FMA) \
GEMV_KERNEL(ATTR,CAT2(P,_f64),double,V,U,V,L,G,plain,FMA) \
GEMV_KERNEL(ATTR,CAT2(P,_wide),float,V,U,F,L,G,f32,FMA) \
GEMV_KERNEL(ATTR,CAT2(P,_residual),double,V,U,V,L,G,f64,FMA)

#if defined(__x86_64__)
GEMV_FAMILY(ACC_A2,nml_gemv_avx2,sf8,su8,d4,u4,f4,4,2,FMA4)
GEMV_FAMILY(ACC_A5,nml_gemv_avx512,sf16,su16,d8,u8,f8,8,4,FMA8)
#elif defined(__aarch64__)
GEMV_FAMILY(,nml_gemv_neon,sf4,su4,d2,u2,f2,2,4,FMA2)
#endif

/* Dense 128 x 64 K/V projection. Keep constant column pitch, share the
 * activation across independent register pairs/quads and write 64 lanes
 * in one call. No masked tail load. Test the narrowed result before the
 * store (finite binary64 may overflow binary32). */
#define KV_SPLAT_2(x) vdupq_n_f64((double)(x))
#define KV_SPLAT_4(x) _mm256_set1_pd((double)(x))
#define KV_SPLAT_8(x) _mm512_set1_pd((double)(x))
#define KV_WIDEN_2(v) vcvt_f64_f32(v)
#define KV_WIDEN_4(v) _mm256_cvtps_pd(v)
#define KV_WIDEN_8(v) _mm512_cvtps_pd(v)
#define KV_WEIGHT_f32(L,v) CAT2(KV_WIDEN_,L)(v)
#define KV_WEIGHT_f64(L,v) (v)
#define KV_FINITE_2 FINITE_d2
#define KV_FINITE_4 FINITE_d4
#define KV_FINITE_8(y) (_mm512_cmp_pd_mask(_mm512_abs_pd(y), \
    _mm512_set1_pd(INFINITY),_CMP_LT_OQ) == 255)
#define KV_ROUND_f32(F,v) __builtin_convertvector(v,F)
#define KV_ROUND_f64(F,v) (v)
#define KV_TEST_f32(V,v) __builtin_convertvector(v,V)
#define KV_TEST_f64(V,v) (v)
#define KV_BLOCK(T,V,U,F,L,G,MODE,FMA) do { \
    V sum[G]={{0}},corr[G]={{0}}; \
    for(int p=0;p<depth;p++){ \
        V va=CAT2(KV_SPLAT_,L)(x[p]); \
        GEMV_UNROLL \
        for(int g=0;g<G;g++){ \
            F vb; memcpy(&vb,w+pitch*p+col+g*L,sizeof(vb)); \
            V prod=va*CAT2(KV_WEIGHT_,MODE)(L,vb); \
            STEP(V,U,sum[g],corr[g],prod); \
            CAT2(RESIDUAL_,MODE)(V,va,vb,prod,corr[g],FMA); \
        } \
    } \
    GEMV_UNROLL \
    for(int g=0;g<G;g++){ \
        int base=col+g*L; \
        F value=CAT2(KV_ROUND_,MODE)(F,sum[g]+corr[g]); \
        if(CAT2(KV_FINITE_,L)(CAT2(KV_TEST_,MODE)(V,value))){ \
            memcpy(out+base,&value,sizeof(value)); \
            mask|=((UINT64_C(1)<<L)-1)<<base; \
        }else for(int l=0;l<L;l++) if(isfinite(value[l])){ \
            out[base+l]=value[l]; mask|=UINT64_C(1)<<(base+l); \
        } \
    } \
} while (0)
#define KV_KERNEL(ATTR,NAME,T,V,U,F,L,G,MODE,FMA) \
ATTR uint64_t NAME(T *out,const T *x,const T *w) { \
    uint64_t mask=0; \
    const int depth=128, pitch=64; \
    for(int col=0;col<64;col+=L*G) KV_BLOCK(T,V,U,F,L,G,MODE,FMA); \
    return mask; \
}

/* Dense short rows: one mask per <=64 consecutive outputs. Full groups
 * share a broadcast. On four-vector kernels the remaining two or three
 * full vectors can also share one traversal of K. Only the last, partial
 * vector uses fault-suppressing loads on x86 or one lane on AArch64.
 * The pitch remains that of the original matrix even on later strips. */
#if defined(__x86_64__)
#define PARTIAL_8_f32(p,r) _mm256_maskz_loadu_ps((__mmask8)((1u<<(r))-1),p)
#define PARTIAL_8_f64(p,r) _mm512_maskz_loadu_pd((__mmask8)((1u<<(r))-1),p)
#define PARTIAL_4_f32(p,r) _mm_maskload_ps(p, _mm_cmpgt_epi32( \
    _mm_set1_epi32(r), _mm_setr_epi32(0,1,2,3)))
#define PARTIAL_4_f64(p,r) _mm256_maskload_pd(p, _mm256_cmpgt_epi64( \
    _mm256_set1_epi64x(r), _mm256_setr_epi64x(0,1,2,3)))
#elif defined(__aarch64__)
#define PARTIAL_2_f32(p,r) vld1_lane_f32(p,vdup_n_f32(0),0)
#define PARTIAL_2_f64(p,r) vld1q_lane_f64(p,vdupq_n_f64(0),0)
#endif
#define SHORT_ROW(ATTR,NAME,T,V,U,F,L,G,MODE,FMA,GROUP_TAIL) \
ATTR uint64_t NAME(T *out,const T *x,const T *w,int depth,int pitch,int count) { \
    uint64_t mask=0; \
    int col=0; \
    for(;col+L*G<=count;col+=L*G) KV_BLOCK(T,V,U,F,L,G,MODE,FMA); \
    if(GROUP_TAIL && G==4 && col+3*L<=count){ \
        KV_BLOCK(T,V,U,F,L,3,MODE,FMA); col+=3*L; \
    }else if(GROUP_TAIL && G==4 && col+2*L<=count){ \
        KV_BLOCK(T,V,U,F,L,2,MODE,FMA); col+=2*L; \
    } \
    for(;col+L<=count;col+=L) KV_BLOCK(T,V,U,F,L,1,MODE,FMA); \
    const int rem=count-col; \
    if(rem){ \
        V sum={0},corr={0}; \
        for(int p=0;p<depth;p++){ \
            V va=CAT2(KV_SPLAT_,L)(x[p]); \
            F vb=PARTIAL_##L##_##MODE(w+p*pitch+col,rem); \
            V prod=va*CAT2(KV_WEIGHT_,MODE)(L,vb); \
            STEP(V,U,sum,corr,prod); \
            CAT2(RESIDUAL_,MODE)(V,va,vb,prod,corr,FMA); \
        } \
        F value=CAT2(KV_ROUND_,MODE)(F,sum+corr); \
        for(int l=0;l<rem;l++) if(isfinite(value[l])){ \
            out[col+l]=value[l]; mask|=UINT64_C(1)<<(col+l); \
        } \
    } \
    return mask; \
}
#if defined(NML_COMPARE_TAIL71)
#define SMALL_KERNEL(A,N,T,V,U,F,L,G,M,R) \
    SHORT_ROW(A,N,T,V,U,F,L,G,M,R,1) \
    SHORT_ROW(A,CAT2(N,_lot70),T,V,U,F,L,G,M,R,0)
#elif defined(NML_FREEZE_TAIL70)
#define SMALL_KERNEL(...) SHORT_ROW(__VA_ARGS__,0)
#else
#define SMALL_KERNEL(...) SHORT_ROW(__VA_ARGS__,1)
#endif
#if defined(__x86_64__)
KV_KERNEL(ACC_A2,nml_kv_avx2_wide,float,d4,u4,f4,4,2,f32,FMA4)
SMALL_KERNEL(ACC_A2,nml_small_avx2_wide,float,d4,u4,f4,4,2,f32,FMA4)
KV_KERNEL(ACC_A2,nml_kv_avx2_residual,double,d4,u4,d4,4,2,f64,FMA4)
SMALL_KERNEL(ACC_A2,nml_small_avx2_residual,double,d4,u4,d4,4,2,f64,FMA4)
KV_KERNEL(ACC_A5,nml_kv_avx512_wide,float,d8,u8,f8,8,4,f32,FMA8)
SMALL_KERNEL(ACC_A5,nml_small_avx512_wide,float,d8,u8,f8,8,4,f32,FMA8)
KV_KERNEL(ACC_A5,nml_kv_avx512_residual,double,d8,u8,d8,8,4,f64,FMA8)
SMALL_KERNEL(ACC_A5,nml_small_avx512_residual,double,d8,u8,d8,8,4,f64,FMA8)
#elif defined(__aarch64__)
KV_KERNEL(,nml_kv_neon_wide,float,d2,u2,f2,2,4,f32,FMA2)
SMALL_KERNEL(,nml_small_neon_wide,float,d2,u2,f2,2,4,f32,FMA2)
KV_KERNEL(,nml_kv_neon_residual,double,d2,u2,d2,2,4,f64,FMA2)
SMALL_KERNEL(,nml_small_neon_residual,double,d2,u2,d2,2,4,f64,FMA2)
#endif

/* Row-local LayerNorm: two-component binary64 arithmetic, no heap scratch.
 * All intermediate values use a conservative range; reject the whole row
 * otherwise, so the existing scaled normalization handles exceptional inputs.
 * No implicit contraction or reassociation. The explicit residual FMA is
 * available in software and through the architecture-specific entry point. */
typedef struct { double hi, lo; } norm64_dd;
#define NORM64_INLINE static inline __attribute__((always_inline))
NORM64_INLINE norm64_dd norm64_sum2(double a,double b) {
    double s=a+b, v=s-a;
    return (norm64_dd){s,(a-(s-v))+(b-v)};
}
NORM64_INLINE norm64_dd norm64_add(norm64_dd a,norm64_dd b) {
    norm64_dd s=norm64_sum2(a.hi,b.hi);
    return norm64_sum2(s.hi,s.lo+a.lo+b.lo);
}
NORM64_INLINE norm64_dd norm64_neg(norm64_dd a) { return (norm64_dd){-a.hi,-a.lo}; }
NORM64_INLINE norm64_dd norm64_d(double x) { return (norm64_dd){x,0}; }
#define NORM64_FN(prefix,name) prefix##name
#define NORM64_FAMILY(ATTR,P) \
ATTR NORM64_INLINE norm64_dd NORM64_FN(P,mul)(norm64_dd a,norm64_dd b) { \
    double p=a.hi*b.hi; \
    return norm64_sum2(p,fma(a.hi,b.hi,-p)+a.hi*b.lo+a.lo*b.hi+a.lo*b.lo); \
} \
ATTR NORM64_INLINE norm64_dd NORM64_FN(P,divide)(norm64_dd a,norm64_dd b) { \
    double q=a.hi/b.hi; \
    norm64_dd r=norm64_add(a,norm64_neg(NORM64_FN(P,mul)(norm64_d(q),b))); \
    return norm64_sum2(q,(r.hi+r.lo)/b.hi); \
} \
ATTR NORM64_INLINE norm64_dd NORM64_FN(P,root)(norm64_dd a) { \
    double q=sqrt(a.hi); \
    return norm64_sum2(q,(fma(-q,q,a.hi)+a.lo)/(2*q)); \
}
#define NORM64_KERNEL(ATTR,P,NAME,T) \
ATTR int NAME(const T *x,const T *g,const T *b,T *out,T *hat,T *inv, \
        int64_t n,int64_t xs,int64_t gs,int64_t bs,double eps) { \
    const double limit=0x1p450, tiny=0x1p-450; \
    if (!(eps>=tiny && eps<=limit)) return 0; \
    double anchor=x[0]; \
    if (!isfinite(anchor)) return 0; \
    norm64_dd mean=norm64_d(0); \
    for (int64_t j=0;j<n;j++) { \
        double v=x[j*xs]; \
        if (!isfinite(v)) return 0; \
        norm64_dd a=norm64_sum2(v,-anchor); \
        if (!isfinite(a.hi)||fabs(a.hi)>limit || \
            (a.hi!=0 && fabs(a.hi)<tiny)) return 0; \
        mean=norm64_add(mean,a); \
    } \
    mean=NORM64_FN(P,divide)(mean,norm64_d((double)n)); \
    norm64_dd var=norm64_d(0); \
    for (int64_t j=0;j<n;j++) { \
        norm64_dd a=norm64_add(norm64_sum2(x[j*xs],-anchor),norm64_neg(mean)); \
        var=norm64_add(var,NORM64_FN(P,mul)(a,a)); \
    } \
    var=norm64_add(NORM64_FN(P,divide)(var,norm64_d((double)n)),norm64_d(eps)); \
    if (!(var.hi>0 && isfinite(var.hi))) return 0; \
    norm64_dd inverse=NORM64_FN(P,divide)(norm64_d(1),NORM64_FN(P,root)(var)); \
    T roundedInv=(T)(inverse.hi+inverse.lo); \
    if (!isfinite(roundedInv)) return 0; \
    for (int64_t j=0;j<n;j++) { \
        norm64_dd a=norm64_add(norm64_sum2(x[j*xs],-anchor),norm64_neg(mean)); \
        norm64_dd z=NORM64_FN(P,mul)(a,inverse); \
        norm64_dd v=norm64_add(NORM64_FN(P,mul)(z,norm64_d(g[j*gs])),norm64_d(b[j*bs])); \
        T zh=(T)(z.hi+z.lo), y=(T)(v.hi+v.lo); \
        if (!isfinite(zh) || !isfinite(y)) return 0; \
        if (hat) hat[j]=zh; \
        out[j]=y; \
    } \
    if (inv) *inv=roundedInv; \
    return 1; \
}
/* FP32 operands have 24 significand bits. Widen every load and
 * the two passes to binary64; keep compensated reductions, and round
 * only the three stored tensors. F64 has a separate residual kernel. */
NORM64_INLINE void norm64_accumulate(double *s,double *c,double x) {
    double t=*s+x;
    *c += fabs(*s)>=fabs(x) ? (*s-t)+x : (x-t)+*s;
    *s=t;
}
#define NORM64_WIDE_F32(ATTR,NAME) \
ATTR int NAME(const float *x,const float *g,const float *b,float *out,float *hat,float *inv, \
        int64_t n,int64_t xs,int64_t gs,int64_t bs,double eps) { \
    double anchor=x[0], sum=0, correction=0; \
    if (!isfinite(anchor)) return 0; \
    for (int64_t j=0;j<n;j++) { \
        double v=x[j*xs]; if (!isfinite(v)) return 0; \
        norm64_accumulate(&sum,&correction,v-anchor); \
    } \
    double mean=(sum+correction)/(double)n; sum=0; correction=0; \
    for (int64_t j=0;j<n;j++) { \
        double a=((double)x[j*xs]-anchor)-mean; \
        norm64_accumulate(&sum,&correction,a*a); \
    } \
    double inverse=1/sqrt((sum+correction)/(double)n+eps); \
    float roundedInv=(float)inverse; if (!isfinite(roundedInv)) return 0; \
    for (int64_t j=0;j<n;j++) { \
        double z=(((double)x[j*xs]-anchor)-mean)*inverse; \
        float zh=(float)z, y=(float)fma(z,(double)g[j*gs],(double)b[j*bs]); \
        if (!isfinite(zh) || !isfinite(y)) return 0; \
        if (hat) { hat[j]=zh; } out[j]=y; \
    } \
    if (inv) { *inv=roundedInv; } return 1; \
}
NORM64_FAMILY(,portable_)
NORM64_WIDE_F32(,nml_norm_precise_f32)
NORM64_KERNEL(,portable_,nml_norm_precise_f64,double)
#if defined(__x86_64__)
#define NORM64_FMA_TARGET __attribute__((target("avx2,fma")))
NORM64_FAMILY(NORM64_FMA_TARGET,x86_)
NORM64_WIDE_F32(NORM64_FMA_TARGET,nml_norm_fma_f32)
NORM64_KERNEL(NORM64_FMA_TARGET,x86_,nml_norm_fma_f64,double)
#endif

/* Small-row contiguous normalization. SIMD computes independent centered
 * values/products, but the compensated reductions consume lanes in their
 * original order. Thus neither the ISA nor vector width changes the numeric
 * contract. Full-vector loads only; tails use the original scalar formulas.
 * No width-sized storage, no padding, and no allocation. */
#define NORM_VEC_FAMILY(ATTR,P,V,F,L,FMA) \
typedef struct { V hi,lo; } CAT2(P,_dd); \
ATTR NORM64_INLINE V CAT2(P,_splat)(double a) { V v; for(int i=0;i<L;i++)v[i]=a; return v; } \
ATTR NORM64_INLINE CAT2(P,_dd) CAT2(P,_sum)(V a,V b) { \
    V s=a+b,v=s-a; return (CAT2(P,_dd)){s,(a-(s-v))+(b-v)}; \
} \
ATTR NORM64_INLINE CAT2(P,_dd) CAT2(P,_add)(CAT2(P,_dd) a,CAT2(P,_dd) b) { \
    CAT2(P,_dd) s=CAT2(P,_sum)(a.hi,b.hi); \
    return CAT2(P,_sum)(s.hi,s.lo+a.lo+b.lo); \
} \
ATTR NORM64_INLINE CAT2(P,_dd) CAT2(P,_mul)(CAT2(P,_dd) a,CAT2(P,_dd) b) { \
    V p=a.hi*b.hi; \
    return CAT2(P,_sum)(p,FMA(a.hi,b.hi,-p)+a.hi*b.lo+a.lo*b.hi+a.lo*b.lo); \
} \
ATTR NORM64_INLINE CAT2(P,_dd) CAT2(P,_broadcast)(norm64_dd a) { \
    return (CAT2(P,_dd)){CAT2(P,_splat)(a.hi),CAT2(P,_splat)(a.lo)}; \
} \
ATTR NORM64_INLINE V CAT2(P,_load64)(const double *p) { V v; memcpy(&v,p,sizeof(v)); return v; } \
ATTR NORM64_INLINE V CAT2(P,_load32)(const float *p) { F v; memcpy(&v,p,sizeof(v)); return __builtin_convertvector(v,V); } \
ATTR NORM64_INLINE CAT2(P,_dd) CAT2(P,_center)(const double *p,V negAnchor,CAT2(P,_dd) negMean) { \
    return CAT2(P,_add)(CAT2(P,_sum)(CAT2(P,_load64)(p),negAnchor),negMean); \
} \
ATTR int CAT2(P,_f64)(const double *x,const double *g,const double *b,double *out,double *hat,double *inv, \
        int64_t n,int64_t xs,int64_t gs,int64_t bs,double eps) { \
    const double limit=0x1p450,tiny=0x1p-450; \
    if(n<L||xs!=1||gs!=1||bs!=1||!(eps>=tiny&&eps<=limit))return 0; \
    const double anchor=x[0]; if(!isfinite(anchor))return 0; \
    const V negAnchor=CAT2(P,_splat)(-anchor),zero={0}; \
    const int64_t end=n-n%L; norm64_dd mean=norm64_d(0); \
    for(int64_t j=0;j<end;j+=L){ \
        V v=CAT2(P,_load64)(x+j); CAT2(P,_dd) a=CAT2(P,_sum)(v,negAnchor); \
        for(int l=0;l<L;l++){ \
            if(!isfinite(v[l])||!isfinite(a.hi[l])||fabs(a.hi[l])>limit|| \
                (a.hi[l]!=0&&fabs(a.hi[l])<tiny))return 0; \
            mean=norm64_add(mean,(norm64_dd){a.hi[l],a.lo[l]}); \
        } \
    } \
    for(int64_t j=end;j<n;j++){ \
        double v=x[j]; norm64_dd a=norm64_sum2(v,-anchor); \
        if(!isfinite(v)||!isfinite(a.hi)||fabs(a.hi)>limit||(a.hi!=0&&fabs(a.hi)<tiny))return 0; \
        mean=norm64_add(mean,a); \
    } \
    mean=CAT2(P,_divide)(mean,norm64_d((double)n)); \
    CAT2(P,_dd) negMean=CAT2(P,_broadcast)(norm64_neg(mean)); norm64_dd var=norm64_d(0); \
    for(int64_t j=0;j<end;j+=L){ \
        CAT2(P,_dd) a=CAT2(P,_center)(x+j,negAnchor,negMean),sq=CAT2(P,_mul)(a,a); \
        for(int l=0;l<L;l++)var=norm64_add(var,(norm64_dd){sq.hi[l],sq.lo[l]}); \
    } \
    for(int64_t j=end;j<n;j++){norm64_dd a=norm64_add(norm64_sum2(x[j],-anchor),norm64_neg(mean)); \
        var=norm64_add(var,CAT2(P,_scalar_mul)(a,a));} \
    var=norm64_add(CAT2(P,_divide)(var,norm64_d((double)n)),norm64_d(eps)); \
    if(!(var.hi>0&&isfinite(var.hi)))return 0; \
    norm64_dd inverse=CAT2(P,_divide)(norm64_d(1),CAT2(P,_root)(var)); \
    double ri=inverse.hi+inverse.lo; if(!isfinite(ri))return 0; \
    CAT2(P,_dd) vi=CAT2(P,_broadcast)(inverse); \
    for(int64_t j=0;j<end;j+=L){ \
        CAT2(P,_dd) z=CAT2(P,_mul)(CAT2(P,_center)(x+j,negAnchor,negMean),vi); \
        CAT2(P,_dd) y=CAT2(P,_add)(CAT2(P,_mul)(z,(CAT2(P,_dd)){CAT2(P,_load64)(g+j),zero}), \
            (CAT2(P,_dd)){CAT2(P,_load64)(b+j),zero}); \
        V zh=z.hi+z.lo, yy=y.hi+y.lo; \
        for(int l=0;l<L;l++)if(!isfinite(zh[l])||!isfinite(yy[l]))return 0; \
        if(hat)memcpy(hat+j,&zh,sizeof(zh)); memcpy(out+j,&yy,sizeof(yy)); \
    } \
    for(int64_t j=end;j<n;j++){ \
        norm64_dd a=norm64_add(norm64_sum2(x[j],-anchor),norm64_neg(mean)); \
        norm64_dd z=CAT2(P,_scalar_mul)(a,inverse); \
        norm64_dd y=norm64_add(CAT2(P,_scalar_mul)(z,norm64_d(g[j])),norm64_d(b[j])); \
        double zh=z.hi+z.lo, yy=y.hi+y.lo; if(!isfinite(zh)||!isfinite(yy))return 0; \
        if(hat)hat[j]=zh; out[j]=yy; \
    } \
    if(inv)*inv=ri; return 1; \
} \
ATTR int CAT2(P,_f32)(const float *x,const float *g,const float *b,float *out,float *hat,float *inv, \
        int64_t n,int64_t xs,int64_t gs,int64_t bs,double eps) { \
    if(n<L||xs!=1||gs!=1||bs!=1)return 0; \
    double anchor=x[0],sum=0,correction=0; if(!isfinite(anchor))return 0; \
    V va=CAT2(P,_splat)(anchor); const int64_t end=n-n%L; \
    for(int64_t j=0;j<end;j+=L){ \
        V v=CAT2(P,_load32)(x+j),d=v-va; \
        for(int l=0;l<L;l++){if(!isfinite(v[l]))return 0;norm64_accumulate(&sum,&correction,d[l]);} \
    } \
    for(int64_t j=end;j<n;j++){double v=x[j];if(!isfinite(v))return 0;norm64_accumulate(&sum,&correction,v-anchor);} \
    double mean=(sum+correction)/(double)n; sum=0;correction=0; V vm=CAT2(P,_splat)(mean); \
    for(int64_t j=0;j<end;j+=L){ \
        V d=(CAT2(P,_load32)(x+j)-va)-vm,sq=d*d; \
        for(int l=0;l<L;l++)norm64_accumulate(&sum,&correction,sq[l]); \
    } \
    for(int64_t j=end;j<n;j++){double d=((double)x[j]-anchor)-mean;norm64_accumulate(&sum,&correction,d*d);} \
    double inverse=1/sqrt((sum+correction)/(double)n+eps); \
    float ri=(float)inverse; if(!isfinite(ri))return 0; V vi=CAT2(P,_splat)(inverse); \
    for(int64_t j=0;j<end;j+=L){ \
        V z=((CAT2(P,_load32)(x+j)-va)-vm)*vi, y=FMA(z,CAT2(P,_load32)(g+j),CAT2(P,_load32)(b+j)); \
        F zh=__builtin_convertvector(z,F),yy=__builtin_convertvector(y,F); \
        for(int l=0;l<L;l++)if(!isfinite(zh[l])||!isfinite(yy[l]))return 0; \
        if(hat)memcpy(hat+j,&zh,sizeof(zh)); memcpy(out+j,&yy,sizeof(yy)); \
    } \
    for(int64_t j=end;j<n;j++){ \
        double z=(((double)x[j]-anchor)-mean)*inverse; float zh=(float)z,yy=(float)fma(z,(double)g[j],(double)b[j]); \
        if(!isfinite(zh)||!isfinite(yy))return 0; if(hat)hat[j]=zh;out[j]=yy; \
    } \
    if(inv)*inv=ri;return 1; \
}

/* Preallocation weight check for contiguous small rows. Same SIMD ISA
 * as the selected row kernel; no speculative loads and no FP32 promotion.
 * Ordered comparisons reject both infinities and NaNs. */
#define NORM_CHECK(ATTR,NAME,T,V,L,MAXVAL) \
ATTR int NAME(const T *g,const T *b,int64_t n){ \
    const int64_t end=n-n%L; V lim;for(int l=0;l<L;l++)lim[l]=MAXVAL; \
    for(int64_t j=0;j<end;j+=L){ V a,c; memcpy(&a,g+j,sizeof(a)); memcpy(&c,b+j,sizeof(c)); \
        __typeof__(a<=lim) valid=(a<=lim)&(a>=-lim)&(c<=lim)&(c>=-lim); \
        for(int l=0;l<L;l++)if(!valid[l])return 0; \
    } \
    for(int64_t j=end;j<n;j++)if(!isfinite(g[j])||!isfinite(b[j]))return 0; \
    return 1; \
}

/* Instantiate scalar DD helpers under the same target as each SIMD family.
 * Keep names separate so the compiler can inline explicit residual FMAs. */
#if defined(__x86_64__)
NORM64_FAMILY(ACC_A2,nml_ns2)
NORM64_FAMILY(ACC_A5,nml_ns5)
#define nml_ns2_divide nml_ns2divide
#define nml_ns2_root nml_ns2root
#define nml_ns2_scalar_mul nml_ns2mul
#define nml_ns5_divide nml_ns5divide
#define nml_ns5_root nml_ns5root
#define nml_ns5_scalar_mul nml_ns5mul
NORM_VEC_FAMILY(ACC_A2,nml_ns2,d4,f4,4,FMA4)
NORM_VEC_FAMILY(ACC_A5,nml_ns5,d8,f8,8,FMA8)
NORM_CHECK(ACC_A2,nml_ns2_check_f64,double,d4,4,DBL_MAX)
NORM_CHECK(ACC_A2,nml_ns2_check_f32,float,f4,4,FLT_MAX)
NORM_CHECK(ACC_A5,nml_ns5_check_f64,double,d8,8,DBL_MAX)
NORM_CHECK(ACC_A5,nml_ns5_check_f32,float,f8,8,FLT_MAX)
#elif defined(__aarch64__)
NORM64_FAMILY(,nml_nsn)
#define nml_nsn_divide nml_nsndivide
#define nml_nsn_root nml_nsnroot
#define nml_nsn_scalar_mul nml_nsnmul
NORM_VEC_FAMILY(,nml_nsn,d2,f2,2,FMA2)
NORM_CHECK(,nml_nsn_check_f64,double,d2,2,DBL_MAX)
NORM_CHECK(,nml_nsn_check_f32,float,f2,2,FLT_MAX)
#endif
