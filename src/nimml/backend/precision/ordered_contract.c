/*
 * Ordered compensated contraction microkernels. One lane = one output cell;
 * K order never changes. Separate multiply, no contraction/reassociation.
 * A lane with nonfinite final state is deliberately NOT written: the Nim
 * scalar oracle replays that lane with its exact IEEE/scaling semantics.
 * All memory accesses are supplied by validated tensor views; complete
 * vector groups only, no speculative/tail loads or heap scratch.
 */
#include <stdint.h>
#include <string.h>
#include <math.h>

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
#define SELECT(V,U,mask,a,b) ((V)(((U)(a)&(mask))|((U)(b)&~(mask))))
#define STEP(V,U,sum,corr,x) do { \
    V t = (sum) + (x); \
    U absmask = (U){0}; \
    absmask = ~absmask >> 1; \
    V as = (V)((U)(sum)&absmask), ax = (V)((U)(x)&absmask); \
    U mask = (U)(as >= ax); \
    V hi = SELECT(V,U,mask,sum,x), lo = SELECT(V,U,mask,x,sum); \
    (corr) += (hi-t)+lo; \
    (sum) = t; \
} while (0)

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
        for (int l=0;l<L;l++) va[l] = scalar; \
        if (ls==1) memcpy(&vb,lanes+p*ks,sizeof(vb)); \
        else for (int l=0;l<L;l++) vb[l] = lanes[p*ks+l*ls]; \
        V product = CAT2(PRODUCT_,MODE)(V,F,va,vb); \
        STEP(V,U,sum,corr,product); \
    } \
    V result = sum+corr; \
    uint32_t mask = 0; \
    for (int l=0;l<L;l++) if (isfinite(result[l])) { \
        out[l*os] = result[l]; mask |= UINT32_C(1)<<l; \
    } \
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
            for(int l=0;l<L;l++) va[l]=x; \
            V prod=va*vb; \
            STEP(V,U,sum[r],corr[r],prod); \
        } \
    } \
    uint64_t mask=0; \
    for(int r=0;r<ROWS;r++){ \
        V value=sum[r]+corr[r]; \
        for(int l=0;l<L;l++) if(isfinite(value[l])) { \
            out[r*os+l*ol]=value[l]; mask|=UINT64_C(1)<<(r*L+l); \
        } \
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
            for(int l=0;l<L;l++) va[l]=x; \
            V prod; CAT2(ACC_PRODUCT_,MODE)(V,va,vb,prod,corr[r]); \
            STEP(V,U,sum[r],corr[r],prod); \
            CAT2(RESIDUAL_,MODE)(V,va,vb,prod,corr[r],FMA); \
        } \
    } \
    uint64_t mask=0; \
    for(int r=0;r<R;r++){ \
        V value=sum[r]+corr[r]; \
        for(int l=0;l<L;l++){ T rounded=(T)value[l]; \
            if(isfinite(rounded)){out[r*os+l*ol]=rounded;mask|=UINT64_C(1)<<(r*L+l);} \
        } \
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
#include <immintrin.h>
#define ACC_A2 __attribute__((target("avx2,fma")))
#define ACC_A5 __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma")))
#define FMA4(a,b,c) ((d4)_mm256_fmadd_pd((__m256d)(a),(__m256d)(b),(__m256d)(c)))
#define FMA8(a,b,c) ((d8)_mm512_fmadd_pd((__m512d)(a),(__m512d)(b),(__m512d)(c)))
ACC_KERNEL(ACC_A2,nml_accurate_avx2_f32,float,d4,u4,f4,4,f32,FMA4)
ACC_KERNEL(ACC_A2,nml_accurate_avx2_f64,double,d4,u4,d4,4,f64,FMA4)
ACC_KERNEL(ACC_A5,nml_accurate_avx512_f32,float,d8,u8,f8,8,f32,FMA8)
ACC_KERNEL(ACC_A5,nml_accurate_avx512_f64,double,d8,u8,d8,8,f64,FMA8)
#elif defined(__aarch64__)
#include <arm_neon.h>
#define FMA2(a,b,c) ((d2)vfmaq_f64((float64x2_t)(c),(float64x2_t)(a),(float64x2_t)(b)))
ACC_KERNEL(,nml_accurate_neon_f32,float,d2,u2,f2,2,f32,FMA2)
ACC_KERNEL(,nml_accurate_neon_f64,double,d2,u2,d2,2,f64,FMA2)
#endif
