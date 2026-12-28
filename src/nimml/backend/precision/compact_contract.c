/* Compact storage, ordered FP32 products/accumulation. A vector represents
 * independent output cells, never a horizontal reduction over K.
 * Four rows reuse each decoded vector. Scratch is bounded, no heap.
 * Exceptional lanes are not written and must be replayed by the caller. */
#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(__FAST_MATH__)
#error "compact contraction requires strict FP arithmetic"
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif

static inline float scalar_load(const void *src, int kind, int64_t i) {
    if (kind == 0) return ((const float *)src)[i];
    uint32_t h = ((const uint16_t *)src)[i], bits;
    if (kind == 2) bits = h << 16;
    else {
        uint32_t e = h & 0x7c00, f = h & 0x3ff;
        if (e == 0) {
            float x = (float)f * 0x1p-24f;
            memcpy(&bits, &x, 4);
        } else if (e == 0x7c00) bits = 0x7f800000 | (f << 13);
        else bits = ((h & 0x7fff) << 13) + 0x38000000;
        bits |= (h & 0x8000) << 16;
    }
    float x;
    memcpy(&x,&bits,4);
    return x;
}
#define CAT_(a,b) a##b
#define CAT(a,b) CAT_(a,b)
#define NML_EXTENDED_ORDER
#include "ordered_step.h"

#define PORTABLE(V,U,h) do { \
    U w = __builtin_convertvector(h,U); \
    U e = w & 0x7c00, f = w & 0x3ff; \
    U normal = ((w & 0x7fff) << 13) + 0x38000000; \
    U special = (f << 13) | 0x7f800000; \
    V sub = __builtin_convertvector(f,V) * 0x1p-24f; \
    U m0 = (U)(e==0), mf = (U)(e==0x7c00); \
    return (V)((((U)sub&m0)|(special&mf)|(normal&~(m0|mf)))|((w&0x8000)<<16)); \
} while(0)
#define LOAD(ATTR,NAME,V,U,H,L,F16) \
ATTR static inline __attribute__((always_inline)) V CAT(NAME,_load)(const void *src,int kind,int64_t p,int64_t step) { \
    if (kind==0) { \
        V v; const float *s=(const float*)src+p; \
        if(step==1) memcpy(&v,s,sizeof(v)); else for(int l=0;l<L;l++) v[l]=s[l*step]; \
        return v; \
    } \
    H h; const uint16_t *s=(const uint16_t*)src+p; \
    if(step==1) memcpy(&h,s,sizeof(h)); else for(int l=0;l<L;l++) h[l]=s[l*step]; \
    if(kind==2) return (V)(__builtin_convertvector(h,U)<<16); \
    F16(V,U,h); \
} \
ATTR void CAT(NAME,_decode)(float *dst,const void *src,int kind) { \
    V v=CAT(NAME,_load)(src,kind,0,1); memcpy(dst,&v,sizeof(v)); \
}
/* One scalar times one independent output vector. Let the compiler
 * broadcast directly from the packed panel. Keep K and operands ordered. */
#if defined(NML_FREEZE_73) || defined(NML_OLD_PANEL74)
#define PANEL_MUL(V,L,x,v,prod) V va; for(int l=0;l<L;l++) va[l]=(x); V prod=va*(v)
#else
#define PANEL_MUL(V,L,x,v,prod) V prod=(x)*(v)
#endif
#define KERNEL(ATTR,NAME,V,U,H,L,F16) \
LOAD(ATTR,NAME,V,U,H,L,F16) \
ATTR uint64_t NAME(float *out,const void *broadcast,const void *lanes, \
    int64_t k,int64_t rs,int64_t bs,int64_t ks,int64_t ls,int64_t os,int64_t ol, \
    int rows,int bk,int lk,int add,int compensated) { \
    V sum[4]={{0}}, corr[4]={{0}}; \
    if(add) for(int r=0;r<rows;r++){ \
        V v; for(int l=0;l<L;l++) v[l]=out[r*os+l*ol]; \
        STEP(V,U,sum[r],corr[r],v); \
    } \
    for(int64_t p0=0;p0<k;) { \
        int panel=(k-p0>64)?64:(int)(k-p0); \
        float packed[4][64]; \
        for(int r=0;r<rows;r++){ \
            int p=0; \
            for(;panel-p>=L;p+=L){ V v=CAT(NAME,_load)(broadcast,bk,r*rs+(p0+p)*bs,bs); memcpy(packed[r]+p,&v,sizeof(v)); } \
            for(;p<panel;p++) packed[r][p]=scalar_load(broadcast,bk,r*rs+(p0+p)*bs); \
        } \
        for(int p=0;p<panel;p++){ \
            V vb=CAT(NAME,_load)(lanes,lk,(p0+p)*ks,ls); \
            for(int r=0;r<rows;r++){ \
                PANEL_MUL(V,L,packed[r][p],vb,prod); \
                if(compensated) STEP(V,U,sum[r],corr[r],prod); else sum[r]+=prod; \
            } \
        } \
        p0+=panel; \
    } \
    uint64_t mask=0; \
    for(int r=0;r<rows;r++){ \
        V v=compensated?sum[r]+corr[r]:sum[r]; \
        for(int l=0;l<L;l++) if(isfinite(v[l])) { out[r*os+l*ol]=v[l]; mask|=UINT64_C(1)<<(r*L+l); } \
    } \
    return mask; \
}
#if defined(__x86_64__)
#include <immintrin.h>
typedef float f8 __attribute__((vector_size(32)));
typedef uint32_t u8 __attribute__((vector_size(32)));
typedef uint16_t h8 __attribute__((vector_size(16)));
typedef float f16 __attribute__((vector_size(64)));
typedef uint32_t u16 __attribute__((vector_size(64)));
typedef uint16_t h16 __attribute__((vector_size(32)));
#define X2 __attribute__((target("avx2")))
#define X512 __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl")))
#define X2H __attribute__((target("avx2,f16c")))
#define X512H __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,f16c")))
#define HALF8(V,U,h) return (V)_mm256_cvtph_ps((__m128i)h)
#define HALF16(V,U,h) return (V)_mm512_cvtph_ps((__m256i)h)
KERNEL(X2,nml_compact_avx2,f8,u8,h8,8,PORTABLE)
KERNEL(X512,nml_compact_avx512,f16,u16,h16,16,PORTABLE)
KERNEL(X2H,nml_compact_avx2h,f8,u8,h8,8,HALF8)
KERNEL(X512H,nml_compact_avx512h,f16,u16,h16,16,HALF16)
#elif defined(__aarch64__)
typedef float f4 __attribute__((vector_size(16)));
typedef uint32_t u4 __attribute__((vector_size(16)));
typedef uint16_t h4 __attribute__((vector_size(8)));
KERNEL(,nml_compact_neon,f4,u4,h4,4,PORTABLE)
#endif
