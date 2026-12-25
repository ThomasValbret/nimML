/* Homogeneous FP32/64 optimizer, independent coefficients. The caller owns
 * the globally atomic two-pass protocol. Preflight never writes; commit
 * repeats exactly the same expressions, with no allocation or state change
 * other than the requested coefficient stores. No FMA/reassociation. */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>
#if defined(__FAST_MATH__)
#error "strict optimizer requires IEEE arithmetic"
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif

/* mode: 0 SGD, 1 SGD with momentum, 2 AdamW. Constants are rounded by
 * the caller (including correction denominators); all arithmetic is T. */
#define SPLAT(V,T,x) ({ V tmp; for(int z=0;z<(int)(sizeof(V)/sizeof(T));z++) tmp[z]=(T)(x); tmp; })
#define VFINITE(U,V,x,limit) ((U)(((x)<=(limit)) & ((x)>=-(limit))))

/* Specialize the arithmetic once per function, not via a dtype switch per
 * coefficient. mode dispatch branches are outside the vector loop (the
 * compiler can unswitch), with a scalar tail that never overreads. */
#define KERNEL(ATTR,NAME,T,V,U,L,VSQRT,SSQRT,MAXVAL) \
ATTR int NAME(T *w,const T *g,T *m,T *v,int64_t n,int mode,int commit, \
      double dscale,double ddiv,double dlr,double dwd,double dmom, \
      double db1,double db2,double deps,double dbc1,double dbc2) { \
  int64_t i=0; \
  { \
    const V one=SPLAT(V,T,1), lr=SPLAT(V,T,dlr),wd=SPLAT(V,T,dwd), \
      mom=SPLAT(V,T,dmom),b1=SPLAT(V,T,db1),b2=SPLAT(V,T,db2), \
      eps=SPLAT(V,T,deps),bc1=SPLAT(V,T,dbc1),bc2=SPLAT(V,T,dbc2), \
      scale=SPLAT(V,T,dscale),divv=SPLAT(V,T,ddiv),limit=SPLAT(V,T,MAXVAL); \
    for(;n-i>=L;i+=L) { \
      V ww,gg,mm={0},vv={0},next; \
      memcpy(&ww,w+i,sizeof(ww)); memcpy(&gg,g+i,sizeof(gg)); \
      if(mode) memcpy(&mm,m+i,sizeof(mm)); \
      if(mode==2) memcpy(&vv,v+i,sizeof(vv)); \
      gg=(gg/scale)/divv; \
      U ok={0}; \
      if(!commit) ok=VFINITE(U,V,ww,limit)&VFINITE(U,V,gg,limit); \
      if(mode!=2) { \
        gg=gg+wd*ww; \
        if(mode==1) { mm=mom*mm+gg; gg=mm; } \
        next=ww-lr*gg; \
      } else { \
        mm=b1*mm+(one-b1)*gg; vv=b2*vv+(one-b2)*gg*gg; \
        V correctedM=mm/bc1,correctedV=vv/bc2; \
        if(!commit) ok &= VFINITE(U,V,correctedM,limit)&VFINITE(U,V,correctedV,limit)&(U)(correctedV>=SPLAT(V,T,0)); \
        next=ww*(one-lr*wd)-lr*correctedM/(VSQRT(correctedV)+eps); \
      } \
      if(!commit) { \
        ok &= VFINITE(U,V,gg,limit)&VFINITE(U,V,mm,limit)&VFINITE(U,V,vv,limit)&VFINITE(U,V,next,limit); \
        for(int l=0;l<L;l++) if(!ok[l]) return 0; \
      } else { \
        memcpy(w+i,&next,sizeof(next)); \
        if(mode) memcpy(m+i,&mm,sizeof(mm)); \
        if(mode==2) memcpy(v+i,&vv,sizeof(vv)); \
      } \
    } \
  } \
  { \
    const T one=(T)1,lr=(T)dlr,wd=(T)dwd,mom=(T)dmom,b1=(T)db1,b2=(T)db2,eps=(T)deps,bc1=(T)dbc1,bc2=(T)dbc2,scale=(T)dscale,divv=(T)ddiv; \
    for(;i<n;i++){ \
      T ww=w[i],gg=(g[i]/scale)/divv,mm=mode?m[i]:0,vv=mode==2?v[i]:0,next; \
      if(!commit && (!isfinite(ww)||!isfinite(gg))) return 0; \
      if(mode!=2) { gg=gg+wd*ww; if(mode==1){mm=mom*mm+gg;gg=mm;} next=ww-lr*gg; } \
      else { mm=b1*mm+(one-b1)*gg; vv=b2*vv+(one-b2)*gg*gg; \
        T cm=mm/bc1,cv=vv/bc2; if(!commit && (!isfinite(cm)||!isfinite(cv)||cv<0))return 0; \
        next=ww*(one-lr*wd)-lr*cm/(SSQRT(cv)+eps); } \
      if(!commit){if(!isfinite(gg)||!isfinite(mm)||!isfinite(vv)||!isfinite(next))return 0;} \
      else { w[i]=next; if(mode)m[i]=mm; if(mode==2)v[i]=vv; } \
    } \
  } \
  return 1; \
}

#if defined(__x86_64__)
#include <immintrin.h>
typedef float f8 __attribute__((vector_size(32)));
typedef uint32_t u8 __attribute__((vector_size(32)));
typedef double d4 __attribute__((vector_size(32)));
typedef uint64_t q4 __attribute__((vector_size(32)));
typedef float f16 __attribute__((vector_size(64)));
typedef uint32_t u16 __attribute__((vector_size(64)));
typedef double d8 __attribute__((vector_size(64)));
typedef uint64_t q8 __attribute__((vector_size(64)));
#define X2 __attribute__((target("avx2")))
#define X512 __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl")))
#define SQ2F(x) ((f8)_mm256_sqrt_ps((__m256)(x)))
#define SQ2D(x) ((d4)_mm256_sqrt_pd((__m256d)(x)))
#define SQ5F(x) ((f16)_mm512_sqrt_ps((__m512)(x)))
#define SQ5D(x) ((d8)_mm512_sqrt_pd((__m512d)(x)))
KERNEL(X2,nml_opt_avx2_f32,float,f8,u8,8,SQ2F,sqrtf,FLT_MAX)
KERNEL(X2,nml_opt_avx2_f64,double,d4,q4,4,SQ2D,sqrt,DBL_MAX)
KERNEL(X512,nml_opt_avx512_f32,float,f16,u16,16,SQ5F,sqrtf,FLT_MAX)
KERNEL(X512,nml_opt_avx512_f64,double,d8,q8,8,SQ5D,sqrt,DBL_MAX)
#elif defined(__aarch64__)
#include <arm_neon.h>
typedef float f4 __attribute__((vector_size(16)));
typedef uint32_t u4 __attribute__((vector_size(16)));
typedef double d2 __attribute__((vector_size(16)));
typedef uint64_t q2 __attribute__((vector_size(16)));
#define SQNF(x) ((f4)vsqrtq_f32((float32x4_t)(x)))
#define SQND(x) ((d2)vsqrtq_f64((float64x2_t)(x)))
KERNEL(,nml_opt_neon_f32,float,f4,u4,4,SQNF,sqrtf,FLT_MAX)
KERNEL(,nml_opt_neon_f64,double,d2,q2,2,SQND,sqrt,DBL_MAX)
#endif
