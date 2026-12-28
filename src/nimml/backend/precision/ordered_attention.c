/*
 * Ordered homogeneous attention microkernels. One score lane = one key;
 * one value lane = one output feature. Each lane preserves the scalar
 * feature/key order, rounds products in T, and never uses FMA or fast-math.
 * No global ISA flags, heap allocations, or reads across a validated tail.
 * Nonfinite score lanes are returned as absent; caller replays the original
 * scaled-dot overflow recovery (including rejection) before using any score.
 */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <limits.h>

#if defined(__FAST_MATH__)
#error "ordered attention requires strict IEEE arithmetic"
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif

#define NML_EXTENDED_ORDER
#include "ordered_step.h"

/* For each fixed-size complete key group compute a vector of independently
 * ordered compensated dots. A nonfinite product/intermediate cannot recover
 * to a finite total by subsequent IEEE additions; final finiteness is enough
 * to select successful lanes. Any failed lane is replayed by the caller.
 */
#define SCORE_BODY(T,V,U,L,D,INDEX,GATHER) do { \
    uint64_t valid=0; T scaleT=(T)scale; \
    INDEX; \
    for(int64_t at=0;at+L<=count;at+=L){ \
        const T *base=k+at*keyStep; V sum={0},corr={0}; \
        for(int p=0;p<D;p++){ \
            V b; GATHER; \
            V product=b*q[p]; STEP(V,U,sum,corr,product); \
        } \
        V res=(sum+corr)*scaleT; \
        for(int l=0;l<L;l++) if(isfinite(res[l])){ \
            out[at+l]=res[l]; valid|=UINT64_C(1)<<(at+l); \
        } \
    } \
    return valid; \
} while(0)
#define SCORE(ATTR,NAME,T,V,U,L,INDEX,GATHER) \
ATTR uint64_t NAME(T *out,const T *q,const T *k,int64_t count,int64_t width, \
                   int64_t keyStep,double scale){ \
    if(count<0 || count>64 || keyStep<width || keyStep>INT32_MAX/(L-1))return 0; \
    switch(width){ \
        case 64: SCORE_BODY(T,V,U,L,64,INDEX,GATHER); \
        case 128: SCORE_BODY(T,V,U,L,128,INDEX,GATHER); \
        default: if(width<16 || width>256)return 0; \
                 SCORE_BODY(T,V,U,L,width,INDEX,GATHER); \
    } \
}

/* Keep several output features in registers through the entire tile.
 * Key order and the rescaling operation match the scalar kernel, including
 * skipping zero weights. Complete groups only, scalar remainder in caller.
 * width is the number of output features (not the key dimension).
 */
#define VALUE(ATTR,NAME,T,V,L) \
ATTR void NAME(T *out,const T *values,const T *weights,int64_t count, \
               int64_t width,int64_t keyStep,double keep){ \
    T keepT=(T)keep; \
    for(int64_t j=0;j+L<=width;j+=L){ \
        V y; memcpy(&y,out+j,sizeof(y)); y*=keepT; \
        for(int64_t t=0;t<count;t++){ \
            T w=weights[t]; if(w==(T)0)continue; \
            V v; memcpy(&v,values+t*keyStep+j,sizeof(v)); \
            V product=v*w; y+=product; \
        } \
        memcpy(out+j,&y,sizeof(y)); \
    } \
}

/* Backward update: each lane is an independent feature. The caller
 * owns whole KV groups and intersects a bounded key tile with its mask.
 * dQ stays in registers across the tile. No horizontal reduction, FMA,
 * atomics, approximate probabilities or padding reads. The scalar tail
 * stays in Nim. Correction pointers are either all nonnull or all null.
 */
#define LOAD(v,p) memcpy(&(v),(p),sizeof(v))
#define STORE(p,v) memcpy((p),&(v),sizeof(v))
#define GRAD_BODY(T,V,U,L,COMP) do { \
    for(int64_t z=0;z+L<=kw;z+=L){ \
        V a,qv,c={0}; LOAD(a,dq+z); LOAD(qv,q+z); \
        if(COMP) LOAD(c,cq+z); \
        for(int64_t t=0;t<count;t++){ \
            if(prob[t]==(T)0)continue; \
            V kv,b,e={0}; LOAD(kv,k+t*kw+z); LOAD(b,dk+t*kw+z); \
            V x=kv*ds[t],y=qv*ds[t]; \
            if(COMP){ LOAD(e,ck+t*kw+z); GRAD_STEP(V,U,a,c,x); GRAD_STEP(V,U,b,e,y); STORE(ck+t*kw+z,e); } \
            else { a+=x; b+=y; } \
            STORE(dk+t*kw+z,b); \
        } \
        STORE(dq+z,a); if(COMP) STORE(cq+z,c); \
    } \
    /* Key-major dV only for the measured favorable geometry classes. \
     * Other widths/ISAs keep the historical feature-major loop. */ \
    if((!COMP && sizeof(T)==8 && L>=4 && vw==64) || (COMP && sizeof(T)==4 && L==16 && vw==128)){ \
        for(int64_t t=0;t<count;t++){ \
            T weight=prob[t]; if(weight==(T)0)continue; \
            for(int64_t z=0;z+L<=vw;z+=L){ \
                V g,b,e={0}; LOAD(g,gy+z); LOAD(b,dv+t*vw+z); V x=g*weight; \
                if(COMP){ LOAD(e,cv+t*vw+z); GRAD_STEP(V,U,b,e,x); STORE(cv+t*vw+z,e); } \
                else b+=x; \
                STORE(dv+t*vw+z,b); \
            } \
        } \
    }else{ \
        for(int64_t z=0;z+L<=vw;z+=L){ \
            V g; LOAD(g,gy+z); \
            for(int64_t t=0;t<count;t++){ \
                if(prob[t]==(T)0)continue; \
                V b,e={0}; LOAD(b,dv+t*vw+z); V x=g*prob[t]; \
                if(COMP){ LOAD(e,cv+t*vw+z); GRAD_STEP(V,U,b,e,x); STORE(cv+t*vw+z,e); } \
                else b+=x; \
                STORE(dv+t*vw+z,b); \
            } \
        } \
    } \
} while(0)
#define GRAD(A,NAME,T,V,U,L) \
A void NAME(T*dq,T*dk,T*dv,T*cq,T*ck,T*cv,const T*q,const T*k,const T*gy, \
            const T*prob,const T*ds,int64_t count,int64_t kw,int64_t vw){ \
    if(cq){ GRAD_BODY(T,V,U,L,1); } else { GRAD_BODY(T,V,U,L,0); } \
}

/* Split backward: a query owner visits its keys in the original order;
 * a KV owner visits every contributing head/query in the original order.
 * Keep dK/dV and their Neumaier corrections in registers until completion
 * of the entire key. No correction arrays, cross-thread floating writes,
 * or horizontal reassociation. Masked/underflowed p skips even the ds read.
 */
#define SCALAR_STEP(T,sum,corr,x) do { \
    T prev=(sum), t=prev+(x); \
    if(fabs((double)prev)>=fabs((double)(x))) (corr)+=(prev-t)+(x); \
    else (corr)+=((x)-t)+prev; \
    (sum)=t; \
} while(0)

#define QUERY_BODY(T,V,U,L,COMP) do { \
    int64_t z=0; \
    for(;z+L<=kw;z+=L){ \
        V a,c={0}; LOAD(a,dq+z); if(COMP)LOAD(c,cq+z); \
        for(int64_t t=0;t<count;t++){ \
            if(prob[t]==(T)0)continue; \
            V b; LOAD(b,k+t*kw+z); V x=b*ds[t]; \
            if(COMP){ GRAD_STEP(V,U,a,c,x); }else a+=x; \
        } \
        STORE(dq+z,a); if(COMP)STORE(cq+z,c); \
    } \
    for(;z<kw;z++){ \
        T a=dq[z],c=COMP?cq[z]:(T)0; \
        for(int64_t t=0;t<count;t++){ \
            if(prob[t]==(T)0)continue; T x=k[t*kw+z]*ds[t]; \
            if(COMP){ SCALAR_STEP(T,a,c,x); }else a+=x; \
        } \
        dq[z]=a; if(COMP)cq[z]=c; \
    } \
} while(0)
#define QUERY_GRAD(A,NAME,T,V,U,L) \
A void NAME(T*dq,T*cq,const T*k,const T*prob,const T*ds,int64_t count,int64_t kw){ \
    if(cq){ QUERY_BODY(T,V,U,L,1); }else{ QUERY_BODY(T,V,U,L,0); } \
}

/* Row-major staging keeps producers contiguous. The consumer stride is
 * bounded by one wave; skip the mask's excluded query interval rather than
 * walking the whole causal/window triangle. q is a contiguous snapshot; gy has contiguous features with independent
 * head/token strides (or caller-selected legacy fallback). One call owns exactly one key. */
#define KV_REDUCE(T,V,U,L,COMP,DEST,SRC,WIDTH,WEIGHT,HEADSTEP,ROWSTEP) do { \
    int64_t z=0; \
    for(;z+L<=WIDTH;z+=L){ \
        V a={0},c={0}; \
        for(int64_t h=0;h<nrows;h+=queries) \
            for(int64_t r=h+first;r<h+last;r++){ \
                if(prob[r*step]==(T)0)continue; \
                V b; LOAD(b,SRC+(h/queries)*HEADSTEP+(r-h)*ROWSTEP+z); V x=b*WEIGHT[r*step]; \
                if(COMP){ ORDERED_STEP(ORDER_PORTABLE,V,U,a,c,x); }else a+=x; \
            } \
        if(COMP)a+=c; STORE(DEST+z,a); \
    } \
    for(;z<WIDTH;z++){ \
        T a=0,c=0; \
        for(int64_t h=0;h<nrows;h+=queries) \
            for(int64_t r=h+first;r<h+last;r++){ \
                if(prob[r*step]==(T)0)continue; T x=SRC[(h/queries)*HEADSTEP+(r-h)*ROWSTEP+z]*WEIGHT[r*step]; \
                if(COMP){ SCALAR_STEP(T,a,c,x); }else a+=x; \
            } \
        DEST[z]=COMP?a+c:a; \
    } \
} while(0)
#define KV_GRAD(A,NAME,T,V,U,L) \
A void NAME(T*dk,T*dv,const T*q,const T*gy,const T*prob,const T*ds, \
            int64_t nrows,int64_t kw,int64_t vw,int64_t step,int64_t queries, \
            int64_t first,int64_t last,int64_t gyHeadStep,int64_t gyRowStep,int comp){ \
    if(comp){ KV_REDUCE(T,V,U,L,1,dk,q,kw,ds,(queries*kw),kw); KV_REDUCE(T,V,U,L,1,dv,gy,vw,prob,gyHeadStep,gyRowStep); } \
    else{ KV_REDUCE(T,V,U,L,0,dk,q,kw,ds,(queries*kw),kw); KV_REDUCE(T,V,U,L,0,dv,gy,vw,prob,gyHeadStep,gyRowStep); } \
}

/* Compact panels contain only the visible query interval of each head.
 * The source head stride is still that of the original tensor; using the
 * compact query length as the physical stride would be incorrect for GQA. */
#define KV_COMPACT_GRAD(A,NAME,T,V,U,L) \
A void NAME(T*dk,T*dv,const T*q,const T*gy,const T*prob,const T*ds, \
            int64_t nrows,int64_t kw,int64_t vw,int64_t step,int64_t queries, \
            int64_t qHeadStep,int64_t gyHeadStep,int64_t gyRowStep,int comp){ \
    const int64_t first=0,last=queries; \
    if(comp){ KV_REDUCE(T,V,U,L,1,dk,q,kw,ds,qHeadStep,kw); KV_REDUCE(T,V,U,L,1,dv,gy,vw,prob,gyHeadStep,gyRowStep); } \
    else{ KV_REDUCE(T,V,U,L,0,dk,q,kw,ds,qHeadStep,kw); KV_REDUCE(T,V,U,L,0,dv,gy,vw,prob,gyHeadStep,gyRowStep); } \
}

/* Pair-owned keys: the probabilities are adjacent, and the same Q/gy
 * load serves both independent ordered accumulators. The union of the
 * two mask intervals is safe because each lane independently skips p=0,
 * including its ds read. No read of a nonexistent second key (caller
 * uses the one-key kernel for an odd tail). */
#define KV_PAIR_REDUCE(T,V,U,L,COMP,DEST,SRC,WIDTH,WEIGHT,HEADSTEP,ROWSTEP) do { \
    int64_t z=0; \
    for(;z+L<=WIDTH;z+=L){ \
        V a={0},b={0},ca={0},cb={0}; \
        for(int64_t h=0;h<nrows;h+=queries){ \
            const T *src=SRC+(h/queries)*HEADSTEP+z; \
            for(int64_t r=h+first;r<h+last;r++){ \
                int64_t at=r*2; T p0=prob[at],p1=prob[at+1]; \
                if(p0==(T)0 && p1==(T)0)continue; \
                V x; LOAD(x,src+(r-h)*ROWSTEP); \
                if(p0!=(T)0){ V y=x*WEIGHT[at]; if(COMP){ GRAD_STEP(V,U,a,ca,y); }else a+=y; } \
                if(p1!=(T)0){ V y=x*WEIGHT[at+1]; if(COMP){ GRAD_STEP(V,U,b,cb,y); }else b+=y; } \
            } \
        } \
        if(COMP){a+=ca;b+=cb;} STORE(DEST+z,a); STORE(DEST+WIDTH+z,b); \
    } \
    for(;z<WIDTH;z++){ \
        T a=0,b=0,ca=0,cb=0; \
        for(int64_t h=0;h<nrows;h+=queries) \
            for(int64_t r=h+first;r<h+last;r++){ \
                int64_t at=r*2; T p0=prob[at],p1=prob[at+1]; \
                if(p0==(T)0 && p1==(T)0)continue; \
                T x=SRC[(h/queries)*HEADSTEP+(r-h)*ROWSTEP+z]; \
                if(p0!=(T)0){ T y=x*WEIGHT[at]; if(COMP){SCALAR_STEP(T,a,ca,y);}else a+=y; } \
                if(p1!=(T)0){ T y=x*WEIGHT[at+1]; if(COMP){SCALAR_STEP(T,b,cb,y);}else b+=y; } \
            } \
        DEST[z]=COMP?a+ca:a; DEST[WIDTH+z]=COMP?b+cb:b; \
    } \
} while(0)
#define KV_PAIR_GRAD(A,NAME,T,V,U,L) \
A void NAME(T*dk,T*dv,const T*q,const T*gy,const T*prob,const T*ds, \
            int64_t nrows,int64_t kw,int64_t vw,int64_t step,int64_t queries, \
            int64_t first,int64_t last,int64_t gyHeadStep,int64_t gyRowStep,int comp){ \
    (void)step; /* complete packed pair: fixed stride of two weights */ \
    if(comp){ KV_PAIR_REDUCE(T,V,U,L,1,dk,q,kw,ds,(queries*kw),kw); KV_PAIR_REDUCE(T,V,U,L,1,dv,gy,vw,prob,gyHeadStep,gyRowStep); } \
    else{ KV_PAIR_REDUCE(T,V,U,L,0,dk,q,kw,ds,(queries*kw),kw); KV_PAIR_REDUCE(T,V,U,L,0,dv,gy,vw,prob,gyHeadStep,gyRowStep); } \
}

#define KV_COMPACT_PAIR_GRAD(A,NAME,T,V,U,L) \
A void NAME(T*dk,T*dv,const T*q,const T*gy,const T*prob,const T*ds, \
            int64_t nrows,int64_t kw,int64_t vw,int64_t step,int64_t queries, \
            int64_t qHeadStep,int64_t gyHeadStep,int64_t gyRowStep,int comp){ \
    (void)step; const int64_t first=0,last=queries; \
    if(comp){ KV_PAIR_REDUCE(T,V,U,L,1,dk,q,kw,ds,qHeadStep,kw); KV_PAIR_REDUCE(T,V,U,L,1,dv,gy,vw,prob,gyHeadStep,gyRowStep); } \
    else{ KV_PAIR_REDUCE(T,V,U,L,0,dk,q,kw,ds,qHeadStep,kw); KV_PAIR_REDUCE(T,V,U,L,0,dv,gy,vw,prob,gyHeadStep,gyRowStep); } \
}

/* Ordered row reductions for projection bias and grouped embedding
 * scatter. Each feature is independent; indices == NULL means dense
 * source rows. Caller validates every index and handles scalar tails,
 * strided features and overflow replay for bias reductions.
 * Reuse each row index across up to four adjacent feature vectors.
 * Each accumulator still visits every row in the original order. */
#define ROW_TILE(T,V,U,L,N) \
    for(;width-z>=(N)*L;z+=(N)*L){ \
        V sum[N]={{0}},corr[N]={{0}}; \
        if(add)for(int j=0;j<N;j++)LOAD(sum[j],out+z+j*L); \
        for(int64_t i=0;i<count;i++){ \
            const T *p=src+(indices?indices[i]:i)*step+z; \
            for(int j=0;j<N;j++){ V x; LOAD(x,p+j*L); STEP(V,U,sum[j],corr[j],x); } \
        } \
        for(int j=0;j<N;j++){ V res=sum[j]+corr[j]; STORE(out+z+j*L,res); } \
    }
#if defined(NML_FREEZE_73) || defined(NML_OLD_ROWS74)
#define ROW_WIDE(T,V,U,L)
#else
#define ROW_WIDE(T,V,U,L) if(sizeof(V)==64){ ROW_TILE(T,V,U,L,4) ROW_TILE(T,V,U,L,2) }
#endif
#define ROWS(A,NAME,T,V,U,L) \
A void NAME(T*out,const T*src,const int64_t*indices,int64_t count, \
            int64_t width,int64_t step,int add){ \
    int64_t z=0; \
    ROW_WIDE(T,V,U,L) \
    ROW_TILE(T,V,U,L,1) \
}

#if defined(__x86_64__)
#include <immintrin.h>
typedef float f8 __attribute__((vector_size(32)));
typedef uint32_t u8 __attribute__((vector_size(32)));
typedef double d4 __attribute__((vector_size(32)));
typedef uint64_t u4 __attribute__((vector_size(32)));
typedef float f16 __attribute__((vector_size(64)));
typedef uint32_t u16 __attribute__((vector_size(64)));
typedef double d8 __attribute__((vector_size(64)));
typedef uint64_t ud8 __attribute__((vector_size(64)));
#define A2 __attribute__((target("avx2")))
#define A5 __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl")))
/* Load complete contiguous feature stripes from each key and transpose
 * in register microtiles. This avoids one expensive gather per feature.
 * The last 0..C-1 features are read one column at a time. This covers
 * e.g. widths 28, 30 and 34 without loading padding or the following key.
 * Every column is accumulated in original feature order.
 */
static inline A2 __attribute__((always_inline)) void trans4d(const double *base,int64_t step,d4 *o) {
    __m256d a=_mm256_loadu_pd(base),b=_mm256_loadu_pd(base+step),
      c=_mm256_loadu_pd(base+2*step),d=_mm256_loadu_pd(base+3*step);
    __m256d t0=_mm256_unpacklo_pd(a,b),t1=_mm256_unpackhi_pd(a,b),
      t2=_mm256_unpacklo_pd(c,d),t3=_mm256_unpackhi_pd(c,d);
    o[0]=(d4)_mm256_permute2f128_pd(t0,t2,0x20);
    o[1]=(d4)_mm256_permute2f128_pd(t1,t3,0x20);
    o[2]=(d4)_mm256_permute2f128_pd(t0,t2,0x31);
    o[3]=(d4)_mm256_permute2f128_pd(t1,t3,0x31);
}
static inline A2 __attribute__((always_inline)) void trans8f(const float *base,int64_t step,f8 *o) {
    __m256 a=_mm256_loadu_ps(base),b=_mm256_loadu_ps(base+step),
    c=_mm256_loadu_ps(base+2*step),d=_mm256_loadu_ps(base+3*step),
    e=_mm256_loadu_ps(base+4*step),f=_mm256_loadu_ps(base+5*step),
    g=_mm256_loadu_ps(base+6*step),h=_mm256_loadu_ps(base+7*step);
    __m256 t0=_mm256_unpacklo_ps(a,b),t1=_mm256_unpackhi_ps(a,b),
    t2=_mm256_unpacklo_ps(c,d),t3=_mm256_unpackhi_ps(c,d),
    t4=_mm256_unpacklo_ps(e,f),t5=_mm256_unpackhi_ps(e,f),
    t6=_mm256_unpacklo_ps(g,h),t7=_mm256_unpackhi_ps(g,h);
    __m256 s0=_mm256_shuffle_ps(t0,t2,0x44),s1=_mm256_shuffle_ps(t0,t2,0xee),
    s2=_mm256_shuffle_ps(t1,t3,0x44),s3=_mm256_shuffle_ps(t1,t3,0xee),
    s4=_mm256_shuffle_ps(t4,t6,0x44),s5=_mm256_shuffle_ps(t4,t6,0xee),
    s6=_mm256_shuffle_ps(t5,t7,0x44),s7=_mm256_shuffle_ps(t5,t7,0xee);
    o[0]=(f8)_mm256_permute2f128_ps(s0,s4,0x20);
    o[1]=(f8)_mm256_permute2f128_ps(s1,s5,0x20);
    o[2]=(f8)_mm256_permute2f128_ps(s2,s6,0x20);
    o[3]=(f8)_mm256_permute2f128_ps(s3,s7,0x20);
    o[4]=(f8)_mm256_permute2f128_ps(s0,s4,0x31);
    o[5]=(f8)_mm256_permute2f128_ps(s1,s5,0x31);
    o[6]=(f8)_mm256_permute2f128_ps(s2,s6,0x31);
    o[7]=(f8)_mm256_permute2f128_ps(s3,s7,0x31);
}
static inline A5 __attribute__((always_inline)) void trans8d(const double *base,int64_t step,d8 *o) {
    d4 lo[4],hi[4];trans4d(base,step,lo);trans4d(base+4*step,step,hi);
    for(int j=0;j<4;j++)o[j]=(d8)_mm512_insertf64x4(_mm512_castpd256_pd512((__m256d)lo[j]),(__m256d)hi[j],1);
}
static inline A5 __attribute__((always_inline)) void trans16f(const float *base,int64_t step,f16 *o) {
    f8 lo[8],hi[8];trans8f(base,step,lo);trans8f(base+8*step,step,hi);
    for(int j=0;j<8;j++)o[j]=(f16)_mm512_insertf32x8(_mm512_castps256_ps512((__m256)lo[j]),(__m256)hi[j],1);
}
#define TRANS_SCORE(A,NAME,T,V,U,L,C,TRANS) \
A uint64_t NAME(T *out,const T*q,const T*k,int64_t count,int64_t width,int64_t step,double scale){ \
 if(count<0||count>64||width<16||width>256||step<width||step>INT32_MAX/(L-1))return 0; \
 uint64_t valid=0; \
 for(int64_t at=0;at+L<=count;at+=L){ V sum={0},corr={0}; \
  const T *base=k+at*step; \
  int64_t p=0; \
  for(;p+C<=width;p+=C){ V cols[C]; TRANS(base+p,step,cols); \
    for(int j=0;j<C;j++){ V prod=cols[j]*q[p+j];STEP(V,U,sum,corr,prod); } \
  } \
  for(;p<width;p++){ V col; \
    for(int l=0;l<L;l++) col[l]=base[l*step+p]; \
    V prod=col*q[p];STEP(V,U,sum,corr,prod); \
  } \
  V res=(sum+corr)*(T)scale; \
  for(int l=0;l<L;l++)if(isfinite(res[l])){out[at+l]=res[l];valid|=UINT64_C(1)<<(at+l);} \
 } return valid; }
TRANS_SCORE(A2,nml_attn_scores_avx2_f32,float,f8,u8,8,8,trans8f)
TRANS_SCORE(A2,nml_attn_scores_avx2_f64,double,d4,u4,4,4,trans4d)
TRANS_SCORE(A5,nml_attn_scores_avx512_f32,float,f16,u16,16,8,trans16f)
TRANS_SCORE(A5,nml_attn_scores_avx512_f64,double,d8,ud8,8,4,trans8d)
VALUE(A2,nml_attn_values_avx2_f32,float,f8,8)
GRAD(A2,nml_attn_grad_avx2_f32,float,f8,u8,8)
QUERY_GRAD(A2,nml_attn_query_grad_avx2_f32,float,f8,u8,8)
KV_GRAD(A2,nml_attn_kv_grad_avx2_f32,float,f8,u8,8)
KV_COMPACT_GRAD(A2,nml_attn_kv_compact_grad_avx2_f32,float,f8,u8,8)
KV_PAIR_GRAD(A2,nml_attn_kv_pair_grad_avx2_f32,float,f8,u8,8)
KV_COMPACT_PAIR_GRAD(A2,nml_attn_kv_compact_pair_grad_avx2_f32,float,f8,u8,8)
ROWS(A2,nml_grad_rows_avx2_f32,float,f8,u8,8)
VALUE(A2,nml_attn_values_avx2_f64,double,d4,4)
GRAD(A2,nml_attn_grad_avx2_f64,double,d4,u4,4)
QUERY_GRAD(A2,nml_attn_query_grad_avx2_f64,double,d4,u4,4)
KV_GRAD(A2,nml_attn_kv_grad_avx2_f64,double,d4,u4,4)
KV_COMPACT_GRAD(A2,nml_attn_kv_compact_grad_avx2_f64,double,d4,u4,4)
KV_PAIR_GRAD(A2,nml_attn_kv_pair_grad_avx2_f64,double,d4,u4,4)
KV_COMPACT_PAIR_GRAD(A2,nml_attn_kv_compact_pair_grad_avx2_f64,double,d4,u4,4)
ROWS(A2,nml_grad_rows_avx2_f64,double,d4,u4,4)
VALUE(A5,nml_attn_values_avx512_f32,float,f16,16)
GRAD(A5,nml_attn_grad_avx512_f32,float,f16,u16,16)
QUERY_GRAD(A5,nml_attn_query_grad_avx512_f32,float,f16,u16,16)
KV_GRAD(A5,nml_attn_kv_grad_avx512_f32,float,f16,u16,16)
KV_COMPACT_GRAD(A5,nml_attn_kv_compact_grad_avx512_f32,float,f16,u16,16)
KV_PAIR_GRAD(A5,nml_attn_kv_pair_grad_avx512_f32,float,f16,u16,16)
KV_COMPACT_PAIR_GRAD(A5,nml_attn_kv_compact_pair_grad_avx512_f32,float,f16,u16,16)
ROWS(A5,nml_grad_rows_avx512_f32,float,f16,u16,16)
VALUE(A5,nml_attn_values_avx512_f64,double,d8,8)
GRAD(A5,nml_attn_grad_avx512_f64,double,d8,ud8,8)
QUERY_GRAD(A5,nml_attn_query_grad_avx512_f64,double,d8,ud8,8)
KV_GRAD(A5,nml_attn_kv_grad_avx512_f64,double,d8,ud8,8)
KV_COMPACT_GRAD(A5,nml_attn_kv_compact_grad_avx512_f64,double,d8,ud8,8)
KV_PAIR_GRAD(A5,nml_attn_kv_pair_grad_avx512_f64,double,d8,ud8,8)
KV_COMPACT_PAIR_GRAD(A5,nml_attn_kv_compact_pair_grad_avx512_f64,double,d8,ud8,8)
ROWS(A5,nml_grad_rows_avx512_f64,double,d8,ud8,8)
#elif defined(__aarch64__)
typedef float f4 __attribute__((vector_size(16)));
typedef uint32_t u4 __attribute__((vector_size(16)));
typedef double d2 __attribute__((vector_size(16)));
typedef uint64_t u2 __attribute__((vector_size(16)));
#define EMPTY_INDEX (void)0
#define G4 for(int l=0;l<4;l++) b[l]=base[l*keyStep+p]
#define G2 for(int l=0;l<2;l++) b[l]=base[l*keyStep+p]
SCORE(,nml_attn_scores_neon_f32,float,f4,u4,4,EMPTY_INDEX,G4)
SCORE(,nml_attn_scores_neon_f64,double,d2,u2,2,EMPTY_INDEX,G2)
VALUE(,nml_attn_values_neon_f32,float,f4,4)
GRAD(,nml_attn_grad_neon_f32,float,f4,u4,4)
QUERY_GRAD(,nml_attn_query_grad_neon_f32,float,f4,u4,4)
KV_GRAD(,nml_attn_kv_grad_neon_f32,float,f4,u4,4)
KV_COMPACT_GRAD(,nml_attn_kv_compact_grad_neon_f32,float,f4,u4,4)
KV_PAIR_GRAD(,nml_attn_kv_pair_grad_neon_f32,float,f4,u4,4)
KV_COMPACT_PAIR_GRAD(,nml_attn_kv_compact_pair_grad_neon_f32,float,f4,u4,4)
ROWS(,nml_grad_rows_neon_f32,float,f4,u4,4)
VALUE(,nml_attn_values_neon_f64,double,d2,2)
GRAD(,nml_attn_grad_neon_f64,double,d2,u2,2)
QUERY_GRAD(,nml_attn_query_grad_neon_f64,double,d2,u2,2)
KV_GRAD(,nml_attn_kv_grad_neon_f64,double,d2,u2,2)
KV_COMPACT_GRAD(,nml_attn_kv_compact_grad_neon_f64,double,d2,u2,2)
KV_PAIR_GRAD(,nml_attn_kv_pair_grad_neon_f64,double,d2,u2,2)
KV_COMPACT_PAIR_GRAD(,nml_attn_kv_compact_pair_grad_neon_f64,double,d2,u2,2)
ROWS(,nml_grad_rows_neon_f64,double,d2,u2,2)
#endif

/* Partial score groups: 128-bit lanes on both x86-64 and AArch64.
 * Replicate the final valid row in inactive lanes; never read padding or
 * a nonexistent key. Each lane uses the same ordered Neumaier products.
 * Smaller vector width avoids paying a full 256/512-bit transpose for
 * a causal remainder. The caller still replays nonfinite lanes. */
#if defined(__x86_64__) || defined(__aarch64__)
typedef float tailf __attribute__((vector_size(16)));
typedef uint32_t tailu __attribute__((vector_size(16)));
typedef double taild __attribute__((vector_size(16)));
typedef uint64_t tailud __attribute__((vector_size(16)));
#if defined(__x86_64__)
static inline void tailtransf(const float *a,const float *b,const float *c,const float *d,tailf *o) {
    __m128 x=_mm_loadu_ps(a),y=_mm_loadu_ps(b),z=_mm_loadu_ps(c),w=_mm_loadu_ps(d);
    _MM_TRANSPOSE4_PS(x,y,z,w);
    o[0]=(tailf)x;o[1]=(tailf)y;o[2]=(tailf)z;o[3]=(tailf)w;
}
static inline void tailtransd(const double *a,const double *b,taild *o) {
    __m128d x=_mm_loadu_pd(a),y=_mm_loadu_pd(b);
    o[0]=(taild)_mm_unpacklo_pd(x,y);o[1]=(taild)_mm_unpackhi_pd(x,y);
}
#else
static inline void tailtransf(const float *a,const float *b,const float *c,const float *d,tailf *o) {
    for(int j=0;j<4;j++)o[j]=(tailf){a[j],b[j],c[j],d[j]};
}
static inline void tailtransd(const double *a,const double *b,taild *o) {
    for(int j=0;j<2;j++)o[j]=(taild){a[j],b[j]};
}
#endif
#define TAIL_SCORE(NAME,T,V,U,L,TRANS) \
uint64_t NAME(T *out,const T *q,const T *k,int64_t count,int64_t width,int64_t step,double scale) { \
    if(count<=0||count>64||width<16||width>256||step<width||step>INT32_MAX/(L-1))return 0; \
    uint64_t valid=0; \
    for(int64_t at=0;at<count;at+=L){ \
        int live=(int)(count-at);if(live>L)live=L; \
        const T *row[L]; \
        for(int l=0;l<L;l++)row[l]=k+(at+(l<live?l:live-1))*step; \
        V sum={0},corr={0}; \
        int p=0; \
        for(;p+L<=width;p+=L){ \
            V cols[L];TRANS; \
            for(int j=0;j<L;j++){V prod=cols[j]*q[p+j];STEP(V,U,sum,corr,prod);} \
        } \
        for(;p<width;p++){ \
            V col; \
            for(int l=0;l<L;l++)col[l]=row[l][p]; \
            V prod=col*q[p];STEP(V,U,sum,corr,prod); \
        } \
        V res=(sum+corr)*(T)scale; \
        for(int l=0;l<live;l++)if(isfinite(res[l])){ \
            out[at+l]=res[l];valid|=UINT64_C(1)<<(at+l); \
        } \
    } \
    return valid; \
}
TAIL_SCORE(nml_attn_scores_tail_f32,float,tailf,tailu,4,tailtransf(row[0]+p,row[1]+p,row[2]+p,row[3]+p,cols))
TAIL_SCORE(nml_attn_scores_tail_f64,double,taild,tailud,2,tailtransd(row[0]+p,row[1]+p,cols))
#endif
