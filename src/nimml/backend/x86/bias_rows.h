/* Disjoint, bounded rows only. Preserve the existing raw overlap semantics
 * by falling back before the first store when either range intersects. */
#ifndef NML_BIAS_ROWS_H
#define NML_BIAS_ROWS_H
#include <stdint.h>
#define W NML_POINTWISE_WIDTH

#if W == 16
typedef __m512 NmlVec;
#define FULL_LOAD _mm512_loadu_ps
#define FULL_ADD _mm512_add_ps
#define FULL_STORE _mm512_storeu_ps
#else
typedef __m256 NmlVec;
#define FULL_LOAD _mm256_loadu_ps
#define FULL_ADD _mm256_add_ps
#define FULL_STORE _mm256_storeu_ps
#endif

static inline int nml_disjoint_rows(const float *matrix,const float *bias,
                                 long long rows,long long cols) {
  if(rows<2 || cols<1 || (uint64_t)rows>UINTPTR_MAX/sizeof(float)/(uint64_t)cols)
    return 0;
  uintptr_t a=(uintptr_t)matrix,b=(uintptr_t)bias;
  return b>=a ? b-a >= (uintptr_t)rows*cols*sizeof(float) : a-b >= (uintptr_t)cols*sizeof(float);
}

static inline int nml_short_rows(const float *matrix,const float *bias,
                                 long long rows,long long cols) {
  return cols<=4*W && nml_disjoint_rows(matrix,bias,rows,cols);
}

#if defined(__x86_64__) && !defined(NML_FREEZE_73) && !defined(NML_FREEZE_74)
#define NML_WIDE_ROWS 1
/* On Clang the paired row loop benefits from folding both inputs into
 * VADDPS memory operands. GCC and the ordered reduction prefer intrinsics.
 * The benchmark flips just this instruction choice for each operation. */
#if defined(__clang__) || defined(NML_ALTERNATE_75)
static inline NmlVec nml_memory_add(NmlVec sum, const float *p) {
  __asm__("vaddps {%1, %0, %0|%0, %0, %1}"
          : "+x"(sum) : "m"(*(const float (*)[W])p));
  return sum;
}
#endif

static inline NmlVec nml_bias_add(NmlVec bias, const float *p) {
#if defined(__clang__) != defined(NML_ALTERNATE_75)
  return nml_memory_add(bias,p);
#else
  return FULL_ADD(FULL_LOAD(p),bias);
#endif
}

/* Tile across independent columns. Each accumulator visits the existing
 * gradient and then every row in order. Specialize the remainder at the
 * call site so the compiler keeps even the short blocks in registers. */
static inline __attribute__((always_inline)) void nml_grad_block(
    float *dst,const float *src,long long rows,long long stride,int vectors) {
  NmlVec acc[8];
  for(int j=0;j<vectors;j++) acc[j]=FULL_LOAD(dst+j*W);
  for(long long r=0;r<rows;r++) {
    const float *row=src+r*stride;
    for(int j=0;j<vectors;j++) {
#if defined(NML_ALTERNATE_75)
      acc[j]=nml_memory_add(acc[j],row+j*W);
#else
      acc[j]=FULL_ADD(acc[j],FULL_LOAD(row+j*W));
#endif
    }
  }
  for(int j=0;j<vectors;j++) FULL_STORE(dst+j*W,acc[j]);
}

static __attribute__((noinline)) void nml_grad_wide(
    float *bias,const float *matrix,long long rows,long long cols) {
  long long j=0;
  for(;cols-j>=8*W;j+=8*W) nml_grad_block(bias+j,matrix+j,rows,cols,8);
  if(cols-j>=4*W) {
    nml_grad_block(bias+j,matrix+j,rows,cols,4);
    j+=4*W;
  }
  int full=(int)((cols-j)/W);
  if(full==3) nml_grad_block(bias+j,matrix+j,rows,cols,3);
  else if(full==2) nml_grad_block(bias+j,matrix+j,rows,cols,2);
  else if(full==1) nml_grad_block(bias+j,matrix+j,rows,cols,1);
  j+=full*W;
  if(j<cols) {
    int rem=(int)(cols-j);
    NML_TAIL_MASK(rem);
    NmlVec last=NML_TAIL_LOAD(bias+j);
    for(long long r=0;r<rows;r++) last=FULL_ADD(last,NML_TAIL_LOAD(matrix+r*cols+j));
    NML_TAIL_STORE(bias+j,last);
  }
}

/* Reuse each bias vector for a pair of rows. The last vector may
 * overlap the previous one, so compute it before the first store.
 * No mask, padding, or out-of-range load even on the last odd row. */
static __attribute__((noinline)) void nml_bias_wide(
    float *matrix,const float *bias,long long rows,long long cols) {
  const long long edge=cols-W;
  NmlVec last=FULL_LOAD(bias+edge);
  long long r=0;
  for(;r+1<rows;r+=2) {
    float *a=matrix+r*cols, *b=a+cols;
    NmlVec x=FULL_ADD(FULL_LOAD(a+edge),last);
    NmlVec y=FULL_ADD(FULL_LOAD(b+edge),last);
    for(long long j=0;j<edge;j+=W) {
      NmlVec v=FULL_LOAD(bias+j);
      FULL_STORE(a+j,nml_bias_add(v,a+j));
      FULL_STORE(b+j,nml_bias_add(v,b+j));
    }
    FULL_STORE(a+edge,x);
    FULL_STORE(b+edge,y);
  }
  if(r<rows) {
    float *a=matrix+r*cols;
    NmlVec x=FULL_ADD(FULL_LOAD(a+edge),last);
    for(long long j=0;j<edge;j+=W)
      FULL_STORE(a+j,FULL_ADD(FULL_LOAD(a+j),FULL_LOAD(bias+j)));
    FULL_STORE(a+edge,x);
  }
}
#endif

/* One masked memory operand on the short, wide AVX-512 gradient.
 * The mask addresses just rem floats. Use the same length for the
 * compiler's memory dependency, no global clobber or pointer casts
 * to a full (possibly out-of-bounds) vector. */
#if W == 16 && defined(__GNUC__) && !defined(__clang__) && !defined(NML_C_BIAS74)
#define BIAS_ADD(sum,p,N) do { \
  if((N)>=2 && rows<=4){ \
    __asm__("vaddps {%1, %0, %0%{%2%}%{z%}|%0%{%2%}%{z%}, %0, %1}" \
      : "+v"(sum) : "m"(*(const float (*)[rem])(p)), "Yk"(m)); \
  }else (sum)=FULL_ADD((sum),NML_TAIL_LOAD(p)); \
} while(0)
#else
#define BIAS_ADD(sum,p,N) ((sum)=FULL_ADD((sum),NML_TAIL_LOAD(p)))
#endif

/* Pack the last complete vector against the right edge, even when it
 * overlaps its neighbour. Read both before writing either one. Shared
 * columns receive identical sums, never a second addition. */
#define ADD_ROWS(N,V,L,load,add,store) do { \
  V v[4]; \
  for(int j=0;j<N;j++)v[j]=load(bias+j*L); \
  V last=load(bias+cols-L); \
  for(long long i=0;i<rows;i++){ \
    float *p=matrix+i*cols; \
    V edge=add(load(p+cols-L),last); \
    for(int j=0;j<N;j++)store(p+j*L,add(load(p+j*L),v[j])); \
    store(p+cols-L,edge); \
  } \
} while(0)

#define BIAS_TILE(N) ADD_ROWS(N,NmlVec,W,FULL_LOAD,FULL_ADD,FULL_STORE)
static inline __attribute__((always_inline)) void nml_bias_tile(
    float *matrix,const float *bias,long long rows,long long cols){
  if(cols<4){
    const float a=bias[0];
    if(cols==1){
      for(long long i=0;i<rows;i++)matrix[i]+=a;
    }else if(cols==2){
      const float b=bias[1];
      for(long long i=0;i<rows;i++){matrix[2*i]+=a;matrix[2*i+1]+=b;}
    }else{
      const float b=bias[1],c=bias[2];
      for(long long i=0;i<rows;i++){matrix[3*i]+=a;matrix[3*i+1]+=b;matrix[3*i+2]+=c;}
    }
    return;
  }
  if(cols<8) ADD_ROWS(1,__m128,4,_mm_loadu_ps,_mm_add_ps,_mm_storeu_ps);
#if W == 16
  else if(cols<16) ADD_ROWS(1,__m256,8,_mm256_loadu_ps,_mm256_add_ps,_mm256_storeu_ps);
#endif
  else if(cols==W) BIAS_TILE(0);
  else if(cols<=2*W) BIAS_TILE(1);
  else if(cols<=3*W) BIAS_TILE(2);
  else BIAS_TILE(3);
}

/* The gradient is a reduction. Keep the accumulators in registers until
 * every row has contributed, in the same order as the reference. */
#define GRAD_TILE(N) do { \
  NmlVec v[4]; \
  for(int j=0;j<N;j++)v[j]=FULL_LOAD(bias+j*W); \
  int rem=(int)cols-N*W; \
  NML_TAIL_MASK(rem); \
  NmlVec last=NML_TAIL_LOAD(bias+N*W); \
  for(long long i=0;i<rows;i++){ \
    const float *p=matrix+i*cols; \
    for(int j=0;j<N;j++)v[j]=FULL_ADD(v[j],FULL_LOAD(p+j*W)); \
    BIAS_ADD(last,p+N*W,N); \
  } \
  for(int j=0;j<N;j++)FULL_STORE(bias+j*W,v[j]); \
  NML_TAIL_STORE(bias+N*W,last); \
} while(0)

static inline __attribute__((always_inline)) void nml_grad_tile(
    float *bias,const float *matrix,long long rows,long long cols){
  if(cols==1){
    float sum=bias[0];
    for(long long i=0;i<rows;i++)sum+=matrix[i];
    bias[0]=sum;
    return;
  }
  if(cols<=W) GRAD_TILE(0);
  else if(cols<=2*W) GRAD_TILE(1);
  else if(cols<=3*W) GRAD_TILE(2);
  else GRAD_TILE(3);
}
#undef GRAD_TILE
#undef ADD_ROWS
#undef BIAS_TILE
#undef BIAS_ADD
#undef FULL_LOAD
#undef FULL_ADD
#undef FULL_STORE
#undef W
#endif
