/* Diagnostic only. Hold arithmetic, live columns and row count constant.
 * Vary only the distance between row starts. Check every padding cell. */
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

enum { rows=64, repeats=4096 };
static float y[rows*17] __attribute__((aligned(64))), bias[16];

__attribute__((noinline,target("avx512f")))
static void wide(int stride,int width) {
  __mmask16 m=(1U<<width)-1;
  __m512 v=_mm512_maskz_loadu_ps(m,bias);
  for(int i=0;i<rows;i++){
    float *p=y+i*stride;
    __m512 x=_mm512_maskz_loadu_ps(m,p);
    _mm512_mask_storeu_ps(p,m,_mm512_add_ps(x,v));
  }
}

__attribute__((noinline,target("avx2")))
static void narrow(int stride,int width) {
  __m256i m=_mm256_cmpgt_epi32(_mm256_set1_epi32(width),_mm256_setr_epi32(0,1,2,3,4,5,6,7));
  __m256 v=_mm256_maskload_ps(bias,m);
  for(int i=0;i<rows;i++){
    float *p=y+i*stride;
    __m256 x=_mm256_maskload_ps(p,m);
    _mm256_maskstore_ps(p,m,_mm256_add_ps(x,v));
  }
}

static uint64_t stamp(void){
  struct timespec t;
  if(clock_gettime(CLOCK_MONOTONIC,&t))return 0;
  return 1000000000ULL*t.tv_sec+t.tv_nsec;
}

int main(void){
  if(!__builtin_cpu_supports("avx2"))return 77;
  int max=__builtin_cpu_supports("avx512f")?16:8;
  for(int i=0;i<16;i++)bias[i]=i+1;
  puts("lanes,columns,round,packed_ns,vector_stride_ns,vector_plus_one_ns");
  for(int w=8;w<=max;w*=2)for(int n=1;n<=w;n++)for(int rep=-3;rep<18;rep++){
    uint64_t ns[3];
    int pitch[]={n,w,w+1};
    for(int q=0;q<3;q++){
      int j=(q+rep+3)%3;
      memset(y,0,sizeof(y));
      void (*run)(int,int)=w==8?narrow:wide;
      uint64_t start=stamp();
      for(int r=0;r<repeats;r++)run(pitch[j],n);
      ns[j]=stamp()-start;
      for(int r=0;r<rows;r++)for(int p=0;p<pitch[j];p++)
        if(y[r*pitch[j]+p]!=(p<n?(p+1)*repeats:0))return 1;
    }
    if(rep>=0)printf("%d,%d,%d,%lu,%lu,%lu\n",w,n,rep,ns[0],ns[1],ns[2]);
  }
}
