/* Paired bias tests with one reused output and 16 rotating outputs.
 * Every participant gets identical strides, inputs and number of updates. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void (*op)(float*,const float*,long long,long long);
enum { count=3, width=128, maxRows=64, slots=16 };
static float src[width*maxRows+2], result[slots][width*maxRows+16], reference[slots][width*maxRows+16];
static void *libs[count];

static uint64_t stamp(void){
  struct timespec t;
  if(clock_gettime(CLOCK_MONOTONIC,&t))abort();
  return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
static void run(const char *isa,int grad,int rows,int cols,int ring){
  char name[96];
  op f[count];
  snprintf(name,sizeof(name),"nml_%s_add_bias_rows%s_ps",isa,grad?"_grad":"");
  for(int j=0;j<count;j++){
    f[j]=dlsym(libs[j],name);
    if(!f[j]){fprintf(stderr,"%s\n",dlerror());exit(1);}
  }
  int calls=300000/(rows*cols+32)+100;
  int written=grad?cols:rows*cols;
  for(int r=-2;r<18;r++){
    uint64_t elapsed[count];
    for(int j=0;j<count;j++){
      int v=((r%2?count-1-j:j)+(r+2)/2)%count;
      op fn=f[v];
      for(int k=0;k<ring;k++)memcpy(result[k],src,(written+2)*sizeof(float));
      uint64_t start=stamp();
      for(int q=0;q<calls;q++)fn(result[q&(ring-1)]+1,src+2,rows,cols);
      elapsed[v]=stamp()-start;
      for(int k=0;k<ring;k++){
        if(j==0)memcpy(reference[k],result[k],(written+2)*sizeof(float));
        else if(memcmp(reference[k],result[k],(written+2)*sizeof(float))){
          fprintf(stderr,"mismatch %s %dx%d version %d\n",name,rows,cols,v);exit(1);
        }
      }
    }
    if(r>=0){
      printf("%s,%d,%d,%d,%d,%d,%d",isa,grad,rows,cols,ring,r,calls);
      for(int v=0;v<count;v++)printf(",%lu",elapsed[v]);
      puts("");
    }
  }
}

int main(int argc,char **argv){
  if(argc!=count+1)return 2;
  for(int j=0;j<count;j++){
    libs[j]=dlopen(argv[j+1],RTLD_NOW|RTLD_LOCAL);
    if(!libs[j]){fprintf(stderr,"%s\n",dlerror());return 2;}
  }
  if(!__builtin_cpu_supports("avx2")||!__builtin_cpu_supports("fma"))return 77;
  int wide=__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512dq")&&
           __builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512vl");
  for(size_t i=0;i<sizeof(src)/sizeof(*src);i++)src[i]=((int)(i%41)-19)*0.04123f;
  puts("isa,grad,rows,cols,ring,round,calls,old,intrinsics,production");
  int lengths[]={1,2,3,4,5,7,8,11,15,16,17,23,24,31,32,33,47,48,63,64,65,95,128};
  int heights[]={2,3,4,5,16,64};
  for(int w=0;w<=wide;w++)
    for(int grad=0;grad<2;grad++)
      for(int ring=1;ring<=slots;ring*=slots)
        for(size_t i=0;i<sizeof(heights)/sizeof(*heights);i++)
          for(size_t j=0;j<sizeof(lengths)/sizeof(*lengths);j++)
            run(w?"avx512":"avx2",grad,heights[i],lengths[j],ring);
  return 0;
}
