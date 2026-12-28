/* Linux/x86-64. Load three builds of the real entry points in isolation.
 * Rotate all six execution orders. Resolve symbols outside timed loops. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <fenv.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cpuid.h>

typedef int64_t I;
enum { rows=32, cap=rows*256 };
static void *libs[3];
static int64_t idx[rows];
static uint16_t halfs[cap],bf[cap];
static float xf[cap],yf[cap];
static double xd[cap],yd[cap];
typedef union { float f[6][cap]; double d[6][cap]; } Results;
static Results out[3];
static uint64_t bits[3], elapsed[3];
static int orders[][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};

static uint64_t now(void){
  struct timespec t;
  if(clock_gettime(CLOCK_MONOTONIC,&t)) abort();
  return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
static void *resolve(int i,const char *sym){
  void *p=dlsym(libs[i],sym);
  if(!p){fprintf(stderr,"%s\n",dlerror());exit(1);}
  return p;
}
static void report(const char *sym,const char *group,int n,int r,int repeat){
  for(int j=1;j<3;j++)
    if(bits[j]!=bits[0] || memcmp(&out[0],&out[j],sizeof(Results))){
      fprintf(stderr,"mismatch %s %s %d variant %d\n",sym,group,n,j);
      exit(1);
    }
  if(r>=0)printf("%s,%s,%d,%d,%d,%lu,%lu,%lu\n",sym,group,n,r,repeat,
                  elapsed[0],elapsed[1],elapsed[2]);
}
#define MEASURE(sym,group,n,iters,type,call) do { \
  int iterations=(iters); \
  for(int round=-2;round<18;round++){ \
    memset(out,0,sizeof(out)); memset(bits,0,sizeof(bits)); \
    for(int ord=0;ord<3;ord++){ \
      int v=orders[(round+6)%6][ord]; \
      type fn=resolve(v,sym); \
      uint64_t start=now(); \
      for(int rep=0;rep<iterations;rep++){ call; } \
      elapsed[v]=now()-start; \
    } \
    report(sym,group,n,round,iterations); \
  } \
} while(0)

#define ATTENTION(T,suffix,x,y) do { \
  typedef void (*reduce)(T*,const T*,const I*,I,I,I,int); \
  typedef uint64_t (*score)(T*,const T*,const T*,I,I,I,double); \
  typedef void (*query)(T*,T*,const T*,const T*,const T*,I,I); \
  typedef void (*grad)(T*,T*,T*,T*,T*,T*,const T*,const T*,const T*,const T*,const T*,I,I,I); \
  typedef void (*kv)(T*,T*,const T*,const T*,const T*,const T*,I,I,I,I,I,I,I,I,I,int); \
  typedef void (*compactkv)(T*,T*,const T*,const T*,const T*,const T*,I,I,I,I,I,I,I,I,int); \
  for(int n=16;n<=128;n*=2){ \
    int reps=60000/n; \
    MEASURE("nml_grad_rows_avx512_" suffix,"dense",n,reps,reduce,fn(O(0),x,NULL,rows,n,n,0)); \
    MEASURE("nml_grad_rows_avx512_" suffix,"index",n,reps,reduce,fn(O(0),x,idx,rows,n,n,1)); \
    MEASURE("nml_attn_scores_avx512_" suffix,"dot",n,reps,score,bits[v]=fn(O(0),x,y,rows,n,n,0.125)); \
    if(bits[0]!=UINT32_MAX)abort(); \
    MEASURE("nml_attn_query_grad_avx512_" suffix,"query",n,reps,query,fn(O(0),O(1),x,y,y+128,rows,n)); \
    MEASURE("nml_attn_grad_avx512_" suffix,"grad",n,reps,grad, \
            fn(O(0),O(1),O(2),O(3),O(4),O(5),x,y,x+64,y+32,x+128,rows,n,n)); \
    MEASURE("nml_attn_kv_grad_avx512_" suffix,"kv",n,reps,kv,fn(O(0),O(1),x,y,x,y,rows,n,n,1,rows,0,rows,n*rows,n,1)); \
    MEASURE("nml_attn_kv_pair_grad_avx512_" suffix,"pair",n,reps,kv,fn(O(0),O(1),x,y,x,y,rows,n,n,2,rows,0,rows,n*rows,n,1)); \
    MEASURE("nml_attn_kv_compact_grad_avx512_" suffix,"compact",n,reps,compactkv,fn(O(0),O(1),x,y,x,y,rows,n,n,1,rows,n*rows,n*rows,n,1)); \
    MEASURE("nml_attn_kv_compact_pair_grad_avx512_" suffix,"compactpair",n,reps,compactkv,fn(O(0),O(1),x,y,x,y,rows,n,n,2,rows,n*rows,n*rows,n,1)); \
  } \
} while(0)

static void reductions(int f16c){
#define O(i) out[v].f[i]
  ATTENTION(float,"f32",xf,yf);
#undef O
#define O(i) out[v].d[i]
  ATTENTION(double,"f64",xd,yd);
#undef O
  typedef uint64_t (*contract)(float*,const void*,const void*,I,I,I,I,I,I,I,int,int,int,int,int);
  for(int k=16;k<=256;k*=2){
    for(int kind=1;kind<=2;kind++){
      const char *sym=kind==1 && f16c?"nml_compact_avx512h":"nml_compact_avx512";
      const uint16_t *src=kind==1?halfs:bf;
      for(int comp=0;comp<=1;comp++){
        const char *tag=kind==1?(comp?"fp16":"fast16"):(comp?"bf16":"fastbf");
        MEASURE(sym,tag,k,40000/k,contract,
            bits[v]=fn(out[v].f[0],src,src,k,k,1,16,1,16,1,4,kind,kind,0,comp));
        if(bits[0]!=UINT64_MAX)abort();
      }
    }
  }
}

typedef void (*binary)(float*,const float*,const float*,long long);
typedef void (*scale)(float*,const float*,float,long long);
typedef void (*bias)(float*,const float*,long long,long long);
static const char *ops[]={"add","sub","mul","scale","add_bias_rows","add_bias_rows_grad"};
/* Do not rely on ASan to see assembler memory operands. Give each
 * buffer a hard right edge and compare the complete live destination. */
static float *edge(void){
  long ps=sysconf(_SC_PAGESIZE);
  if(ps<4096)abort();
  char *p=mmap(NULL,2*ps,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  if(p==MAP_FAILED || mprotect(p+ps,ps,PROT_NONE))abort();
  return (float*)(p+ps);
}

static void boundaries(const char *isa,int w){
  float *a=edge(),*b=edge(),*d=edge(),want[512];
  int checked=0;
  for(int n=0;n<=4*w+1;n++){
    for(int h=1;h<=5;h++){
      int size=h*n;
      for(int op=0;op<6;op++){
        if(op<4 && h!=1)continue;
        int written=op==4?size:n;
        char sym[96];snprintf(sym,sizeof(sym),"nml_%s_%s_ps",isa,ops[op]);
        for(int i=1;i<=size+1;i++){a[-i]=i/11.f; b[-i]=(i%13-10)/3.f;}
        for(int v=0;v<3;v++){
          float *y=d-written;
          for(int i=-1;i<written;i++)y[i]=want[i+1]=(i%23-17)/13.f;
          void *f=resolve(v,sym);
          if(op<3){
            ((binary)f)(y,a-n,b-n,n);
            for(int i=0;i<n;i++){
              float x=a[i-n],z=b[i-n];
              want[i+1]=op==0?x+z:op==1?x-z:x*z;
            }
          }else if(op==3){
            feclearexcept(FE_ALL_EXCEPT);
            ((scale)f)(y,a-n,INFINITY,n);
            if(fetestexcept(FE_INVALID)){fprintf(stderr,"%s inactive product n=%d variant=%d\n",sym,n,v);exit(1);}
            for(int i=0;i<n;i++)want[i+1]=INFINITY;
          }else{
            ((bias)f)(y,b-(op==4?n:size),h,n);
            for(int r=0;r<h;r++)for(int j=0;j<n;j++)
              want[1+(op==4?r*n+j:j)]+=b[op==4?j-n:r*n+j-size];
          }
          if(memcmp(want,y-1,(written+1)*sizeof(float))){
            fprintf(stderr,"%s edge h=%d n=%d variant=%d\n",sym,h,n,v);exit(1);
          }
          checked++;
        }
      }
    }
  }
  long ps=sysconf(_SC_PAGESIZE);
  munmap((char*)a-ps,2*ps);munmap((char*)b-ps,2*ps);munmap((char*)d-ps,2*ps);
  fprintf(stderr,"%s guard page PASS %d calls\n",isa,checked);
}

static void pointwise(const char *isa){
  int widths[]={1,3,7,8,11,15,16,17,23,31,32,63,64,95,120,128,136,257,511,256,768,1023,1024};
  for(int op=0;op<6;op++){
    char sym[96];snprintf(sym,sizeof(sym),"nml_%s_%s_ps",isa,ops[op]);
    for(size_t j=0;j<sizeof(widths)/sizeof(*widths);j++){
      int n=widths[j], reps=600000/(n+24)+200;
      if(op<3){
        MEASURE(sym,ops[op],n,reps,binary,fn(out[v].f[0]+1,xf+1,yf+3,n));
      }else if(op==3){
        MEASURE(sym,ops[op],n,reps,scale,fn(out[v].f[0]+1,xf+1,-0.75f,n));
      }else{
        MEASURE(sym,ops[op],n,reps/4,bias,fn(out[v].f[0]+1,xf+1,4,n));
      }
    }
  }
}

int main(int argc,char **argv){
  if(argc!=4)return 2;
  for(int i=0;i<3;i++){
    libs[i]=dlopen(argv[i+1],RTLD_NOW|RTLD_LOCAL);
    if(!libs[i]){fprintf(stderr,"%s\n",dlerror());return 2;}
  }
  for(int i=0;i<cap;i++){
    xf[i]=xd[i]=ldexp((i%59-27)/43.,i%23-11);
    yf[i]=yd[i]=ldexp((i%37-17)/31.,5-i%17);
    halfs[i]=0x2500+(i*193)%6304+((i%3==0)<<15);
    bf[i]=0x3c00+(i*131)%1267+((i%7==0)<<15);
  }
  for(int i=0;i<rows;i++)idx[i]=(i*19+3)%rows;
  puts("symbol,case,n,round,calls,baseline_ns,intrinsics_ns,candidate_ns");
  if(!__builtin_cpu_supports("avx2")||!__builtin_cpu_supports("fma"))return 77;
  boundaries("avx2",8);
  if(!getenv("NML_GUARDS_ONLY"))pointwise("avx2");
  if(__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512dq")&&
     __builtin_cpu_supports("avx512bw")&&__builtin_cpu_supports("avx512vl")){
    unsigned a,b,c,d;
    boundaries("avx512",16);
    if(getenv("NML_GUARDS_ONLY"))return 0;
    pointwise("avx512");
    reductions(__get_cpuid(1,&a,&b,&c,&d) && (c&bit_F16C));
  }
  return 0;
}
