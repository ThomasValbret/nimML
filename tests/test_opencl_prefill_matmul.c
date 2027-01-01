/* Actual CPU OpenCL qualification and paired resident GEMM timings.
 * The native mock tests are intentionally separate and non-computing. */
#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/decoder.h"
#include "../src/nimml/backend/opencl/buffer_cache.h"
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static char err[2048];
static void checked(int status) {
  if(status) { fprintf(stderr,"OpenCL error %d: %s\n",status,err); abort(); }
}
static nml_cl_buffer *upload(nml_cl_context *c,const float *p,size_t n) {
  nml_cl_buffer *b=NULL;
  checked(nml_cl_upload(c,p,n,&b,err,sizeof(err)));
  assert(b); return b;
}
static float *data(size_t n,int salt) {
  float *p=calloc(n?n:1,sizeof(float)); assert(p);
  for(size_t i=0;i<n;++i)
    p[i]=(float)((int)((i*17+(size_t)salt)%61)-30)/64.0f;
  return p;
}
static nml_cl_buffer *multiply(nml_cl_buffer *a,nml_cl_buffer *b,
    int m,int k,int n,int blocked) {
  nml_cl_buffer *y=NULL;
  checked(blocked?nml_cl_decoder_prefill_matmul(a,b,m,k,n,&y,err,sizeof(err)):
                  nml_cl_matmul(a,b,m,k,n,&y,err,sizeof(err)));
  assert(y); return y;
}
static void check_case(nml_cl_context *c,int m,int k,int n,int special) {
  size_t na=(size_t)m*k,nb=(size_t)k*n,no=(size_t)m*n;
  float *a=data(na,11),*b=data(nb,17),*x=data(no,3),*y=data(no,9);
  if(special==1) {
    for(size_t i=0;i<na;++i) a[i]=i%2?-0.0f:0.0f;
    for(size_t i=0;i<nb;++i) b[i]=i%2?-1.0f:1.0f;
  } else if(special==2) {
    assert(na>3 && nb>5);
    a[0]=NAN; a[1]=INFINITY; a[2]=-INFINITY; b[4]=NAN; b[5]=0.0f;
  } else if(special==3) {
    /* Finite inputs with overflowing accumulations; reject/propagate
     * classes exactly as the established implementation. */
    for(size_t i=0;i<na;++i) a[i]=3e38f;
    for(size_t i=0;i<nb;++i) b[i]=2.0f;
  }
  size_t initial=nml_cl_used(c);
  nml_cl_buffer *da=upload(c,a,na),*db=upload(c,b,nb);
  nml_cl_buffer *old=multiply(da,db,m,k,n,0);
  nml_cl_buffer *fresh=multiply(da,db,m,k,n,1);
  assert(old!=fresh);
  checked(nml_cl_download(old,x,no,err,sizeof(err)));
  checked(nml_cl_download(fresh,y,no,err,sizeof(err)));
  for(size_t i=0;i<no;++i) {
    if(isnan(x[i])) assert(isnan(y[i]));
    else assert(memcmp(x+i,y+i,sizeof(float))==0);
  }
  if(special<2) for(int r=0;r<m;++r) for(int col=0;col<n;++col) {
    double ref=0;
    for(int j=0;j<k;++j) ref+=(double)a[(size_t)r*k+j]*b[(size_t)j*n+col];
    assert(fabs((double)y[(size_t)r*n+col]-ref)<=2e-5+2e-4*fabs(ref));
  }
  /* Full reads, independent host buffers, to verify source immutability. */
  float *ac=data(na,0),*bc=data(nb,0);
  checked(nml_cl_download(da,ac,na,err,sizeof(err)));
  checked(nml_cl_download(db,bc,nb,err,sizeof(err)));
  assert(memcmp(a,ac,na*sizeof(float))==0 && memcmp(b,bc,nb*sizeof(float))==0);
  free(ac); free(bc);
  nml_cl_buffer_release(old); nml_cl_buffer_release(fresh);
  nml_cl_buffer_release(da); nml_cl_buffer_release(db);
  assert(nml_cl_used(c)==initial);
  free(a); free(b); free(x); free(y);
}
static uint64_t now_ns(void) {
  struct timespec t; assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
  return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void benchmark(nml_cl_context *c,FILE *out,int m,int k,int n,int comma) {
  float *a=data((size_t)m*k,11),*b=data((size_t)k*n,17);
  nml_cl_buffer *da=upload(c,a,(size_t)m*k),*db=upload(c,b,(size_t)k*n);
  uint64_t timings[2][7];
  for(int i=-3;i<7;++i) for(int j=0;j<2;++j) {
    int mode=(i+3+j)%2;
    nml_cl_cache_stats before,after;
    checked(nml_cl_cache_get(c,&before,err,sizeof(err)));
    uint64_t start=now_ns();
    nml_cl_buffer *y=multiply(da,db,m,k,n,mode);
    nml_cl_buffer_release(y);
    uint64_t elapsed=now_ns()-start;
    checked(nml_cl_cache_get(c,&after,err,sizeof(err)));
    if(i>=0) {
      assert(elapsed>0 && after.native_creates==before.native_creates);
      assert(after.reuses==before.reuses+1 && !after.blocked && !after.release_errors);
      timings[mode][i]=elapsed;
    }
  }
  fprintf(out,"%s{\"m\":%d,\"k\":%d,\"n\":%d,\"old_ns\":[",comma?",":"",m,k,n);
  for(int i=0;i<7;++i) fprintf(out,"%s%" PRIu64,i?",":"",timings[0][i]);
  fputs("],\"blocked_ns\":[",out);
  for(int i=0;i<7;++i) fprintf(out,"%s%" PRIu64,i?",":"",timings[1][i]);
  fputs("]}",out);
  nml_cl_buffer_release(da); nml_cl_buffer_release(db); free(a); free(b);
  assert(nml_cl_used(c)==0);
}
int main(int argc,char **argv) {
  assert(argc==2);
  nml_cl_context *c=NULL; nml_cl_info info;
  checked(nml_cl_open(NULL,1,0,128*1024*1024,&c,&info,err,sizeof(err)));
  assert(!info.is_gpu);
  const int shapes[][3]={{0,9,13},{9,0,13},{9,11,0},{1,11,13},{7,11,13},
    {8,11,7},{8,1,8},{8,8,8},{9,11,13},{15,17,19},{16,16,16},
    {17,18,23},{31,33,35},{33,257,513},{64,256,512},{128,128,256}};
  int cases=0;
  for(int cache=0;cache<2;++cache) {
    checked(nml_cl_cache_set_limit(c,cache?16*1024*1024:0,err,sizeof(err)));
    for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i) {
      check_case(c,shapes[i][0],shapes[i][1],shapes[i][2],0); ++cases;
    }
    for(int special=1;special<=3;++special) {
      check_case(c,9,11,13,special); ++cases;
      check_case(c,16,16,16,special); ++cases;
    }
    checked(nml_cl_cache_trim(c,err,sizeof(err)));
    nml_cl_cache_stats stats;
    checked(nml_cl_cache_get(c,&stats,err,sizeof(err)));
    assert(stats.reserved_bytes==0 && !stats.blocked && !stats.release_errors);
  }
  checked(nml_cl_cache_set_limit(c,16*1024*1024,err,sizeof(err)));
  FILE *out=fopen(argv[1],"w"); assert(out);
  fprintf(out,"{\"schema\":\"nimml-prefill-gemm4/v1\",\"success\":true,\"is_gpu\":false,\"cases\":%d,\"warmup_pairs\":3,\"repeats\":7,\"rows\":[",cases);
  const int measured[][3]={{16,128,512},{128,128,256},{64,256,512},
    {128,256,1024},{33,257,513},{8,17,19}};
  for(size_t i=0;i<sizeof(measured)/sizeof(measured[0]);++i) {
    check_case(c,measured[i][0],measured[i][1],measured[i][2],0);
    benchmark(c,out,measured[i][0],measured[i][1],measured[i][2],i!=0);
  }
  checked(nml_cl_cache_trim(c,err,sizeof(err)));
  nml_cl_cache_stats stats;
  checked(nml_cl_cache_get(c,&stats,err,sizeof(err)));
  assert(stats.reserved_bytes==0);
  fputs("],\"outstanding_device_bytes\":0,\"reserved_bytes_after_trim\":0}\n",out);
  assert(fclose(out)==0);
  nml_cl_release(c);
  printf("PASS actual CPU OpenCL GEMM4: %d groups + six paired timing shapes on %s\n",cases,info.name);
  return 0;
}
