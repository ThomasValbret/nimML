/* Actual CPU OpenCL: residual projection versus the two original commands. */
#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/decoder.h"
#include "../src/nimml/backend/opencl/profiling.h"
#include "../src/nimml/backend/opencl/buffer_cache.h"
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static char err[2048];
static void checked(int rc) {
  if(rc) { fprintf(stderr,"OpenCL error %d: %s\n",rc,err); abort(); }
}
static float *data(size_t n,int salt) {
  float *p=calloc(n,sizeof(float)); assert(p);
  for(size_t i=0;i<n;++i) p[i]=(float)((int)((i*17+(size_t)salt)%61)-30)/61.0f;
  return p;
}
static nml_cl_buffer *upload(nml_cl_context *c,const float *p,size_t n) {
  nml_cl_buffer *b=NULL; checked(nml_cl_upload(c,p,n,&b,err,sizeof(err))); assert(b); return b;
}
static nml_cl_buffer *residual(nml_cl_buffer *a,nml_cl_buffer *w,nml_cl_buffer *skip,
                              int m,int k,int n,int fused) {
  nml_cl_buffer *y=NULL,*p=NULL;
  if(fused) checked(nml_cl_decoder_residual(a,w,skip,m,k,n,&y,err,sizeof(err)));
  else {
    checked(nml_cl_decoder_small_matmul4(a,w,m,k,n,&p,err,sizeof(err)));
    checked(nml_cl_elementwise(skip,p,0,&y,err,sizeof(err)));
    nml_cl_buffer_release(p);
  }
  assert(y && y!=a && y!=w && y!=skip); return y;
}
static void accounting(nml_cl_context *c,size_t n,size_t base,int fused) {
  nml_cl_profile p; checked(nml_cl_profile_get(c,&p,err,sizeof(err)));
  uint64_t count=fused?1u:2u;
  assert(p.kernels.commands==count && p.kernels.completed==count && p.kernels.timed==count);
  assert(p.allocations==count && p.allocated_bytes==count*4*n);
  assert(p.peak_bytes==base+count*4*n && p.live_bytes==base+4*n);
  assert(p.frees==count-1 && !p.uploads.commands && !p.downloads.commands);
  assert(!p.kernels.timing_errors && !p.event_release_errors && !p.allocation_failures);
}
static void exact_host(nml_cl_buffer *b,const float *host,size_t n) {
  float *copy=data(n,0); checked(nml_cl_download(b,copy,n,err,sizeof(err)));
  assert(memcmp(host,copy,n*4)==0); free(copy);
}
static void check_case(nml_cl_context *c,int m,int k,int n,int special) {
  size_t na=(size_t)m*k,nw=(size_t)k*n,no=(size_t)m*n;
  float *a=data(na,1),*w=data(nw,3),*skip=data(no,7),*x=data(no,0),*y=data(no,0);
  if(special==1) {
    for(size_t i=0;i<na;++i) a[i]=i%2?-0.0f:0.0f;
    for(size_t i=0;i<nw;++i) w[i]=i%2?-1.0f:1.0f;
    for(size_t i=0;i<no;++i) skip[i]=i%2?-0.0f:0.0f;
  } else if(special==2) {
    /* Separate addition must not be reassociated into the dot accumulator. */
    assert(k>=2);
    for(size_t i=0;i<na;++i) a[i]=1;
    for(size_t i=0;i<nw;++i) w[i]=0;
    for(int col=0;col<n;++col) { w[col]=16777216.0f; w[n+col]=1.0f; }
    for(size_t i=0;i<no;++i) skip[i]=-16777216.0f;
  } else if(special==3) {
    a[0]=NAN; w[nw-1]=INFINITY; skip[no-1]=-INFINITY;
  } else if(special==4) {
    /* Projection itself overflows. A finite skip cannot conceal it. */
    for(size_t i=0;i<na;++i) a[i]=3e38f;
    for(size_t i=0;i<nw;++i) w[i]=2.0f;
    for(size_t i=0;i<no;++i) skip[i]=-3e38f;
  } else if(special==5) {
    /* All dot products finite, only residual add overflows. */
    for(size_t i=0;i<na;++i) a[i]=1.0f;
    for(size_t i=0;i<nw;++i) w[i]=0;
    for(int col=0;col<n;++col) w[col]=1e38f;
    for(size_t i=0;i<no;++i) skip[i]=3e38f;
  }
  nml_cl_buffer *da=upload(c,a,na),*dw=upload(c,w,nw),*ds=upload(c,skip,no);
  size_t used=nml_cl_used(c);
  checked(nml_cl_profile_reset(c,err,sizeof(err)));
  nml_cl_buffer *old=residual(da,dw,ds,m,k,n,0);
  accounting(c,no,used,0);
  checked(nml_cl_profile_reset(c,err,sizeof(err)));
  nml_cl_buffer *fresh=residual(da,dw,ds,m,k,n,1);
  accounting(c,no,used+4*no,1);
  checked(nml_cl_download(old,x,no,err,sizeof(err)));
  checked(nml_cl_download(fresh,y,no,err,sizeof(err)));
  for(size_t i=0;i<no;++i) {
    if(isnan(x[i])) assert(isnan(y[i]));
    else assert(memcmp(x+i,y+i,4)==0);
    if(special<3) assert(isfinite(y[i]));
    if(special==2) assert(y[i]==0.0f);
    if(special==4||special==5) assert(isinf(y[i]) && y[i]>0);
  }
  if(special==0) for(int row=0;row<m;++row) for(int col=0;col<n;++col) {
    size_t pos=(size_t)row*n+col;
    double ref=0;
    for(int j=0;j<k;++j) ref+=(double)a[(size_t)row*k+j]*w[(size_t)j*n+col];
    ref+=skip[pos];
    assert(fabs((double)y[pos]-ref)<=3e-5+3e-4*fabs(ref));
  }
  exact_host(da,a,na); exact_host(dw,w,nw); exact_host(ds,skip,no);
  nml_cl_buffer_release(old); nml_cl_buffer_release(fresh);
  nml_cl_buffer_release(da); nml_cl_buffer_release(dw); nml_cl_buffer_release(ds);
  free(a); free(w); free(skip); free(x); free(y); assert(nml_cl_used(c)==0);
}
static uint64_t now_ns(void) {
  struct timespec t; assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
  return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void bench(nml_cl_context *c,FILE *out,int m,int k,int n,int comma) {
  size_t na=(size_t)m*k,nw=(size_t)k*n,no=(size_t)m*n;
  float *a=data(na,1),*w=data(nw,3),*skip=data(no,7);
  nml_cl_buffer *da=upload(c,a,na),*dw=upload(c,w,nw),*ds=upload(c,skip,no);
  uint64_t timings[2][15];
  for(int i=-3;i<15;++i) for(int j=0;j<2;++j) {
    int fused=(i+3+j)%2;
    nml_cl_cache_stats before,after;
    checked(nml_cl_cache_get(c,&before,err,sizeof(err)));
    uint64_t start=now_ns();
    nml_cl_buffer *y=residual(da,dw,ds,m,k,n,fused);
    nml_cl_buffer_release(y);
    uint64_t elapsed=now_ns()-start;
    checked(nml_cl_cache_get(c,&after,err,sizeof(err)));
    if(i>=0) {
      assert(elapsed>0 && after.native_creates==before.native_creates);
      assert(after.reuses==before.reuses+(fused?1u:2u));
      assert(!after.blocked && !after.release_errors);
      timings[fused][i]=elapsed;
    }
  }
  fprintf(out,"%s{\"m\":%d,\"k\":%d,\"n\":%d,\"reference_ns\":[",comma?",":"",m,k,n);
  for(int i=0;i<15;++i) fprintf(out,"%s%" PRIu64,i?",":"",timings[0][i]);
  fputs("],\"fused_ns\":[",out);
  for(int i=0;i<15;++i) fprintf(out,"%s%" PRIu64,i?",":"",timings[1][i]);
  fputs("]}",out);
  nml_cl_buffer_release(da); nml_cl_buffer_release(dw); nml_cl_buffer_release(ds);
  free(a); free(w); free(skip); assert(nml_cl_used(c)==0);
}
int main(int argc,char **argv) {
  assert(argc==2);
  nml_cl_context *c=NULL; nml_cl_info info;
  checked(nml_cl_open_profiled(NULL,1,0,32*1024*1024,&c,&info,err,sizeof(err)));
  assert(!info.is_gpu);
  const int shapes[][3]={{1,1,1},{1,3,3},{2,3,4},{3,7,5},{4,8,8},{5,13,17},
    {6,17,12},{7,11,13},{1,128,128},{2,256,256},{1,512,256},{7,257,260}};
  int cases=0;
  for(int cache=0;cache<2;++cache) {
    checked(nml_cl_cache_set_limit(c,cache?2*1024*1024:0,err,sizeof(err)));
    for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i) {
      check_case(c,shapes[i][0],shapes[i][1],shapes[i][2],0); ++cases;
    }
    for(int special=1;special<=5;++special) {
      check_case(c,2,7,5,special); ++cases;
      check_case(c,7,9,16,special); ++cases;
    }
    /* Alias permitted by raw ABI: all operands are read-only. */
    float host[4]={1,2,3,4};
    nml_cl_buffer *x=upload(c,host,4);
    nml_cl_buffer *a=residual(x,x,x,2,2,2,0),*b=residual(x,x,x,2,2,2,1);
    float expected[4]; checked(nml_cl_download(a,expected,4,err,sizeof(err)));
    exact_host(b,expected,4); exact_host(x,host,4);
    nml_cl_buffer_release(a); nml_cl_buffer_release(b); nml_cl_buffer_release(x); ++cases;
    checked(nml_cl_cache_trim(c,err,sizeof(err)));
    nml_cl_cache_stats st; checked(nml_cl_cache_get(c,&st,err,sizeof(err)));
    assert(st.reserved_bytes==0 && !st.blocked && !st.release_errors);
  }
  nml_cl_release(c); c=NULL;
  checked(nml_cl_open(NULL,1,0,32*1024*1024,&c,&info,err,sizeof(err)));
  checked(nml_cl_cache_set_limit(c,2*1024*1024,err,sizeof(err)));
  FILE *out=fopen(argv[1],"w"); assert(out);
  fprintf(out,"{\"schema\":\"nimml-fused-residual/v1\",\"success\":true,\"is_gpu\":false,\"cases\":%d,\"warmup_pairs\":3,\"repeats\":15,\"rows\":[",cases);
  const int measured[][3]={{1,128,128},{1,256,128},{1,256,256},
    {2,256,256},{2,512,256},{7,257,260}};
  for(size_t i=0;i<sizeof(measured)/sizeof(measured[0]);++i)
    bench(c,out,measured[i][0],measured[i][1],measured[i][2],i!=0);
  checked(nml_cl_cache_trim(c,err,sizeof(err)));
  nml_cl_cache_stats st; checked(nml_cl_cache_get(c,&st,err,sizeof(err)));
  assert(st.reserved_bytes==0);
  fputs("],\"outstanding_device_bytes\":0,\"reserved_bytes_after_trim\":0}\n",out);
  assert(fclose(out)==0); nml_cl_release(c);
  printf("PASS fused residual: %d actual OpenCL cases and six paired timing shapes on %s\n",cases,info.name);
  return 0;
}
