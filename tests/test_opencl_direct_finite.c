/* Actual CPU OpenCL direct finite validation vs independent host classification.
 * Native event counts distinguish the two-stage reference and direct path. */
#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/finite_group.h"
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
static void checked(int status) {
  if(status) { fprintf(stderr,"OpenCL error %d: %s\n",status,err); abort(); }
}
static nml_cl_buffer *upload(nml_cl_context *c,const float *p,size_t n) {
  nml_cl_buffer *b=NULL; checked(nml_cl_upload(c,p,n,&b,err,sizeof(err)));
  assert(b); return b;
}
static float *data(size_t n) {
  float *p=calloc(n?n:1,sizeof(float)); assert(p);
  /* Include signed zeros, largest finite float, and subnormals. */
  const uint32_t bits[]={0,0x80000000u,0x7f7fffffu,0xff7fffffu,1,0x80000001u,
    0x00800000u,0x80800000u,0x3f800000u,0xbf800000u};
  for(size_t i=0;i<n;++i) memcpy(p+i,bits+i%10,sizeof(float));
  return p;
}
static void complete(nml_cl_command_profile p) {
  assert(p.commands==p.completed && p.completed==p.timed && !p.timing_errors);
}
static void check_case(nml_cl_context *c,const size_t count[3],int arity,
                       int slot,size_t at,uint32_t bad_bits) {
  float *host[3]={NULL,NULL,NULL};
  nml_cl_buffer *x[3]={NULL,NULL,NULL};
  int bad=0;
  size_t initial=nml_cl_used(c);
  for(int j=0;j<arity;++j) {
    host[j]=data(count[j]);
    if(j==slot) {
      assert(at<count[j]);
      memcpy(host[j]+at,&bad_bits,sizeof(float));
    }
    for(size_t i=0;i<count[j];++i) if(!isfinite(host[j][i])) bad=1;
    x[j]=upload(c,host[j],count[j]);
  }
  size_t used=nml_cl_used(c);
  nml_cl_buffer *flag=NULL;
  checked(nml_cl_profile_reset(c,err,sizeof(err)));
  checked(nml_cl_finite_direct(x[0],x[1],x[2],&flag,err,sizeof(err)));
  assert(flag && nml_cl_used(c)==used+4);
  float result=-1;
  checked(nml_cl_download(flag,&result,1,err,sizeof(err)));
  assert(result==(float)bad);
  nml_cl_buffer_release(flag);
  nml_cl_profile p;
  checked(nml_cl_profile_get(c,&p,err,sizeof(err)));
  complete(p.kernels); complete(p.downloads); complete(p.uploads);
  assert(p.kernels.commands==1 && p.downloads.commands==1 && p.downloads.bytes==4);
  assert(p.uploads.commands==0 && p.allocations==1 && p.frees==1);
  assert(p.allocated_bytes==4 && p.peak_bytes==used+4 && p.live_bytes==used);
  assert(!p.allocation_failures && !p.event_release_errors && !p.counter_overflow);
  /* Same input, same classification, but event-dependent blocking read.
   * Keep all old-path checks above; verify the new path independently. */
  checked(nml_cl_profile_reset(c,err,sizeof(err)));
  float combined=-99;
  checked(nml_cl_finite_direct_read(x[0],x[1],x[2],&combined,err,sizeof(err)));
  assert(combined==result && combined==(float)bad);
  checked(nml_cl_profile_get(c,&p,err,sizeof(err)));
  complete(p.kernels); complete(p.downloads); complete(p.uploads);
  assert(p.kernels.commands==1 && p.downloads.commands==1 && p.downloads.bytes==4);
  assert(p.uploads.commands==0 && p.allocations==1 && p.frees==1);
  assert(p.allocated_bytes==4 && p.peak_bytes==used+4 && p.live_bytes==used);
  assert(!p.allocation_failures && !p.event_release_errors && !p.counter_overflow);
  for(int j=0;j<arity;++j) {
    float *copy=data(count[j]);
    checked(nml_cl_download(x[j],copy,count[j],err,sizeof(err)));
    assert(memcmp(host[j],copy,count[j]*sizeof(float))==0);
    free(copy); free(host[j]); nml_cl_buffer_release(x[j]);
  }
  assert(nml_cl_used(c)==initial);
}
static float read_flag(nml_cl_buffer *a,nml_cl_buffer *b,nml_cl_buffer *d,
                       int direct,size_t maximum) {
  nml_cl_buffer *flag=NULL,*partials=NULL;
  if(direct==2) {
    float f=-1;
    checked(nml_cl_finite_direct_read(a,b,d,&f,err,sizeof(err)));
    return f;
  }
  if(direct==1) checked(nml_cl_finite_direct(a,b,d,&flag,err,sizeof(err)));
  else {
    checked(nml_cl_finite_group(a,b,d,&partials,err,sizeof(err)));
    int blocks=(int)((maximum+255)/256);
    /* Existing op 1 is ordered sumRows of [blocks,1]. */
    checked(nml_cl_train(partials,partials,1,blocks,1,0,&flag,err,sizeof(err)));
  }
  float f=-1;
  checked(nml_cl_download(flag,&f,1,err,sizeof(err)));
  nml_cl_buffer_release(flag); nml_cl_buffer_release(partials);
  return f;
}
static uint64_t now_ns(void) {
  struct timespec t; assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
  return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void benchmark(nml_cl_context *c,FILE *out,size_t na,size_t nb,size_t nd,int comma) {
  float *a=data(na),*b=data(nb),*d=data(nd);
  nml_cl_buffer *x=upload(c,a,na),*y=upload(c,b,nb),*z=upload(c,d,nd);
  size_t maximum=na>nb?na:nb; if(nd>maximum) maximum=nd;
  uint64_t timings[3][15];
  /* Rotate all three paths, reverse every other round. */
  for(int i=-3;i<15;++i) for(int j=0;j<3;++j) {
    int direct=((i+3)+((i+3)%2?2-j:j))%3;
    nml_cl_cache_stats before,after;
    checked(nml_cl_cache_get(c,&before,err,sizeof(err)));
    uint64_t start=now_ns();
    assert(read_flag(x,y,z,direct,maximum)==0.0f);
    uint64_t elapsed=now_ns()-start;
    checked(nml_cl_cache_get(c,&after,err,sizeof(err)));
    if(i>=0) {
      assert(elapsed>0 && after.native_creates==before.native_creates);
      assert(after.reuses==before.reuses+(direct?1u:2u));
      assert(!after.blocked && !after.release_errors);
      timings[direct][i]=elapsed;
    }
  }
  fprintf(out,"%s{\"counts\":[%zu,%zu,%zu],\"reference_ns\":[",comma?",":"",na,nb,nd);
  for(int i=0;i<15;++i) fprintf(out,"%s%" PRIu64,i?",":"",timings[0][i]);
  fputs("],\"direct_ns\":[",out);
  for(int i=0;i<15;++i) fprintf(out,"%s%" PRIu64,i?",":"",timings[1][i]);
  fputs("],\"dependent_read_ns\":[",out);
  for(int i=0;i<15;++i) fprintf(out,"%s%" PRIu64,i?",":"",timings[2][i]);
  fputs("]}",out);
  nml_cl_buffer_release(x); nml_cl_buffer_release(y); nml_cl_buffer_release(z);
  free(a); free(b); free(d);
  assert(nml_cl_used(c)==0);
}

int main(int argc,char **argv) {
  assert(argc==2);
  nml_cl_context *c=NULL; nml_cl_info info;
  checked(nml_cl_open_profiled(NULL,1,0,16*1024*1024,&c,&info,err,sizeof(err)));
  assert(!info.is_gpu);
  const size_t shapes[][3]={{0,0,0},{1,0,0},{3,0,0},{4,0,0},{5,0,0},
    {255,0,0},{256,0,0},{257,0,0},{4095,0,0},{4096,0,0},
    {0,5,0},{1,3,5},{5,0,3},{1024,1,1024},{2047,2048,1},{4093,3,0}};
  const uint32_t nonfinite[]={0x7f800000u,0xff800000u,0x7fc00000u,0xffc00001u,0x7f800001u};
  int cases=0;
  for(int cache=0;cache<2;++cache) {
    checked(nml_cl_cache_set_limit(c,cache?1024*1024:0,err,sizeof(err)));
    for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i) {
      int arity=i<10?1:3;
      check_case(c,shapes[i],arity,-1,0,0); ++cases;
      for(int slot=0;slot<arity;++slot) if(shapes[i][slot]) {
        size_t last=shapes[i][slot]-1;
        size_t locations[]={0,1,2,3,4,last};
        for(size_t j=0;j<sizeof(locations)/sizeof(locations[0]);++j) {
          if(locations[j]>last) continue;
          for(size_t f=0;f<sizeof(nonfinite)/sizeof(nonfinite[0]);++f) {
            check_case(c,shapes[i],arity,slot,locations[j],nonfinite[f]); ++cases;
          }
        }
      }
    }
    /* Duplicate input handles still count towards the total bound. */
    float *host=data(1365);
    nml_cl_buffer *a=upload(c,host,1365),*flag=NULL;
    checked(nml_cl_finite_direct(a,a,a,&flag,err,sizeof(err)));
    float value=-1;
    checked(nml_cl_download(flag,&value,1,err,sizeof(err))); assert(value==0);
    nml_cl_buffer_release(flag);
    value=-99;
    checked(nml_cl_finite_direct_read(a,a,a,&value,err,sizeof(err))); assert(value==0);
    nml_cl_buffer_release(a); free(host); ++cases;
    host=data(4097); a=upload(c,host,4097);
    flag=NULL;
    assert(nml_cl_finite_direct(a,NULL,NULL,&flag,err,sizeof(err))==NML_CL_INVALID && !flag);
    value=99;
    assert(nml_cl_finite_direct_read(a,NULL,NULL,&value,err,sizeof(err))==NML_CL_INVALID && value==-1);
    nml_cl_buffer_release(a); free(host); ++cases;
    checked(nml_cl_cache_trim(c,err,sizeof(err)));
    nml_cl_cache_stats stats;
    checked(nml_cl_cache_get(c,&stats,err,sizeof(err)));
    assert(stats.reserved_bytes==0 && !stats.blocked && !stats.release_errors);
  }
  nml_cl_release(c);
  /* Separate ordinary context: latency includes kernels, blocking read and
   * output release, not setup or upload. No event instrumentation. */
  c=NULL;
  checked(nml_cl_open(NULL,1,0,16*1024*1024,&c,&info,err,sizeof(err)));
  checked(nml_cl_cache_set_limit(c,1024*1024,err,sizeof(err)));
  FILE *out=fopen(argv[1],"w"); assert(out);
  fprintf(out,"{\"schema\":\"nimml-direct-finite/v1\",\"success\":true,\"is_gpu\":false,\"cases\":%d,\"warmup_pairs\":3,\"repeats\":15,\"rows\":[",cases);
  const size_t measured[][3]={{1,0,0},{128,64,64},{256,1,256},
    {1024,2,1024},{4093,3,0},{4096,0,0}};
  for(size_t i=0;i<sizeof(measured)/sizeof(measured[0]);++i)
    benchmark(c,out,measured[i][0],measured[i][1],measured[i][2],i!=0);
  checked(nml_cl_cache_trim(c,err,sizeof(err)));
  nml_cl_cache_stats stats;
  checked(nml_cl_cache_get(c,&stats,err,sizeof(err)));
  assert(stats.reserved_bytes==0);
  fputs("],\"outstanding_device_bytes\":0,\"reserved_bytes_after_trim\":0}\n",out);
  assert(fclose(out)==0); nml_cl_release(c);
  printf("PASS CPU OpenCL direct finite: %d groups + six interleaved timing shapes on %s\n",cases,info.name);
  return 0;
}
