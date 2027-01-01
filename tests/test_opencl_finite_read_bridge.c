#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/finite_group.h"
#include "../src/nimml/backend/opencl/profiling.h"
#include "../src/nimml/backend/opencl/buffer_cache.h"
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*Getter)(void);
static Getter live_count,runs,reads,finishes,dependencies,events;
static char err[2048];
static Getter getter(void *lib,const char *name) {
  void *p=dlsym(lib,name); Getter g;
  assert(p && sizeof(g)==sizeof(p)); memcpy(&g,&p,sizeof(g)); return g;
}
static nml_cl_context *openctx(const char *lib,int profiled,size_t limit) {
  nml_cl_context *c=NULL; nml_cl_info info;
  int rc=profiled?nml_cl_open_profiled(lib,1,0,limit,&c,&info,err,sizeof(err)):
                  nml_cl_open(lib,1,0,limit,&c,&info,err,sizeof(err));
  assert(rc==0 && c); return c;
}
static nml_cl_buffer *upload(nml_cl_context *c,const float *x,size_t count) {
  nml_cl_buffer *b=NULL; assert(nml_cl_upload(c,x,count,&b,err,sizeof(err))==0);
  return b;
}
static nml_cl_cache_stats stats(nml_cl_context *c) {
  nml_cl_cache_stats s; assert(nml_cl_cache_get(c,&s,err,sizeof(err))==0); return s;
}
static nml_cl_profile profile(nml_cl_context *c) {
  nml_cl_profile p; assert(nml_cl_profile_get(c,&p,err,sizeof(err))==0); return p;
}
static void normal(const char *lib,int profiled,int cache) {
  float host[5]={1,2,3,4,5}, value=-99;
  nml_cl_context *c=openctx(lib,profiled,0);
  assert(nml_cl_cache_set_limit(c,cache?64:0,err,sizeof(err))==0);
  nml_cl_buffer *a=upload(c,host,5),*empty=upload(c,NULL,0),*flag=NULL;
  int r=runs(),d=reads(),f=finishes(),deps=dependencies();
  if(profiled) assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
  /* Seed the reusable slot with a failing flag, then require a fresh zero. */
  setenv("NIMML_FINREAD_BAD_FLAG","1",1);
  assert(nml_cl_finite_direct(a,empty,NULL,&flag,err,sizeof(err))==0);
  assert(nml_cl_download(flag,&value,1,err,sizeof(err))==0 && value==1);
  nml_cl_buffer_release(flag);
  unsetenv("NIMML_FINREAD_BAD_FLAG");
  assert(runs()==r+1 && reads()==d+1 && finishes()==f+1 && dependencies()==deps);
  r=runs(); d=reads(); f=finishes(); deps=dependencies();
  if(profiled) assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
  for(int i=0;i<4;++i) {
    value=-99;
    if(i==1) setenv("NIMML_FINREAD_BAD_FLAG","1",1);
    assert(nml_cl_finite_direct_read(i==3?empty:a,empty,NULL,&value,err,sizeof(err))==0);
    assert(value==(i==1?1.0f:0.0f));
    unsetenv("NIMML_FINREAD_BAD_FLAG");
    assert(nml_cl_used(c)==sizeof(host) && events()==0);
  }
  assert(runs()==r+4 && reads()==d+4 && dependencies()==deps+4 && finishes()==f);
  if(profiled) {
    nml_cl_profile p=profile(c);
    assert(p.kernels.commands==4 && p.kernels.completed==4 && p.kernels.timed==4);
    assert(p.downloads.commands==4 && p.downloads.completed==4 && p.downloads.timed==4);
    assert(p.kernels.device_ns==28 && p.downloads.device_ns==52);
    assert(p.downloads.bytes==16 && p.uploads.commands==0);
    assert(p.allocations==4 && p.frees==4 && p.allocated_bytes==16);
    assert(!p.event_release_errors && !p.kernels.timing_errors && !p.downloads.timing_errors);
  }
  nml_cl_cache_stats s=stats(c);
  assert(s.reuses==(cache?4u:0u) && s.cached_bytes==(cache?4u:0u));
  float copy[5];
  assert(nml_cl_download(a,copy,5,err,sizeof(err))==0 && memcmp(copy,host,sizeof(host))==0);
  nml_cl_buffer_release(a); nml_cl_buffer_release(empty);
  assert(nml_cl_cache_trim(c,err,sizeof(err))==0 && stats(c).reserved_bytes==0);
  nml_cl_release(c); assert(live_count()==0 && events()==0);
}
static void failures(const char *lib,int profiled) {
  const char *faults[]={"NIMML_MOCK_RUN_FAIL","NIMML_FINREAD_NO_EVENT",
    "NIMML_FINREAD_READ_FAIL","NIMML_FINREAD_DEPENDENCY_FAIL",
    "NIMML_FINREAD_READ_FAIL"};
  float host[4]={1,2,3,4};
  for(int i=0;i<5;++i) {
    nml_cl_context *c=openctx(lib,profiled,0);
    assert(nml_cl_cache_set_limit(c,64,err,sizeof(err))==0);
    nml_cl_buffer *a=upload(c,host,4),*idle=upload(c,host,4);
    nml_cl_buffer_release(idle);
    int r=runs(),d=reads(),f=finishes(),deps=dependencies();
    if(profiled) assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
    setenv(faults[i],"1",1);
    setenv("NIMML_FINREAD_ERROR_EVENT","1",1);
    if(i==4) setenv("NIMML_FINREAD_FINISH_FAIL","1",1);
    float value=99;
    assert(nml_cl_finite_direct_read(a,NULL,NULL,&value,err,sizeof(err))!=0);
    unsetenv(faults[i]); unsetenv("NIMML_FINREAD_ERROR_EVENT");
    unsetenv("NIMML_FINREAD_FINISH_FAIL");
    assert(value==-1 && events()==0 && runs()==r+1 && finishes()==f+1);
    assert(reads()==d+(i>=2) && dependencies()==deps+(i>=2));
    assert(nml_cl_used(c)==sizeof(host));
    nml_cl_cache_stats s=stats(c);
    assert(s.blocked && s.cached_bytes==0 && s.limit_bytes==0);
    if(profiled) {
      nml_cl_profile p=profile(c);
      assert(p.kernels.commands==1 && p.kernels.completed==0 && p.kernels.timed==0);
      assert(p.downloads.commands==(uint64_t)(i>=2) && p.downloads.completed==0);
      assert(p.downloads.bytes==0 && p.allocations==1 && p.frees==1);
      assert(!p.event_release_errors);
    }
    assert(nml_cl_cache_set_limit(c,64,err,sizeof(err))==NML_CL_INVALID);
    assert(nml_cl_finite_direct_read(a,NULL,NULL,&value,err,sizeof(err))==0 && value==0);
    assert(nml_cl_used(c)==sizeof(host) && events()==0);
    nml_cl_buffer_release(a); nml_cl_release(c);
    assert(live_count()==0 && events()==0);
  }
}
static void event_faults(const char *lib,int profiled) {
  float host[4]={0}; float value=99;
  nml_cl_context *c=openctx(lib,profiled,0);
  nml_cl_buffer *a=upload(c,host,4);
  if(profiled) assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
  setenv("NIMML_FINREAD_RELEASE_FAIL","1",1);
  int rc=nml_cl_finite_direct_read(a,NULL,NULL,&value,err,sizeof(err));
  unsetenv("NIMML_FINREAD_RELEASE_FAIL");
  assert(events()==0 && nml_cl_used(c)==sizeof(host));
  if(profiled) {
    assert(rc==0 && value==0 && profile(c).event_release_errors==2);
    assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
    setenv("NIMML_FINREAD_QUERY_FAIL","1",1);
    assert(nml_cl_finite_direct_read(a,NULL,NULL,&value,err,sizeof(err))==0 && value==0);
    unsetenv("NIMML_FINREAD_QUERY_FAIL");
    nml_cl_profile p=profile(c);
    assert(p.kernels.completed==1 && p.downloads.completed==1);
    assert(p.kernels.timing_errors==1 && p.downloads.timing_errors==1 && events()==0);
  } else assert(rc==NML_CL_RUNTIME && value==-1 && stats(c).blocked);
  nml_cl_buffer_release(a); nml_cl_release(c);
  assert(live_count()==0 && events()==0);
}
int main(int argc,char **argv) {
  assert(argc==2);
  void *mock=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(mock);
  live_count=getter(mock,"nml_mock_live"); runs=getter(mock,"nml_mock_runs");
  reads=getter(mock,"nml_mock_reads"); finishes=getter(mock,"nml_mock_finishes");
  dependencies=getter(mock,"nml_mock_dependencies"); events=getter(mock,"nml_mock_events");
  for(int p=0;p<2;++p) {
    for(int c=0;c<2;++c) normal(argv[1],p,c);
    failures(argv[1],p);
    event_faults(argv[1],p);
  }
  dlclose(mock);
  puts("PASS dependent finite read: zero success-path finishes, event ordering, errors, profiling (NON-COMPUTING mock)");
  return 0;
}
