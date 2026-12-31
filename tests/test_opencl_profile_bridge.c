#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/profiling.h"
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef int (*Getter)(void);
static Getter getter(void *lib,const char *name) {
  void *p=dlsym(lib,name); Getter g;
  assert(p && sizeof(g)==sizeof(p)); memcpy(&g,&p,sizeof(g)); return g;
}
static char err[2048];
static nml_cl_profile snapshot(nml_cl_context *c) {
  nml_cl_profile p;
  assert(nml_cl_profile_get(c,&p,err,sizeof(err))==0);
  return p;
}
int main(int argc,char **argv) {
  assert(argc==3);
  void *mock=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(mock);
  Getter live=getter(mock,"nml_mock_live"), events=getter(mock,"nml_mock_events");
  Getter queries=getter(mock,"nml_mock_queries"), flags=getter(mock,"nml_mock_queue_flags");
  nml_cl_context *c=NULL; nml_cl_info info; nml_cl_profile p;
  nml_cl_buffer *a=NULL,*b=NULL;
  float x[]={1,2,3,4}, y[4];
  assert(nml_cl_profile_get(NULL,&p,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_profile_reset(NULL,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_open(argv[1],1,0,64,&c,&info,err,sizeof(err))==0 && flags()==0);
  assert(nml_cl_upload(c,x,4,&a,err,sizeof(err))==0);
  assert(nml_cl_elementwise(a,a,0,&b,err,sizeof(err))==0);
  assert(nml_cl_download(a,y,4,err,sizeof(err))==0 && memcmp(x,y,sizeof(x))==0);
  assert(events()==0 && queries()==0);
  assert(nml_cl_profile_get(c,&p,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_profile_reset(c,err,sizeof(err))==NML_CL_INVALID);
  nml_cl_buffer_release(a); nml_cl_buffer_release(b); nml_cl_release(c);
  assert(live()==0); a=b=NULL; c=NULL;
  /* An old mock intentionally has no event symbols; plain contexts still work. */
  void *old=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL); assert(old);
  Getter oldlive=getter(old,"nml_mock_live");
  assert(nml_cl_open(argv[2],1,0,64,&c,&info,err,sizeof(err))==0);
  nml_cl_release(c); c=NULL;
  assert(nml_cl_open_profiled(argv[2],1,0,64,&c,&info,err,sizeof(err))==NML_CL_UNAVAILABLE && !c);
  assert(oldlive()==0); dlclose(old);
  const char *construction[]={"NIMML_PROFILE_TIMER_FAIL","NIMML_PROFILE_QUEUE_FAIL","NIMML_MOCK_BUILD_FAIL"};
  for (size_t i=0;i<3;++i) {
    setenv(construction[i],"1",1);
    assert(nml_cl_open_profiled(argv[1],1,0,64,&c,&info,err,sizeof(err))!=0 && !c);
    unsetenv(construction[i]); assert(live()==0 && events()==0);
  }
  assert(nml_cl_open_profiled(argv[1],1,0,64,&c,&info,err,sizeof(err))==0 && flags()==2);
  int infrastructure=live(); assert(infrastructure==9);
  p=snapshot(c); assert(p.timer_resolution_ns==1 && p.allocations==0);
  assert(nml_cl_upload(c,x,4,&a,err,sizeof(err))==0);
  assert(nml_cl_elementwise(a,a,0,&b,err,sizeof(err))==0);
  assert(nml_cl_download(a,y,4,err,sizeof(err))==0);
  nml_cl_buffer_release(b); b=NULL;
  p=snapshot(c);
  assert(p.uploads.commands==1 && p.uploads.completed==1 && p.uploads.timed==1);
  assert(p.uploads.bytes==16 && p.uploads.device_ns==11 && p.uploads.timing_errors==0);
  assert(p.downloads.bytes==16 && p.downloads.device_ns==13 && p.kernels.device_ns==7);
  assert(p.allocations==2 && p.frees==1 && p.allocated_bytes==32);
  assert(p.live_buffers==1 && p.live_bytes==16 && p.peak_bytes==32 && events()==0);
  nml_cl_profile second=snapshot(c); assert(memcmp(&p,&second,sizeof(p))==0);
  assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
  p=snapshot(c); assert(p.live_bytes==16 && p.peak_bytes==16 && p.live_buffers==1);
  assert(p.allocations==0 && p.uploads.commands==0 && p.kernels.commands==0);
  assert(nml_cl_upload(c,x,20,&b,err,sizeof(err))==NML_CL_MEMORY && !b);
  p=snapshot(c); assert(p.allocation_failures==1 && p.uploads.commands==0);
  const char *timing[]={"NIMML_PROFILE_NO_EVENT","NIMML_PROFILE_QUERY_FAIL","NIMML_PROFILE_ORDER","NIMML_PROFILE_SHORT"};
  for (size_t i=0;i<4;++i) {
    assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
    setenv(timing[i],"1",1);
    assert(nml_cl_elementwise(a,a,0,&b,err,sizeof(err))==0 && b);
    unsetenv(timing[i]); nml_cl_buffer_release(b); b=NULL;
    p=snapshot(c);
    assert(p.kernels.commands==1 && p.kernels.completed==1 && p.kernels.timed==0);
    assert(p.kernels.timing_errors==1 && p.kernels.device_ns==0);
    assert(events()==0 && live()==infrastructure+1 && p.live_bytes==16);
  }
  assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
  setenv("NIMML_PROFILE_RELEASE_FAIL","1",1);
  assert(nml_cl_elementwise(a,a,0,&b,err,sizeof(err))==0 && b);
  unsetenv("NIMML_PROFILE_RELEASE_FAIL"); nml_cl_buffer_release(b); b=NULL;
  p=snapshot(c); assert(p.event_release_errors==1 && p.kernels.timed==1 && events()==0);
  const char *failures[]={"NIMML_MOCK_RUN_FAIL","NIMML_PROFILE_FINISH_FAIL","NIMML_MOCK_ARG_FAIL","NIMML_MOCK_ALLOC_FAIL"};
  for (size_t i=0;i<4;++i) {
    assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
    int before_queries=queries();
    setenv("NIMML_PROFILE_ERROR_EVENT","1",1); setenv(failures[i],"1",1);
    assert(nml_cl_elementwise(a,a,0,&b,err,sizeof(err))!=0 && !b);
    unsetenv(failures[i]); unsetenv("NIMML_PROFILE_ERROR_EVENT");
    p=snapshot(c);
    assert(p.kernels.commands==(i<2?1u:0u) && p.kernels.completed==0);
    assert(p.kernels.timed==0 && p.kernels.timing_errors==0 && queries()==before_queries);
    assert(events()==0 && live()==infrastructure+1 && p.live_bytes==16);
  }
  assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
  setenv("NIMML_PROFILE_ERROR_EVENT","1",1); setenv("NIMML_MOCK_WRITE_FAIL","1",1);
  assert(nml_cl_upload(c,x,4,&b,err,sizeof(err))!=0 && !b);
  unsetenv("NIMML_MOCK_WRITE_FAIL"); setenv("NIMML_PROFILE_READ_FAIL","1",1);
  assert(nml_cl_download(a,y,4,err,sizeof(err))!=0);
  unsetenv("NIMML_PROFILE_READ_FAIL"); unsetenv("NIMML_PROFILE_ERROR_EVENT");
  p=snapshot(c);
  assert(p.uploads.commands==1 && p.uploads.completed==0 && p.uploads.bytes==0);
  assert(p.downloads.commands==1 && p.downloads.completed==0 && events()==0);
  assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
  setenv("NIMML_PROFILE_HUGE","1",1);
  for (int i=0;i<2;++i) {
    assert(nml_cl_elementwise(a,a,0,&b,err,sizeof(err))==0);
    nml_cl_buffer_release(b); b=NULL;
  }
  unsetenv("NIMML_PROFILE_HUGE"); p=snapshot(c);
  assert(p.kernels.device_ns==UINT64_MAX && p.counter_overflow==1 && p.kernels.timed==2);
  assert(nml_cl_profile_reset(c,err,sizeof(err))==0);
  nml_cl_buffer *empty=NULL;
  assert(nml_cl_upload(c,NULL,0,&empty,err,sizeof(err))==0);
  assert(nml_cl_download(empty,NULL,0,err,sizeof(err))==0);
  assert(nml_cl_elementwise(empty,empty,0,&b,err,sizeof(err))==0);
  nml_cl_buffer_release(b); b=NULL; nml_cl_buffer_release(empty);
  p=snapshot(c);
  assert(p.counter_overflow==0 && p.allocations==0 && p.uploads.commands==0);
  assert(p.downloads.commands==0 && p.kernels.commands==0 && p.peak_bytes==16);
  nml_cl_buffer_release(a); a=NULL; p=snapshot(c);
  assert(p.frees==1 && p.allocations==0 && p.live_bytes==0 && p.live_buffers==0);
  assert(nml_cl_close(c,err,sizeof(err))==0);
  assert(nml_cl_profile_get(c,&p,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_profile_reset(c,err,sizeof(err))==NML_CL_INVALID);
  nml_cl_release(c); assert(live()==0 && events()==0); dlclose(mock);
  puts("PASS profiling ABI events/counters/failures (NON-COMPUTING mock)");
}
