#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/buffer_cache.h"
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
static nml_cl_cache_stats stats(nml_cl_context *c) {
  nml_cl_cache_stats s;
  assert(nml_cl_cache_get(c,&s,err,sizeof(err))==0);
  assert(s.reserved_bytes==s.live_bytes+s.cached_bytes);
  assert(s.cached_buffers<=128 && s.cached_bytes<=s.limit_bytes);
  assert(s.live_bytes==nml_cl_used(c));
  assert(s.peak_reserved_bytes>=s.reserved_bytes);
  return s;
}
static nml_cl_context *openctx(const char *lib,size_t limit) {
  nml_cl_context *c=NULL; nml_cl_info info;
  assert(nml_cl_open(lib,1,0,limit,&c,&info,err,sizeof(err))==0); return c;
}
static nml_cl_buffer *upload(nml_cl_context *c,float *data,size_t count) {
  nml_cl_buffer *b=NULL;
  assert(nml_cl_upload(c,data,count,&b,err,sizeof(err))==0 && b); return b;
}
static void enable(nml_cl_context *c,size_t bytes) {
  assert(nml_cl_cache_set_limit(c,bytes,err,sizeof(err))==0);
}
int main(int argc,char **argv) {
  assert(argc==2);
  void *mock=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(mock);
  Getter live=getter(mock,"nml_mock_live"), creates=getter(mock,"nml_mock_create_calls"),
         releases=getter(mock,"nml_mock_release_calls");
  float x[32],y[32],observed[32];
  for (int i=0;i<32;++i) { x[i]=(float)i; y[i]=(float)(-i-1); }
  nml_cl_context *c=openctx(argv[1],64);
  int infrastructure=live(), start_create=creates(), start_release=releases();
  nml_cl_buffer *a=upload(c,x,4);
  nml_cl_buffer_release(a);
  nml_cl_cache_stats s=stats(c);
  assert(s.limit_bytes==0 && s.cached_bytes==0 && s.native_creates==1 && s.release_calls==1);
  assert(live()==infrastructure && creates()==start_create+1 && releases()==start_release+1);
  enable(c,64);
  a=upload(c,x,4);
  nml_cl_buffer_release(a);
  s=stats(c); assert(s.cached_bytes==16 && s.live_bytes==0);
  int prev=creates();
  a=upload(c,y,4);
  assert(creates()==prev && stats(c).reuses==1);
  assert(nml_cl_download(a,observed,4,err,sizeof(err))==0 && memcmp(y,observed,16)==0);
  nml_cl_buffer *b=upload(c,x,4);
  assert(creates()==prev+1);
  assert(nml_cl_download(a,observed,4,err,sizeof(err))==0 && memcmp(y,observed,16)==0);
  nml_cl_buffer_release(b);
  b=upload(c,x,8);
  nml_cl_buffer_release(b);
  assert(stats(c).reserved_bytes==64);
  b=upload(c,x,12);
  s=stats(c); assert(s.reserved_bytes==64 && s.cached_bytes==0 && s.evictions==2);
  nml_cl_buffer *out=NULL;
  assert(nml_cl_upload(c,x,1,&out,err,sizeof(err))==NML_CL_MEMORY && !out);
  assert(stats(c).reserved_bytes==64);
  nml_cl_buffer_release(a); nml_cl_buffer_release(b);
  enable(c,16);
  s=stats(c); assert(s.cached_bytes<=16 && s.live_bytes==0);
  assert(nml_cl_cache_trim(c,err,sizeof(err))==0);
  assert(stats(c).limit_bytes==16 && stats(c).reserved_bytes==0);
  nml_cl_buffer *empty=upload(c,NULL,0); nml_cl_buffer_release(empty);
  assert(stats(c).cached_buffers==0);
  enable(c,0);
  nml_cl_release(c); assert(live()==0);

  /* Fixed metadata bound, no host allocation in release path. */
  c=openctx(argv[1],0); enable(c,4096);
  nml_cl_buffer *items[130];
  for (int i=0;i<130;++i) items[i]=upload(c,x,1);
  for (int i=0;i<130;++i) nml_cl_buffer_release(items[i]);
  s=stats(c); assert(s.cached_buffers==128 && s.cached_bytes==512 && s.evictions==2);
  assert(s.native_creates==130 && s.release_calls==2);
  a=upload(c,x,1); assert(stats(c).reuses==1);
  assert(nml_cl_close(c,err,sizeof(err))==0);
  assert(nml_cl_cache_get(c,&s,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_cache_set_limit(c,32,err,sizeof(err))==NML_CL_INVALID);
  nml_cl_release(c); nml_cl_buffer_release(a);
  assert(live()==0);

  /* Retry driver memory pressure only after evicting idle storage. */
  c=openctx(argv[1],0); enable(c,256);
  a=upload(c,x,4); nml_cl_buffer_release(a);
  setenv("NIMML_CACHE_CREATE_ONCE","1",1);
  b=upload(c,y,8);
  s=stats(c); assert(s.create_calls==3 && s.native_creates==2 && s.evictions==1);
  assert(s.cached_bytes==0 && s.live_bytes==32);
  nml_cl_buffer_release(b);
  setenv("NIMML_MOCK_ALLOC_FAIL","1",1);
  assert(nml_cl_upload(c,x,4,&out,err,sizeof(err))==NML_CL_MEMORY && !out);
  unsetenv("NIMML_MOCK_ALLOC_FAIL");
  assert(stats(c).reserved_bytes==0 && !stats(c).blocked);
  a=upload(c,x,4); nml_cl_buffer_release(a);
  nml_cl_release(c); assert(live()==0);

  /* An uncertain command completion permanently blocks reuse. */
  const char *faults[]={"NIMML_MOCK_RUN_FAIL","NIMML_PROFILE_FINISH_FAIL",
    "NIMML_MOCK_WRITE_FAIL","NIMML_PROFILE_READ_FAIL"};
  for (size_t i=0;i<4;++i) {
    c=openctx(argv[1],0); enable(c,256);
    a=upload(c,x,4); b=upload(c,y,8); nml_cl_buffer_release(b);
    setenv(faults[i],"1",1);
    if (i<2) assert(nml_cl_elementwise(a,a,0,&out,err,sizeof(err))!=0 && !out);
    else if (i==2) assert(nml_cl_upload(c,x,8,&out,err,sizeof(err))!=0 && !out);
    else assert(nml_cl_download(a,observed,4,err,sizeof(err))!=0);
    unsetenv(faults[i]);
    s=stats(c); assert(s.blocked && s.limit_bytes==0 && s.cached_bytes==0 && s.live_bytes==16);
    assert(nml_cl_cache_set_limit(c,64,err,sizeof(err))==NML_CL_INVALID);
    assert(nml_cl_download(a,observed,4,err,sizeof(err))==0 && memcmp(observed,x,16)==0);
    nml_cl_buffer_release(a); assert(stats(c).reserved_bytes==0);
    nml_cl_release(c); assert(live()==0);
  }

  /* Release-error accounting must not claim reliable physical reclamation. */
  c=openctx(argv[1],0); enable(c,256);
  a=upload(c,x,4); nml_cl_buffer_release(a);
  setenv("NIMML_CACHE_RELEASE_FAIL","1",1);
  assert(nml_cl_cache_trim(c,err,sizeof(err))==NML_CL_RUNTIME);
  unsetenv("NIMML_CACHE_RELEASE_FAIL");
  s=stats(c); assert(s.blocked && s.release_errors==1 && s.reserved_bytes==0);
  assert(nml_cl_cache_set_limit(c,64,err,sizeof(err))==NML_CL_INVALID);
  nml_cl_release(c); assert(live()==0);

  /* Context isolation and close with live storage. */
  c=openctx(argv[1],0); enable(c,64);
  nml_cl_context *other=openctx(argv[1],0); enable(other,64);
  a=upload(c,x,4); nml_cl_buffer_release(a);
  b=upload(other,y,4);
  assert(stats(c).cached_bytes==16 && stats(other).native_creates==1 && stats(other).reuses==0);
  nml_cl_release(c);
  nml_cl_release(other); nml_cl_buffer_release(b);
  assert(live()==0); dlclose(mock);
  puts("PASS OpenCL exact-size cache, budget, retry and lifetime (NON-COMPUTING mock)");
  return 0;
}
