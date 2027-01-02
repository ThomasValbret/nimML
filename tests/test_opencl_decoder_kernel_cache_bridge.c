#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/decoder_kernel_cache.h"
#include "../src/nimml/backend/opencl/decoder.h"
#include "../src/nimml/backend/opencl/decode.h"
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*Getter)(void);
static Getter live_count,creates,releases,runs;
static char err[2048];
static Getter getter(void *lib,const char *name) {
  void *p=dlsym(lib,name); Getter g;
  assert(p && sizeof(g)==sizeof(p)); memcpy(&g,&p,sizeof(g)); return g;
}
static nml_cl_context *openctx(const char *lib) {
  nml_cl_context *c=NULL; nml_cl_info info;
  assert(nml_cl_open(lib,1,0,0,&c,&info,err,sizeof(err))==0);
  assert(!info.is_gpu); return c;
}
static nml_cl_buffer *upload(nml_cl_context *c,size_t n) {
  float *p=calloc(n,sizeof(float)); assert(p);
  nml_cl_buffer *b=NULL; assert(nml_cl_upload(c,p,n,&b,err,sizeof(err))==0);
  free(p); return b;
}
static nml_cl_decoder_kernel_stats snapshot(nml_cl_context *c) {
  nml_cl_decoder_kernel_stats s;
  assert(nml_cl_decoder_kernel_cache_get(c,&s,err,sizeof(err))==0);
  assert(s.entries<=NML_CL_DECODER_KERNEL_SLOTS && !s.counter_overflow);
  return s;
}
static void enable(nml_cl_context *c,int value) {
  assert(nml_cl_decoder_kernel_cache_set(c,value,err,sizeof(err))==0);
}
static int residual(nml_cl_buffer *a,nml_cl_buffer *w,nml_cl_buffer *skip) {
  nml_cl_buffer *y=NULL;
  int rc=nml_cl_decoder_residual(a,w,skip,2,3,4,&y,err,sizeof(err));
  if(rc) assert(!y);
  else { assert(y && y!=a && y!=w && y!=skip); nml_cl_buffer_release(y); }
  return rc;
}
static int small(nml_cl_buffer *a,nml_cl_buffer *w) {
  nml_cl_buffer *y=NULL;
  int rc=nml_cl_decoder_small_matmul4(a,w,2,3,4,&y,err,sizeof(err));
  if(rc) assert(!y);
  else { assert(y); nml_cl_buffer_release(y); }
  return rc;
}
static void normal(const char *lib) {
  int beforeCreates=creates(),beforeReleases=releases(),beforeRuns=runs();
  nml_cl_context *c=openctx(lib);
  nml_cl_buffer *a=upload(c,6),*w=upload(c,12),*skip=upload(c,8);
  size_t used=nml_cl_used(c); int before=live_count();
  assert(!snapshot(c).enabled && snapshot(c).entries==0);
  for(int j=0;j<2;++j) assert(residual(a,w,skip)==0);
  assert(creates()==beforeCreates+2 && releases()==beforeReleases+2);
  assert(snapshot(c).create_calls==0 && live_count()==before);
  enable(c,1); enable(c,1);
  assert(snapshot(c).enabled && snapshot(c).entries==0);
  assert(creates()==beforeCreates+2);
  for(int j=0;j<3;++j) {
    assert(residual(a,w,skip)==0);
    assert(small(a,w)==0);
  }
  nml_cl_decoder_kernel_stats s=snapshot(c);
  assert(s.entries==2 && s.create_calls==2 && s.creates==2 && s.hits==4);
  assert(s.release_calls==0 && !s.blocked && !s.creation_failures && !s.release_errors);
  assert(creates()==beforeCreates+4 && releases()==beforeReleases+2);
  assert(runs()==beforeRuns+8 && live_count()==before+2 && nml_cl_used(c)==used);
  enable(c,0);
  s=snapshot(c); assert(!s.enabled && !s.entries && s.release_calls==2);
  assert(live_count()==before && releases()==beforeReleases+4);
  enable(c,1);
  assert(residual(a,w,skip)==0);
  s=snapshot(c); assert(s.entries==1 && s.creates==3 && s.hits==4);
  assert(nml_cl_decoder_kernel_cache_set(c,2,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_decoder_kernel_cache_get(c,NULL,err,sizeof(err))==NML_CL_INVALID);
  /* Cached kernels are cleared at close even while buffer refs retain c. */
  assert(nml_cl_close(c,err,sizeof(err))==0);
  assert(live_count()==before && releases()==beforeReleases+5);
  assert(nml_cl_close(c,err,sizeof(err))==0);
  assert(nml_cl_decoder_kernel_cache_set(c,1,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_decoder_kernel_cache_get(c,&s,err,sizeof(err))==NML_CL_INVALID);
  assert(residual(a,w,skip)==NML_CL_INVALID);
  nml_cl_release(c); nml_cl_buffer_release(a); nml_cl_buffer_release(w);
  nml_cl_buffer_release(skip); assert(live_count()==0);
}
static void failures(const char *lib) {
  nml_cl_context *c=openctx(lib);
  nml_cl_buffer *a=upload(c,6),*w=upload(c,12),*skip=upload(c,8);
  size_t used=nml_cl_used(c); int before=live_count();
  enable(c,1);
  setenv("NIMML_KCACHE_CREATE_FAIL","decoder_residual_projection",1);
  assert(residual(a,w,skip)==NML_CL_RUNTIME);
  unsetenv("NIMML_KCACHE_CREATE_FAIL");
  nml_cl_decoder_kernel_stats s=snapshot(c);
  assert(s.create_calls==1 && s.creation_failures==1 && !s.creates && !s.entries);
  setenv("NIMML_KCACHE_ERROR_HANDLE","decoder_residual_projection",1);
  assert(residual(a,w,skip)==NML_CL_RUNTIME);
  unsetenv("NIMML_KCACHE_ERROR_HANDLE");
  s=snapshot(c);
  assert(s.create_calls==2 && s.creation_failures==2 && !s.creates && !s.entries);
  assert(s.release_calls==1 && live_count()==before);
  assert(residual(a,w,skip)==0);
  s=snapshot(c); assert(s.entries==1 && s.creates==1);
  setenv("NIMML_MOCK_ALLOC_FAIL","1",1);
  assert(residual(a,w,skip)==NML_CL_MEMORY);
  unsetenv("NIMML_MOCK_ALLOC_FAIL");
  s=snapshot(c); assert(s.entries==1 && !s.hits && s.creates==1);
  setenv("NIMML_KCACHE_ARG_FAIL","decoder_residual_projection",1);
  assert(residual(a,w,skip)==NML_CL_RUNTIME);
  unsetenv("NIMML_KCACHE_ARG_FAIL");
  s=snapshot(c); assert(!s.entries && s.hits==1 && s.release_calls==2 && !s.blocked);
  assert(residual(a,w,skip)==0 && small(a,w)==0);
  s=snapshot(c); assert(s.entries==2 && s.creates==3);
  setenv("NIMML_KCACHE_FINISH_FAIL","1",1);
  assert(residual(a,w,skip)==NML_CL_MEMORY);
  unsetenv("NIMML_KCACHE_FINISH_FAIL");
  s=snapshot(c);
  assert(s.blocked && s.entries==1 && s.hits==2 && s.release_calls==3);
  int cr=creates(),rel=releases();
  /* Reuse blocked forever; unaffected slots stay owned until close. */
  enable(c,1);
  assert(small(a,w)==0 && residual(a,w,skip)==0);
  assert(creates()==cr+2 && releases()==rel+2);
  s=snapshot(c); assert(s.blocked && s.entries==1 && s.creates==3 && s.hits==2);
  assert(nml_cl_used(c)==used);
  nml_cl_buffer_release(a); nml_cl_buffer_release(w); nml_cl_buffer_release(skip);
  nml_cl_release(c); assert(live_count()==0);
}
static int kv_step(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
                   nml_cl_buffer *ck,nml_cl_buffer *cv) {
  nml_cl_attention_spec s={1,2,1,2,2,2,1,0,0.70710678f};
  nml_cl_buffer *y=NULL;
  int rc=nml_cl_decoder_kv_step(q,k,v,ck,cv,&s,5,&y,err,sizeof(err));
  if(rc) assert(!y);
  else { assert(y); nml_cl_buffer_release(y); }
  return rc;
}
static int prefill_step(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
                        nml_cl_buffer *ck,nml_cl_buffer *cv) {
  nml_cl_attention_spec s={1,2,1,8,8,2,1,0,0.70710678f};
  nml_cl_buffer *y=NULL;
  int rc=nml_cl_decoder_prefill_kv_step(q,k,v,ck,cv,&s,10,&y,err,sizeof(err));
  if(rc) assert(!y);
  else { assert(y); nml_cl_buffer_release(y); }
  return rc;
}
static int vector_step(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
                        nml_cl_buffer *ck,nml_cl_buffer *cv) {
  nml_cl_attention_spec s={1,2,1,8,8,8,1,0,0.35355339f};
  nml_cl_buffer *y=NULL;
  int rc=nml_cl_decoder_prefill_kv_step4(q,k,v,ck,cv,&s,10,&y,err,sizeof(err));
  if(rc) assert(!y);
  else { assert(y); nml_cl_buffer_release(y); }
  return rc;
}
static void nested(const char *lib,int prefill) {
  for(int mode=0;mode<4;++mode) {
    nml_cl_context *c=openctx(lib);
    int tokens=prefill?8:2, capacity=prefill?10:5, width=prefill==2?8:2;
    nml_cl_buffer *q=upload(c,(size_t)tokens*2*width),*k=upload(c,(size_t)tokens*width),
      *v=upload(c,(size_t)tokens*width),*ck=NULL,*cv=NULL;
    assert(nml_cl_kv_create(c,1,1,capacity,width,&ck,&cv,err,sizeof(err))==0);
    int (*step_fn)(nml_cl_buffer*,nml_cl_buffer*,nml_cl_buffer*,nml_cl_buffer*,nml_cl_buffer*)=
      prefill==2?vector_step:prefill?prefill_step:kv_step;
    const char *attn_name=prefill==2?"attention_prefill_scores4":
                          prefill?"attention_prefill_scores":"attention_fused_forward";
    size_t used=nml_cl_used(c); int before=live_count();
    enable(c,1);
    if(mode==0) {
      /* Enclosing attention was acquired before copy creation failed. */
      setenv("NIMML_KCACHE_CREATE_FAIL","kv_copy_pair",1);
      assert(step_fn(q,k,v,ck,cv)==NML_CL_RUNTIME);
      unsetenv("NIMML_KCACHE_CREATE_FAIL");
      nml_cl_decoder_kernel_stats s=snapshot(c);
      assert(!s.entries && s.creates==1 && s.creation_failures==1 && s.release_calls==1);
      assert(!s.blocked && live_count()==before);
      assert(step_fn(q,k,v,ck,cv)==0);
      assert(snapshot(c).entries==2);
    } else {
      assert(step_fn(q,k,v,ck,cv)==0 && step_fn(q,k,v,ck,cv)==0);
      assert(snapshot(c).entries==2 && snapshot(c).hits==2);
      if(mode==1) setenv("NIMML_KCACHE_RUN_FAIL","kv_copy_pair",1);
      if(mode==2) setenv("NIMML_KCACHE_RUN_FAIL",attn_name,1);
      if(mode==3) {
        setenv("NIMML_KCACHE_ARG_FAIL","kv_copy_pair",1);
        setenv("NIMML_KCACHE_RELEASE_FAIL","kv_copy_pair",1);
      }
      assert(step_fn(q,k,v,ck,cv)==NML_CL_RUNTIME);
      unsetenv("NIMML_KCACHE_RUN_FAIL"); unsetenv("NIMML_KCACHE_ARG_FAIL");
      unsetenv("NIMML_KCACHE_RELEASE_FAIL");
      nml_cl_decoder_kernel_stats s=snapshot(c);
      assert(s.blocked && s.entries==(uint64_t)(mode==2));
      assert(s.release_errors==(uint64_t)(mode==3));
      /* Two live borrows in the nested operation, no double release. */
      int cr=creates(),rel=releases();
      assert(step_fn(q,k,v,ck,cv)==0);
      assert(creates()==cr+2 && releases()==rel+2);
      assert(snapshot(c).entries==s.entries && snapshot(c).hits==s.hits);
    }
    assert(nml_cl_used(c)==used);
    nml_cl_buffer_release(q); nml_cl_buffer_release(k); nml_cl_buffer_release(v);
    nml_cl_buffer_release(ck); nml_cl_buffer_release(cv); nml_cl_release(c);
    assert(live_count()==0);
  }
}
static void release_failure(const char *lib) {
  nml_cl_context *c=openctx(lib);
  nml_cl_buffer *a=upload(c,6),*w=upload(c,12),*skip=upload(c,8);
  enable(c,1); assert(residual(a,w,skip)==0);
  setenv("NIMML_KCACHE_RELEASE_FAIL","decoder_residual_projection",1);
  int before=releases();
  assert(nml_cl_close(c,err,sizeof(err))==NML_CL_RUNTIME);
  unsetenv("NIMML_KCACHE_RELEASE_FAIL");
  assert(releases()==before+1 && nml_cl_close(c,err,sizeof(err))==0);
  nml_cl_buffer_release(a); nml_cl_buffer_release(w); nml_cl_buffer_release(skip);
  nml_cl_release(c); assert(live_count()==0 && releases()==before+1);
}
static int wide_matmul(nml_cl_buffer *a,nml_cl_buffer *b,int rows,int inner,int cols) {
  nml_cl_buffer *y=NULL;
  int rc=nml_cl_decoder_prefill_matmul8(a,b,rows,inner,cols,&y,err,sizeof(err));
  if(rc) assert(!y);
  else { assert(y && y!=a && y!=b); nml_cl_buffer_release(y); }
  return rc;
}
static void wide_faults(const char *lib) {
  nml_cl_context *c=openctx(lib);
  nml_cl_buffer *a=upload(c,16*33),*b=upload(c,33*24);
  size_t used=nml_cl_used(c);
  int before=live_count();
  enable(c,1);
  /* Prove eligible geometry dispatches the new name, not GEMM4. */
  setenv("NIMML_KCACHE_CREATE_FAIL","decoder_prefill_gemm8",1);
  assert(wide_matmul(a,b,16,33,24)==NML_CL_RUNTIME);
  unsetenv("NIMML_KCACHE_CREATE_FAIL");
  assert(live_count()==before && !snapshot(c).entries);
  assert(wide_matmul(a,b,16,33,24)==0);
  assert(wide_matmul(a,b,16,33,24)==0);
  nml_cl_decoder_kernel_stats s=snapshot(c);
  assert(s.entries==1 && s.creates==1 && s.hits==1 && s.creation_failures==1);
  setenv("NIMML_MOCK_ALLOC_FAIL","1",1);
  assert(wide_matmul(a,b,16,33,24)==NML_CL_MEMORY);
  unsetenv("NIMML_MOCK_ALLOC_FAIL");
  assert(snapshot(c).hits==1 && snapshot(c).entries==1);
  setenv("NIMML_KCACHE_ARG_FAIL","decoder_prefill_gemm8",1);
  assert(wide_matmul(a,b,16,33,24)==NML_CL_RUNTIME);
  unsetenv("NIMML_KCACHE_ARG_FAIL");
  assert(!snapshot(c).entries && live_count()==before);
  assert(wide_matmul(a,b,16,33,24)==0);
  setenv("NIMML_KCACHE_RUN_FAIL","decoder_prefill_gemm8",1);
  assert(wide_matmul(a,b,16,33,24)==NML_CL_RUNTIME);
  unsetenv("NIMML_KCACHE_RUN_FAIL");
  assert(snapshot(c).blocked && !snapshot(c).entries);
  assert(wide_matmul(a,b,16,33,24)==0 && !snapshot(c).entries);
  assert(wide_matmul(a,b,15,33,24)==NML_CL_INVALID);
  assert(wide_matmul(a,b,16,32,24)==NML_CL_INVALID);
  assert(wide_matmul(a,b,16,33,23)==NML_CL_INVALID);
  assert(wide_matmul(a,b,-1,33,24)==NML_CL_INVALID);
  nml_cl_context *other=openctx(lib);
  nml_cl_buffer *foreign=upload(other,33*24);
  assert(wide_matmul(a,foreign,16,33,24)==NML_CL_INVALID);
  nml_cl_buffer_release(foreign); nml_cl_release(other);
  assert(nml_cl_used(c)==used && live_count()==before);
  assert(nml_cl_close(c,err,sizeof(err))==0);
  assert(wide_matmul(a,b,16,33,24)==NML_CL_INVALID);
  nml_cl_buffer_release(a); nml_cl_buffer_release(b); nml_cl_release(c);
  assert(live_count()==0);
  c=openctx(lib);
  a=upload(c,17*33); b=upload(c,33*24); enable(c,1);
  setenv("NIMML_KCACHE_CREATE_FAIL","decoder_prefill_gemm4",1);
  assert(wide_matmul(a,b,17,33,24)==NML_CL_RUNTIME);
  unsetenv("NIMML_KCACHE_CREATE_FAIL");
  assert(wide_matmul(a,b,17,33,24)==0);
  assert(snapshot(c).entries==1 && snapshot(c).creation_failures==1);
  nml_cl_buffer_release(a); nml_cl_buffer_release(b); nml_cl_release(c);
  assert(live_count()==0);
}
int main(int argc,char **argv) {
  assert(argc==2);
  void *mock=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(mock);
  live_count=getter(mock,"nml_mock_live"); creates=getter(mock,"nml_mock_kernel_creates");
  releases=getter(mock,"nml_mock_kernel_releases"); runs=getter(mock,"nml_mock_kernel_runs");
  normal(argv[1]); failures(argv[1]); nested(argv[1],0); nested(argv[1],1); nested(argv[1],2); release_failure(argv[1]); wide_faults(argv[1]);
  assert(creates()==releases() && live_count()==0);
  dlclose(mock);
  puts("PASS decoder kernel cache: lazy bounded reuse, full rebind, nested faults and close (NON-COMPUTING mock)");
  return 0;
}
