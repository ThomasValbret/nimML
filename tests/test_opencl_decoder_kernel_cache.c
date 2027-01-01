/* Actual CPU OpenCL: same private producer, scoped versus cached kernels.
 * Cache buffers are enabled in both contexts. No profiling in timed scopes. */
#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/decoder_kernel_cache.h"
#include "../src/nimml/backend/opencl/decoder.h"
#include "../src/nimml/backend/opencl/decode.h"
#include "../src/nimml/backend/opencl/normalization.h"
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
static nml_cl_buffer *upload(nml_cl_context *c,size_t n,int salt) {
  float *p=data(n,salt); nml_cl_buffer *b=NULL;
  checked(nml_cl_upload(c,p,n,&b,err,sizeof(err))); free(p); assert(b); return b;
}
static nml_cl_decoder_kernel_stats stats(nml_cl_context *c) {
  nml_cl_decoder_kernel_stats s;
  checked(nml_cl_decoder_kernel_cache_get(c,&s,err,sizeof(err)));
  assert(s.entries<=NML_CL_DECODER_KERNEL_SLOTS && !s.blocked && !s.counter_overflow);
  assert(!s.release_errors && !s.creation_failures);
  return s;
}
typedef struct {
  nml_cl_context *c;
  nml_cl_buffer *a,*w,*skip,*scale,*q,*k,*v,*ck,*cv,*logits;
} Work;
static Work setup(int enabled,int salt) {
  Work x={0}; nml_cl_info info;
  checked(nml_cl_open(NULL,1,0,32*1024*1024,&x.c,&info,err,sizeof(err)));
  assert(!info.is_gpu);
  checked(nml_cl_cache_set_limit(x.c,2*1024*1024,err,sizeof(err)));
  checked(nml_cl_decoder_kernel_cache_set(x.c,enabled,err,sizeof(err)));
  x.a=upload(x.c,2*256,salt); x.w=upload(x.c,256*256,salt+1);
  x.skip=upload(x.c,2*256,salt+2); x.scale=upload(x.c,256,salt+3);
  x.q=upload(x.c,4*32,salt+4); x.k=upload(x.c,2*32,salt+5); x.v=upload(x.c,2*32,salt+6);
  x.logits=upload(x.c,2*3*512,salt+7);
  checked(nml_cl_kv_create(x.c,1,2,64,32,&x.ck,&x.cv,err,sizeof(err)));
  /* Initialize a genuine 63-position prefix outside the measured scope. */
  nml_cl_buffer *q=upload(x.c,4*63*32,salt+8);
  nml_cl_buffer *k=upload(x.c,2*63*32,salt+9);
  nml_cl_buffer *v=upload(x.c,2*63*32,salt+10),*y=NULL;
  nml_cl_attention_spec s={1,4,2,63,63,32,1,0,(float)(1.0/sqrt(32.0))};
  checked(nml_cl_kv_step(q,k,v,x.ck,x.cv,&s,64,&y,err,sizeof(err)));
  nml_cl_buffer_release(y); nml_cl_buffer_release(q); nml_cl_buffer_release(k); nml_cl_buffer_release(v);
  assert(stats(x.c).entries==0);
  return x;
}
static const char *names[]={"residual","rms","kv_step","greedy"};
static const size_t counts[]={512,512,128,2};
static const uint64_t kernels[]={1,1,2,1};
static nml_cl_buffer *run(Work *x,int op) {
  nml_cl_buffer *y=NULL;
  if(op==0) checked(nml_cl_decoder_residual(x->a,x->w,x->skip,2,256,256,&y,err,sizeof(err)));
  else if(op==1) checked(nml_cl_decoder_rms_affine(x->skip,x->scale,2,256,1e-6f,&y,err,sizeof(err)));
  else if(op==2) {
    /* Repeat an append into the same uncommitted suffix. The native
     * API does not publish length; previous 63 positions stay untouched. */
    nml_cl_attention_spec s={1,4,2,1,64,32,1,63,(float)(1.0/sqrt(32.0))};
    checked(nml_cl_decoder_kv_step(x->q,x->k,x->v,x->ck,x->cv,&s,64,&y,err,sizeof(err)));
  } else checked(nml_cl_greedy_last(x->logits,2,3,512,&y,err,sizeof(err)));
  assert(y); return y;
}
static void compare(Work x[2],int op) {
  nml_cl_buffer *a=run(&x[0],op),*b=run(&x[1],op);
  size_t n=counts[op];
  float *p=data(n,0),*q=data(n,1);
  checked(nml_cl_download(a,p,n,err,sizeof(err)));
  checked(nml_cl_download(b,q,n,err,sizeof(err)));
  assert(memcmp(p,q,n*4)==0);
  for(size_t i=0;i<n;++i) assert(isfinite(p[i]));
  free(p); free(q); nml_cl_buffer_release(a); nml_cl_buffer_release(b);
}
static uint64_t now_ns(void) {
  struct timespec t; assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
  return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void bench(Work x[2],int op,FILE *out) {
  uint64_t times[2][15];
  for(int i=-3;i<15;++i) for(int j=0;j<2;++j) {
    int mode=(i+3+j)%2;
    nml_cl_context *c=x[mode].c;
    nml_cl_decoder_kernel_stats before=stats(c);
    nml_cl_cache_stats a,b;
    checked(nml_cl_cache_get(c,&a,err,sizeof(err)));
    uint64_t t=now_ns();
    nml_cl_buffer *y=run(&x[mode],op); nml_cl_buffer_release(y);
    uint64_t elapsed=now_ns()-t;
    checked(nml_cl_cache_get(c,&b,err,sizeof(err)));
    nml_cl_decoder_kernel_stats after=stats(c);
    if(i>=0) {
      assert(elapsed>0 && a.native_creates==b.native_creates && b.reuses==a.reuses+1);
      assert(after.create_calls==before.create_calls && after.release_calls==before.release_calls);
      assert(after.hits==before.hits+(mode?kernels[op]:0));
      times[mode][i]=elapsed;
    }
  }
  fprintf(out,"%s{\"op\":\"%s\",\"scoped_ns\":[",op?",":"",names[op]);
  for(int i=0;i<15;++i) fprintf(out,"%s%" PRIu64,i?",":"",times[0][i]);
  fputs("],\"cached_ns\":[",out);
  for(int i=0;i<15;++i) fprintf(out,"%s%" PRIu64,i?",":"",times[1][i]);
  fputs("]}",out);
}
static void cleanup(Work *x) {
  nml_cl_buffer *all[]={x->a,x->w,x->skip,x->scale,x->q,x->k,x->v,x->ck,x->cv,x->logits};
  for(size_t i=0;i<sizeof(all)/sizeof(all[0]);++i) nml_cl_buffer_release(all[i]);
  assert(nml_cl_used(x->c)==0);
  checked(nml_cl_cache_trim(x->c,err,sizeof(err)));
  nml_cl_cache_stats st; checked(nml_cl_cache_get(x->c,&st,err,sizeof(err)));
  assert(!st.reserved_bytes);
  nml_cl_decoder_kernel_stats before=stats(x->c);
  checked(nml_cl_decoder_kernel_cache_set(x->c,0,err,sizeof(err)));
  nml_cl_decoder_kernel_stats after=stats(x->c);
  assert(!after.entries && !after.enabled && after.release_calls==before.release_calls+before.entries);
  nml_cl_release(x->c);
}
int main(int argc,char **argv) {
  assert(argc==2);
  Work x[2]={setup(0,3),setup(1,3)};
  for(int op=0;op<4;++op) compare(x,op);
  nml_cl_decoder_kernel_stats warmed=stats(x[1].c);
  assert(warmed.creates==5 && warmed.entries==5 && !warmed.hits);
  /* Swap inputs after warmup; retained kernel args must be rebound. */
  for(int mode=0;mode<2;++mode) {
    nml_cl_buffer_release(x[mode].a); nml_cl_buffer_release(x[mode].logits);
    x[mode].a=upload(x[mode].c,2*256,29);
    x[mode].logits=upload(x[mode].c,2*3*512,17);
  }
  for(int op=0;op<4;++op) compare(x,op);
  nml_cl_decoder_kernel_stats rebound=stats(x[1].c);
  assert(rebound.creates==5 && rebound.hits==5);
  FILE *out=fopen(argv[1],"w"); assert(out);
  fputs("{\"schema\":\"nimml-decoder-kernel-cache/v1\",\"success\":true,\"is_gpu\":false,\"warmup_pairs\":3,\"repeats\":15,\"rows\":[",out);
  for(int op=0;op<4;++op) bench(x,op,out);
  nml_cl_decoder_kernel_stats final=stats(x[1].c);
  assert(final.entries==5 && final.creates==5 && final.create_calls==5);
  assert(final.hits==5+18*5 && !final.release_calls);
  assert(!stats(x[0].c).enabled && !stats(x[0].c).creates);
  fprintf(out,"],\"cached_kernel_creates\":%" PRIu64 ",\"cached_kernel_hits\":%" PRIu64 ",\"entries\":%" PRIu64 ",\"steady_state_creates\":0,\"outstanding_device_bytes\":0}\n",
    final.creates,final.hits,final.entries);
  assert(fclose(out)==0);
  cleanup(&x[0]); cleanup(&x[1]);
  puts("PASS actual CPU OpenCL kernel cache: four paired operations, rebinding, zero warmed kernel creates");
  return 0;
}
