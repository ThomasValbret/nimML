#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/attention.h"
#include <assert.h>
#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static char err[2048];
static int (*live_count)(void);
static void (*inject)(int,int);
static nml_cl_context *openctx(const char *lib,size_t limit) {
  nml_cl_context *c=NULL; nml_cl_info info;
  assert(nml_cl_open(lib,1,0,limit,&c,&info,err,sizeof(err))==0);
  return c;
}
static nml_cl_buffer *upload(nml_cl_context *c,float *data,size_t count) {
  nml_cl_buffer *b=NULL;
  assert(nml_cl_upload(c,data,count,&b,err,sizeof(err))==0 && b);
  return b;
}
#define FWD() nml_cl_attention(q,k,v,&s,&y,err,sizeof(err))
#define FUSED() nml_cl_decoder_attention(q,k,v,&s,&y,err,sizeof(err))
#define BWD() nml_cl_attention_backward(q,k,v,g,&s,&dq,&dk,&dv,err,sizeof(err))
int main(int argc,char **argv) {
  assert(argc==2);
  void *stub=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(stub);
  void *symbol=dlsym(stub,"nml_mock_live"); memcpy(&live_count,&symbol,sizeof(symbol));
  symbol=dlsym(stub,"nml_attn_mock_fail"); memcpy(&inject,&symbol,sizeof(symbol));
  assert(live_count && inject);
  float host[12], readback[12];
  for(int i=0;i<12;++i) host[i]=(float)(i+1);
  nml_cl_attention_spec s={1,2,1,2,3,2,1,1,0.70710678f};
  nml_cl_buffer *y=NULL,*dq=NULL,*dk=NULL,*dv=NULL;
  /* Inputs 112 bytes; fail each of two forward/five backward allocations. */
  const size_t room[]={0,32,56,80,112};
  for(int i=0;i<5;++i) {
    nml_cl_context *c=openctx(argv[1],112+room[i]);
    nml_cl_buffer *q=upload(c,host,8),*k=upload(c,host,6),
      *v=upload(c,host,6),*g=upload(c,host,8);
    int before=live_count(); assert(nml_cl_used(c)==112);
    if(i<2) assert(FWD()==NML_CL_MEMORY && !y);
    if(i==0) assert(FUSED()==NML_CL_MEMORY && !y);
    if(i==1) {
      assert(FUSED()==0 && y && nml_cl_used(c)==144);
      nml_cl_buffer_release(y); y=NULL;
    }
    assert(BWD()==NML_CL_MEMORY && !dq && !dk && !dv);
    assert(nml_cl_used(c)==112 && live_count()==before);
    nml_cl_buffer_release(q); nml_cl_buffer_release(k);
    nml_cl_buffer_release(v); nml_cl_buffer_release(g); nml_cl_release(c);
    assert(live_count()==0);
  }
  nml_cl_context *c=openctx(argv[1],0);
  nml_cl_buffer *q=upload(c,host,8),*k=upload(c,host,6),
    *v=upload(c,host,6),*g=upload(c,host,8);
  int before=live_count();
  for(int stage=1;stage<=3;++stage) {
    if(stage<=2) {
      inject(stage,0); assert(FWD()==NML_CL_RUNTIME && !y);
    }
    inject(stage,0);
    assert(BWD()==NML_CL_RUNTIME && !dq && !dk && !dv);
    assert(nml_cl_used(c)==112 && live_count()==before);
  }
  inject(1,0); assert(FUSED()==NML_CL_RUNTIME && !y);
  assert(nml_cl_used(c)==112 && live_count()==before);
  inject(0,1); assert(FUSED()==NML_CL_RUNTIME && !y);
  assert(nml_cl_used(c)==112 && live_count()==before);
  inject(0,1);
  assert(FWD()==NML_CL_RUNTIME && !y);
  assert(BWD()==NML_CL_RUNTIME && !dq && !dk && !dv);
  inject(0,0);
  const char *faults[]={"NIMML_MOCK_ARG_FAIL","NIMML_MOCK_ALLOC_FAIL","NIMML_MOCK_RUN_FAIL"};
  for(int i=0;i<3;++i) {
    setenv(faults[i],"1",1);
    assert(FWD()!=0 && !y);
    assert(FUSED()!=0 && !y);
    assert(BWD()!=0 && !dq && !dk && !dv);
    unsetenv(faults[i]);
    assert(nml_cl_used(c)==112 && live_count()==before);
  }
  nml_cl_attention_spec valid=s;
  for(int i=0;i<15;++i) {
    s=valid;
    switch(i) {
      case 0:s.batch=-1;break;
      case 1:s.query_heads=0;break;
      case 2:s.kv_heads=0;break;
      case 3:s.query_heads=3;s.kv_heads=2;break;
      case 4:s.queries=-1;break;
      case 5:s.keys=0;break;
      case 6:s.width=0;break;
      case 7:s.causal=2;break;
      case 8:s.query_offset=-1;break;
      case 9:s.query_offset=2;break;
      case 10:s.causal=0;break;
      case 11:s.scale=NAN;break;
      case 12:s.scale=0;break;
      case 13:s.width=3;break;
      default:s.batch=INT_MAX;s.query_heads=INT_MAX;s.kv_heads=1;
        s.queries=INT_MAX;s.keys=INT_MAX;s.width=INT_MAX;s.query_offset=0;break;
    }
    assert(FWD()==NML_CL_INVALID && !y);
    assert(FUSED()==NML_CL_INVALID && !y);
    assert(BWD()==NML_CL_INVALID && !dq && !dk && !dv);
  }
  s=valid;
  assert(nml_cl_attention_backward(q,k,v,g,&s,&dq,&dq,&dv,err,sizeof(err))==NML_CL_INVALID);
  nml_cl_context *other=openctx(argv[1],0);
  nml_cl_buffer *foreign=upload(other,host,6);
  assert(nml_cl_attention(q,foreign,v,&s,&y,err,sizeof(err))==NML_CL_INVALID && !y);
  assert(nml_cl_decoder_attention(q,foreign,v,&s,&y,err,sizeof(err))==NML_CL_INVALID && !y);
  assert(nml_cl_decoder_attention(q,k,v,&s,NULL,err,sizeof(err))==NML_CL_INVALID);
  nml_cl_buffer_release(foreign); nml_cl_release(other);
  assert(FWD()==0 && y); nml_cl_buffer_release(y); y=NULL;
  assert(FUSED()==0 && y && nml_cl_used(c)==144);
  nml_cl_buffer_release(y); y=NULL;
  assert(BWD()==0 && dq && dk && dv && dq!=dk && dk!=dv && dq!=dv);
  assert(nml_cl_used(c)==192);
  nml_cl_buffer_release(dq); nml_cl_buffer_release(dk); nml_cl_buffer_release(dv);
  dq=dk=dv=NULL;
  /* Empty query rows and nonempty K/V require zeroing both gradients. */
  nml_cl_buffer *empty=upload(c,NULL,0); s.queries=0; s.query_offset=3;
  assert(nml_cl_attention(empty,k,v,&s,&y,err,sizeof(err))==0 && y);
  nml_cl_buffer_release(y); y=NULL;
  assert(nml_cl_decoder_attention(empty,k,v,&s,&y,err,sizeof(err))==0 && y);
  nml_cl_buffer_release(y); y=NULL;
  inject(2,0);
  assert(nml_cl_attention_backward(empty,k,v,empty,&s,&dq,&dk,&dv,err,sizeof(err))==NML_CL_RUNTIME);
  assert(!dq && !dk && !dv && nml_cl_used(c)==112);
  inject(0,0);
  assert(nml_cl_attention_backward(empty,k,v,empty,&s,&dq,&dk,&dv,err,sizeof(err))==0);
  nml_cl_buffer_release(dq); nml_cl_buffer_release(dk); nml_cl_buffer_release(dv);
  dq=dk=dv=NULL; nml_cl_buffer_release(empty);
  assert(nml_cl_used(c)==112 && live_count()==before);
  assert(nml_cl_download(q,readback,8,err,sizeof(err))==0 && memcmp(host,readback,32)==0);
  s=valid; assert(nml_cl_close(c,err,sizeof(err))==0);
  assert(FWD()==NML_CL_INVALID && !y);
  assert(FUSED()==NML_CL_INVALID && !y);
  assert(BWD()==NML_CL_INVALID && !dq && !dk && !dv);
  nml_cl_release(c);
  nml_cl_buffer_release(q); nml_cl_buffer_release(k);
  nml_cl_buffer_release(v); nml_cl_buffer_release(g);
  assert(live_count()==0); dlclose(stub);
  puts("PASS attention native allocation, failure, ownership (NON-COMPUTING mock)");
  return 0;
}
