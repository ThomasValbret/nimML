#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/decode.h"
#include <assert.h>
#include <dlfcn.h>
#include <limits.h>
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
  assert(nml_cl_upload(c,data,count,&b,err,sizeof(err))==0 && b); return b;
}
#define STEP() nml_cl_kv_step(q,k,v,ck,cv,&s,5,&y,err,sizeof(err))
#define FUSED_STEP() nml_cl_decoder_kv_step(q,k,v,ck,cv,&s,5,&y,err,sizeof(err))
#define SNAP() nml_cl_kv_snapshot(ck,cv,1,1,5,2,2,&sk,&sv,err,sizeof(err))
#define ROPE() nml_cl_rope(q,table,1,2,2,2,2,5,3,1,0,&y,err,sizeof(err))
int main(int argc,char **argv) {
  assert(argc==2);
  void *stub=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(stub);
  void *symbol=dlsym(stub,"nml_mock_live"); memcpy(&live_count,&symbol,sizeof(symbol));
  symbol=dlsym(stub,"nml_decode_mock_fail"); memcpy(&inject,&symbol,sizeof(symbol));
  assert(live_count && inject);
  float host[16], observed[16];
  for(int i=0;i<16;++i) host[i]=(float)i;
  nml_cl_buffer *ck=NULL,*cv=NULL,*y=NULL,*sk=NULL,*sv=NULL;
  for(size_t budget=39;budget<=40;++budget) {
    nml_cl_context *c=openctx(argv[1],budget);
    int before=live_count();
    assert(nml_cl_kv_create(c,1,1,5,2,&ck,&cv,err,sizeof(err))==NML_CL_MEMORY);
    assert(!ck && !cv && nml_cl_used(c)==0 && live_count()==before);
    nml_cl_release(c); assert(live_count()==0);
  }
  /* 80 bytes storage + 64 bytes chunk inputs. Fail output or statistics. */
  for(int extra=0;extra<=32;extra+=32) {
    nml_cl_context *c=openctx(argv[1],144+(size_t)extra);
    assert(nml_cl_kv_create(c,1,1,5,2,&ck,&cv,err,sizeof(err))==0);
    nml_cl_buffer *q=upload(c,host,8),*k=upload(c,host,4),*v=upload(c,host,4);
    nml_cl_attention_spec s={1,2,1,2,4,2,1,2,0.70710678f};
    int before=live_count();
    assert(STEP()==NML_CL_MEMORY && !y && nml_cl_used(c)==144 && live_count()==before);
    if(extra==0) assert(FUSED_STEP()==NML_CL_MEMORY && !y);
    else {
      assert(FUSED_STEP()==0 && y && nml_cl_used(c)==176);
      nml_cl_buffer_release(y); y=NULL;
    }
    assert(nml_cl_used(c)==144 && live_count()==before);
    nml_cl_buffer_release(q); nml_cl_buffer_release(k); nml_cl_buffer_release(v);
    nml_cl_buffer_release(ck); nml_cl_buffer_release(cv); ck=cv=NULL;
    nml_cl_release(c); assert(live_count()==0);
  }
  nml_cl_context *c=openctx(argv[1],0);
  assert(nml_cl_kv_create(c,1,1,5,2,&ck,&cv,err,sizeof(err))==0);
  nml_cl_buffer *q=upload(c,host,8),*k=upload(c,host,4),*v=upload(c,host,4);
  nml_cl_buffer *table=upload(c,host,10);
  nml_cl_attention_spec s={1,2,1,2,4,2,1,2,0.70710678f};
  int before=live_count(); size_t used=nml_cl_used(c); assert(used==184);
  for(int stage=1;stage<=3;++stage) {
    inject(stage,0); assert(STEP()==NML_CL_RUNTIME && !y);
    assert(nml_cl_used(c)==used && live_count()==before);
  }
  for(int stage=1;stage<=2;++stage) {
    inject(stage,0); assert(FUSED_STEP()==NML_CL_RUNTIME && !y);
    assert(nml_cl_used(c)==used && live_count()==before);
  }
  inject(0,1); assert(FUSED_STEP()==NML_CL_RUNTIME && !y);
  inject(0,1); assert(STEP()==NML_CL_RUNTIME && !y);
  assert(SNAP()==NML_CL_RUNTIME && !sk && !sv);
  assert(ROPE()==NML_CL_RUNTIME && !y);
  inject(0,0);
  const char *faults[]={"NIMML_MOCK_ARG_FAIL","NIMML_MOCK_ALLOC_FAIL","NIMML_MOCK_RUN_FAIL"};
  for(int i=0;i<3;++i) {
    setenv(faults[i],"1",1);
    assert(STEP()!=0 && !y);
    assert(FUSED_STEP()!=0 && !y);
    assert(SNAP()!=0 && !sk && !sv);
    assert(ROPE()!=0 && !y);
    unsetenv(faults[i]); assert(nml_cl_used(c)==used && live_count()==before);
  }
  nml_cl_attention_spec valid=s;
  for(int i=0;i<10;++i) {
    s=valid;
    switch(i) {
      case 0:s.query_offset=-1;break;
      case 1:s.query_offset=4;break;
      case 2:s.keys=3;break;
      case 3:s.causal=0;break;
      case 4:s.queries=0;break;
      case 5:s.kv_heads=0;break;
      case 6:s.query_heads=0;break;
      case 7:s.width=0;break;
      case 8:s.batch=2;break;
      default:s.scale=0;break;
    }
    assert(STEP()==NML_CL_INVALID && !y);
    assert(FUSED_STEP()==NML_CL_INVALID && !y);
  }
  s=valid;
  assert(nml_cl_kv_create(c,1,1,5,2,&sk,&sk,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_kv_snapshot(ck,cv,1,1,5,2,6,&sk,&sv,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_kv_step(q,k,v,ck,ck,&s,5,&y,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_rope(q,table,1,2,2,2,2,5,4,1,0,&y,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_rope(q,table,1,2,2,2,1,5,0,1,0,&y,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_rope(q,table,1,2,2,2,2,5,0,2,0,&y,err,sizeof(err))==NML_CL_INVALID);
  nml_cl_context *other=openctx(argv[1],0);
  nml_cl_buffer *foreign=upload(other,host,4);
  assert(nml_cl_kv_step(q,foreign,v,ck,cv,&s,5,&y,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_decoder_kv_step(q,foreign,v,ck,cv,&s,5,&y,err,sizeof(err))==NML_CL_INVALID && !y);
  assert(nml_cl_decoder_kv_step(q,k,v,ck,cv,&s,5,NULL,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_decoder_kv_step(q,k,v,ck,ck,&s,5,&y,err,sizeof(err))==NML_CL_INVALID);
  nml_cl_buffer_release(foreign); nml_cl_release(other);
  assert(STEP()==0 && y); nml_cl_buffer_release(y); y=NULL;
  assert(FUSED_STEP()==0 && y && nml_cl_used(c)==used+32);
  nml_cl_buffer_release(y); y=NULL;
  assert(SNAP()==0 && sk && sv && sk!=sv);
  nml_cl_buffer_release(sk); nml_cl_buffer_release(sv); sk=sv=NULL;
  assert(nml_cl_kv_snapshot(ck,cv,1,1,5,2,0,&sk,&sv,err,sizeof(err))==0);
  assert(nml_cl_download(sk,NULL,0,err,sizeof(err))==0);
  nml_cl_buffer_release(sk); nml_cl_buffer_release(sv); sk=sv=NULL;
  assert(ROPE()==0 && y); nml_cl_buffer_release(y); y=NULL;
  assert(nml_cl_used(c)==used && live_count()==before);
  assert(nml_cl_download(q,observed,8,err,sizeof(err))==0 && memcmp(host,observed,32)==0);
  assert(nml_cl_close(c,err,sizeof(err))==0);
  assert(STEP()==NML_CL_INVALID && SNAP()==NML_CL_INVALID && ROPE()==NML_CL_INVALID);
  assert(FUSED_STEP()==NML_CL_INVALID && !y);
  nml_cl_release(c);
  nml_cl_buffer_release(q); nml_cl_buffer_release(k); nml_cl_buffer_release(v);
  nml_cl_buffer_release(table); nml_cl_buffer_release(ck); nml_cl_buffer_release(cv);
  assert(live_count()==0); dlclose(stub);
  puts("PASS native KV/RoPE ownership, rollback and error paths (NON-COMPUTING mock)");
  return 0;
}
