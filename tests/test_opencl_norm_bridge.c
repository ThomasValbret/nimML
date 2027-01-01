#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/normalization.h"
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
#define PREPARE(mode) nml_cl_norm_prepare(x,2,3,mode,1e-5f,&z,&iv,err,sizeof(err))
#define AFFINE(mode) nml_cl_norm_affine(x,s,mode==0?b:NULL,2,3,mode,&y,err,sizeof(err))
#define BACKWARD(mode) nml_cl_norm_backward(x,v,s,g,2,3,mode,&dx,&ds,&db,err,sizeof(err))
static void test_fused_rms(const char *lib) {
  float host[6]={1,2,3,4,5,6}, copy[6];
  for(int mode=0;mode<2;++mode) {
    nml_cl_context *ctx=openctx(lib,mode==0?36:0);
    nml_cl_buffer *x=upload(ctx,host,6),*s=upload(ctx,host,3),*y=NULL;
    int before=live_count(); size_t used=nml_cl_used(ctx); assert(used==36);
#define FUSED() nml_cl_decoder_rms_affine(x,s,2,3,1e-5f,&y,err,sizeof(err))
    if(mode==0) assert(FUSED()==NML_CL_MEMORY && !y);
    else {
      for(int type=0;type<2;++type) {
        inject(type?0:1,type?1:0);
        assert(FUSED()==NML_CL_RUNTIME && !y);
        assert(nml_cl_used(ctx)==used && live_count()==before);
      }
      inject(0,0);
      const char *faults[]={"NIMML_MOCK_ARG_FAIL","NIMML_MOCK_ALLOC_FAIL","NIMML_MOCK_RUN_FAIL"};
      for(int i=0;i<3;++i) {
        setenv(faults[i],"1",1); assert(FUSED()!=0 && !y);
        unsetenv(faults[i]); assert(nml_cl_used(ctx)==used && live_count()==before);
      }
      const float eps[]={0,-1,NAN,INFINITY};
      for(int i=0;i<4;++i)
        assert(nml_cl_decoder_rms_affine(x,s,2,3,eps[i],&y,err,sizeof(err))==NML_CL_INVALID && !y);
      assert(nml_cl_decoder_rms_affine(x,s,0,3,1e-5f,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_rms_affine(x,s,8,3,1e-5f,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_rms_affine(x,s,2,4097,1e-5f,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_rms_affine(x,s,3,2,1e-5f,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_rms_affine(x,s,2,3,1e-5f,NULL,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_context *other=openctx(lib,0);
      nml_cl_buffer *foreign=upload(other,host,3);
      assert(nml_cl_decoder_rms_affine(x,foreign,2,3,1e-5f,&y,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_buffer_release(foreign); nml_cl_release(other);
      assert(FUSED()==0 && y && nml_cl_used(ctx)==used+24);
      nml_cl_buffer_release(y); y=NULL;
      assert(nml_cl_download(x,copy,6,err,sizeof(err))==0 && memcmp(copy,host,24)==0);
      assert(nml_cl_download(s,copy,3,err,sizeof(err))==0 && memcmp(copy,host,12)==0);
      assert(nml_cl_close(ctx,err,sizeof(err))==0);
      assert(FUSED()==NML_CL_INVALID && !y);
    }
#undef FUSED
    assert(nml_cl_used(ctx)==used && live_count()==before);
    nml_cl_buffer_release(x); nml_cl_buffer_release(s); nml_cl_release(ctx);
    assert(live_count()==0);
  }
  puts("PASS fused RMS native geometry, ownership and errors (NON-COMPUTING mock)");
}
int main(int argc,char **argv) {
  assert(argc==2);
  void *stub=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(stub);
  void *symbol=dlsym(stub,"nml_mock_live"); memcpy(&live_count,&symbol,sizeof(symbol));
  symbol=dlsym(stub,"nml_norm_mock_fail"); memcpy(&inject,&symbol,sizeof(symbol));
  assert(live_count && inject);
  float host[6]={1,2,3,4,5,6}, readback[6];
  nml_cl_buffer *z=NULL,*iv=NULL,*y=NULL,*dx=NULL,*ds=NULL,*db=NULL;
  /* Fail at either allocation in preparation. */
  for(int room=0;room<=24;room+=24) {
    nml_cl_context *ctx=openctx(argv[1],24+(size_t)room);
    nml_cl_buffer *x=upload(ctx,host,6);
    int before=live_count();
    assert(PREPARE(0)==NML_CL_MEMORY && !z && !iv);
    assert(nml_cl_used(ctx)==24 && live_count()==before);
    nml_cl_buffer_release(x); nml_cl_release(ctx); assert(live_count()==0);
  }
  /* Fail at each of the three LayerNorm gradient allocations. */
  const size_t room[]={0,24,36};
  for(int i=0;i<3;++i) {
    nml_cl_context *ctx=openctx(argv[1],68+room[i]);
    nml_cl_buffer *x=upload(ctx,host,6),*v=upload(ctx,host,2),
      *s=upload(ctx,host,3),*g=upload(ctx,host,6);
    int before=live_count();
    assert(BACKWARD(0)==NML_CL_MEMORY && !dx && !ds && !db);
    assert(nml_cl_used(ctx)==68 && live_count()==before);
    nml_cl_buffer_release(x); nml_cl_buffer_release(v);
    nml_cl_buffer_release(s); nml_cl_buffer_release(g);
    nml_cl_release(ctx); assert(live_count()==0);
  }
  nml_cl_context *ctx=openctx(argv[1],0);
  nml_cl_buffer *x=upload(ctx,host,6),*v=upload(ctx,host,2),
    *s=upload(ctx,host,3),*b=upload(ctx,host,3),*g=upload(ctx,host,6);
  int before=live_count();
  assert(nml_cl_used(ctx)==80);
  for(int mode=0;mode<2;++mode) {
    for(int stage=1;stage<=2;++stage) for(int type=0;type<2;++type) {
      inject(type?0:stage,type?stage:0);
      assert(BACKWARD(mode)==NML_CL_RUNTIME && !dx && !ds && !db);
      assert(nml_cl_used(ctx)==80 && live_count()==before);
    }
    for(int type=0;type<2;++type) {
      inject(type?0:1,type?1:0);
      assert(PREPARE(mode)==NML_CL_RUNTIME && !z && !iv);
      inject(type?0:1,type?1:0);
      assert(AFFINE(mode)==NML_CL_RUNTIME && !y);
      assert(nml_cl_used(ctx)==80 && live_count()==before);
    }
    inject(0,0);
    const char *faults[]={"NIMML_MOCK_ARG_FAIL","NIMML_MOCK_RUN_FAIL","NIMML_MOCK_ALLOC_FAIL"};
    for(int i=0;i<3;++i) {
      setenv(faults[i],"1",1);
      assert(PREPARE(mode)!=0 && !z && !iv);
      assert(AFFINE(mode)!=0 && !y);
      assert(BACKWARD(mode)!=0 && !dx && !ds && !db);
      unsetenv(faults[i]); assert(nml_cl_used(ctx)==80 && live_count()==before);
    }
    assert(PREPARE(mode)==0 && z && iv && z!=iv);
    nml_cl_buffer_release(z); nml_cl_buffer_release(iv); z=iv=NULL;
    assert(AFFINE(mode)==0 && y); nml_cl_buffer_release(y); y=NULL;
    assert(BACKWARD(mode)==0 && dx && ds && (mode==0 ? db!=NULL : db==NULL));
    assert(dx!=ds && dx!=db && ds!=db);
    assert(nml_cl_used(ctx)==80+24+12+(mode==0?12:0));
    nml_cl_buffer_release(dx); nml_cl_buffer_release(ds); nml_cl_buffer_release(db);
    dx=ds=db=NULL;
    assert(nml_cl_used(ctx)==80 && live_count()==before);
  }
  const int rows[]={-1,1,INT_MAX,2,2}, widths[]={3,3,INT_MAX,0,-1};
  for(int i=0;i<5;++i) {
    assert(nml_cl_norm_prepare(x,rows[i],widths[i],0,1e-5f,&z,&iv,err,sizeof(err))==NML_CL_INVALID);
    assert(nml_cl_norm_affine(x,s,b,rows[i],widths[i],0,&y,err,sizeof(err))==NML_CL_INVALID);
    assert(nml_cl_norm_backward(x,v,s,g,rows[i],widths[i],0,&dx,&ds,&db,err,sizeof(err))==NML_CL_INVALID);
  }
  const float eps[]={0,-1,NAN,INFINITY};
  for(int i=0;i<4;++i)
    assert(nml_cl_norm_prepare(x,2,3,0,eps[i],&z,&iv,err,sizeof(err))==NML_CL_INVALID);
  assert(PREPARE(2)==NML_CL_INVALID && AFFINE(2)==NML_CL_INVALID && BACKWARD(2)==NML_CL_INVALID);
  assert(nml_cl_norm_prepare(x,2,3,0,1e-5f,&z,&z,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_norm_backward(x,v,s,g,2,3,0,&dx,&dx,&db,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_norm_affine(x,s,b,2,3,1,&y,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_norm_affine(x,s,NULL,2,3,0,&y,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_norm_backward(x,s,s,g,2,3,0,&dx,&ds,&db,err,sizeof(err))==NML_CL_INVALID);
  nml_cl_context *other=openctx(argv[1],0);
  nml_cl_buffer *foreign=upload(other,host,3);
  assert(nml_cl_norm_affine(x,foreign,b,2,3,0,&y,err,sizeof(err))==NML_CL_INVALID);
  assert(nml_cl_norm_backward(x,v,foreign,g,2,3,0,&dx,&ds,&db,err,sizeof(err))==NML_CL_INVALID);
  nml_cl_buffer_release(foreign); nml_cl_release(other);
  nml_cl_buffer *empty=upload(ctx,NULL,0);
  for(int mode=0;mode<2;++mode) {
    assert(nml_cl_norm_prepare(empty,0,3,mode,1e-5f,&z,&iv,err,sizeof(err))==0);
    assert(nml_cl_norm_affine(z,s,mode==0?b:NULL,0,3,mode,&y,err,sizeof(err))==0);
    assert(nml_cl_norm_backward(z,iv,s,empty,0,3,mode,&dx,&ds,&db,err,sizeof(err))==0);
    assert(nml_cl_used(ctx)==80+12+(mode==0?12:0));
    nml_cl_buffer_release(z); nml_cl_buffer_release(iv); nml_cl_buffer_release(y);
    nml_cl_buffer_release(dx); nml_cl_buffer_release(ds); nml_cl_buffer_release(db);
    z=iv=y=dx=ds=db=NULL;
  }
  nml_cl_buffer_release(empty);
  assert(nml_cl_used(ctx)==80 && live_count()==before);
  assert(nml_cl_download(x,readback,6,err,sizeof(err))==0 && memcmp(host,readback,sizeof(host))==0);
  assert(nml_cl_close(ctx,err,sizeof(err))==0);
  assert(PREPARE(0)==NML_CL_INVALID && AFFINE(0)==NML_CL_INVALID && BACKWARD(0)==NML_CL_INVALID);
  assert(!z && !iv && !y && !dx && !ds && !db);
  nml_cl_release(ctx);
  nml_cl_buffer_release(x); nml_cl_buffer_release(v); nml_cl_buffer_release(s);
  nml_cl_buffer_release(b); nml_cl_buffer_release(g);
  assert(live_count()==0);
  test_fused_rms(argv[1]); dlclose(stub);
  puts("PASS normalization native allocation, failure, ownership (NON-COMPUTING mock)");
  return 0;
}
