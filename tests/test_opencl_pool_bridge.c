#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/pooling.h"
#include <assert.h>
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc,char **argv) {
  assert(argc==2); char error[2048]; nml_cl_info info;
  void *stub=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(stub);
  int (*live)(void); void *symbol=dlsym(stub,"nml_mock_live");
  memcpy(&live,&symbol,sizeof(symbol)); assert(live);
  nml_cl_context *ctx=NULL;
  nml_cl_buffer *x=NULL,*g=NULL,*out=NULL;
  float data[16],grad[4]={1,2,3,4},copy[16];
  for(int i=0;i<16;++i) data[i]=(float)i;
  nml_cl_pool2d_spec s={1,1,4,4,2,2,2,2,0};
  assert(nml_cl_open(argv[1],1,0,0,&ctx,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,data,16,&x,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,grad,4,&g,error,sizeof(error))==0);
  int before=live();
  for(int mode=0;mode<2;++mode) for(int bwd=0;bwd<2;++bwd) {
    s.mode=mode;
    for(int stage=0;stage<4;++stage) {
      const char *keys[]={"NIMML_MOCK_ALLOC_FAIL","NIMML_MOCK_POOL_CREATE_FAIL",
                          "NIMML_MOCK_ARG_FAIL","NIMML_MOCK_RUN_FAIL"};
      setenv(keys[stage],"1",1);
      assert(nml_cl_pool2d(x,g,&s,bwd,&out,error,sizeof(error))!=0 && !out);
      unsetenv(keys[stage]);
      assert(nml_cl_used(ctx)==80 && live()==before);
      assert(nml_cl_download(x,copy,16,error,sizeof(error))==0 && memcmp(copy,data,sizeof(data))==0);
      assert(nml_cl_download(g,copy,4,error,sizeof(error))==0 && memcmp(copy,grad,sizeof(grad))==0);
    }
    assert(nml_cl_pool2d(x,g,&s,bwd,&out,error,sizeof(error))==0 && out);
    assert(nml_cl_used(ctx)==(size_t)(80+(bwd?64:16)));
    nml_cl_buffer_release(out); out=NULL;
    assert(nml_cl_used(ctx)==80 && live()==before);
  }
  assert(nml_cl_pool2d(x,g,&s,2,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  assert(nml_cl_pool2d(x,x,&s,1,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  assert(nml_cl_pool2d(x,g,NULL,0,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  for(int mode=0;mode<6;++mode) {
    nml_cl_pool2d_spec invalid=s;
    if(mode==0) invalid.sh=0;
    if(mode==1) invalid.kh=5;
    if(mode==2) invalid.mode=2;
    if(mode==3) invalid.n=-1;
    if(mode==4) invalid.w=3;
    if(mode==5) { invalid.n=INT_MAX; invalid.c=INT_MAX; invalid.h=INT_MAX; invalid.w=INT_MAX; }
    assert(nml_cl_pool2d(x,g,&invalid,0,&out,error,sizeof(error))==NML_CL_INVALID && !out);
    assert(nml_cl_used(ctx)==80 && live()==before);
  }
  nml_cl_buffer *empty=NULL;
  assert(nml_cl_upload(ctx,NULL,0,&empty,error,sizeof(error))==0);
  nml_cl_pool2d_spec zero=s; zero.n=0;
  for(int bwd=0;bwd<2;++bwd) {
    assert(nml_cl_pool2d(empty,empty,&zero,bwd,&out,error,sizeof(error))==0 && out);
    assert(nml_cl_download(out,NULL,0,error,sizeof(error))==0);
    nml_cl_buffer_release(out); out=NULL;
  }
  nml_cl_buffer_release(empty);
  nml_cl_context *other=NULL; nml_cl_buffer *foreign=NULL;
  assert(nml_cl_open(argv[1],1,0,0,&other,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(other,grad,4,&foreign,error,sizeof(error))==0);
  assert(nml_cl_pool2d(x,foreign,&s,1,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  nml_cl_buffer_release(foreign); nml_cl_release(other);
  assert(nml_cl_close(ctx,error,sizeof(error))==0);
  assert(nml_cl_pool2d(x,g,&s,0,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  nml_cl_release(ctx); nml_cl_buffer_release(x); nml_cl_buffer_release(g);
  assert(live()==0);
  assert(nml_cl_open(argv[1],1,0,80,&ctx,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,data,16,&x,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,grad,4,&g,error,sizeof(error))==0);
  for(int bwd=0;bwd<2;++bwd) {
    assert(nml_cl_pool2d(x,g,&s,bwd,&out,error,sizeof(error))==NML_CL_MEMORY && !out);
    assert(nml_cl_used(ctx)==80);
  }
  nml_cl_buffer_release(x); nml_cl_buffer_release(g); nml_cl_release(ctx);
  assert(live()==0); dlclose(stub);
  puts("PASS pooling allocation/failure/ownership (NON-COMPUTING mock)");
  return 0;
}
