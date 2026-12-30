#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/bridge.h"
#include <assert.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc,char **argv) {
  assert(argc==2); char error[2048]; nml_cl_info info; int count;
  assert(nml_cl_probe("/definitely/missing/opencl",0,-1,NULL,&count,error,sizeof(error))==NML_CL_UNAVAILABLE);
  assert(count==0);
  void *stub=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(stub);
  int (*live)(void); void *symbol=dlsym(stub,"nml_mock_live"); memcpy(&live,&symbol,sizeof(symbol)); assert(live);
  assert(nml_cl_probe(argv[1],0,-1,NULL,&count,error,sizeof(error))==0 && count==0);
  assert(nml_cl_probe(argv[1],1,0,&info,&count,error,sizeof(error))==0 && count==1 && !info.is_gpu);
  nml_cl_context *ctx=NULL;
  assert(nml_cl_open(argv[1],0,0,0,&ctx,&info,error,sizeof(error))==NML_CL_UNAVAILABLE && !ctx);
  assert(live()==0);
  setenv("NIMML_MOCK_BUILD_FAIL","1",1);
  assert(nml_cl_open(argv[1],1,0,0,&ctx,&info,error,sizeof(error))==NML_CL_RUNTIME && !ctx);
  assert(strstr(error,"injected build error") && live()==0); unsetenv("NIMML_MOCK_BUILD_FAIL");
  assert(nml_cl_open(argv[1],1,0,32,&ctx,&info,error,sizeof(error))==0);
  int infrastructure=live(); assert(infrastructure==9); /* context, queue, program, 6 kernels */
  float host[]={1,2,3,4},output[4]={0}; nml_cl_buffer *a=NULL,*b=NULL;
  assert(nml_cl_upload(ctx,host,4,&a,error,sizeof(error))==0);
  assert(nml_cl_used(ctx)==16 && live()==infrastructure+1);
  assert(nml_cl_download(a,output,4,error,sizeof(error))==0 && memcmp(host,output,16)==0);
  assert(nml_cl_download(a,output,3,error,sizeof(error))==NML_CL_INVALID);
  for(int i=0;i<2;++i) {
    const char *name=i?"NIMML_MOCK_WRITE_FAIL":"NIMML_MOCK_ALLOC_FAIL";
    setenv(name,"1",1);
    assert(nml_cl_upload(ctx,host,4,&b,error,sizeof(error))!=0 && !b);
    assert(nml_cl_used(ctx)==16 && live()==infrastructure+1);unsetenv(name);
  }
  for(int i=0;i<2;++i) {
    const char *name=i?"NIMML_MOCK_RUN_FAIL":"NIMML_MOCK_ARG_FAIL";
    setenv(name,"1",1);
    assert(nml_cl_elementwise(a,a,0,&b,error,sizeof(error))!=0 && !b);
    assert(nml_cl_used(ctx)==16 && live()==infrastructure+1);unsetenv(name);
  }
  /* Training operations, including op 7 (owned copy), are pure even if
   * allocation/argument/execution fails. This mock is not numerical evidence. */
  for(int op=0;op<=7;++op) {
    for(int stage=0;stage<3;++stage) {
      const char *name=stage==0?"NIMML_MOCK_ALLOC_FAIL":stage==1?"NIMML_MOCK_ARG_FAIL":"NIMML_MOCK_RUN_FAIL";
      setenv(name,"1",1);
      assert(nml_cl_train(a,a,op,2,2,0.1f,&b,error,sizeof(error))!=0 && !b);
      unsetenv(name);
      assert(nml_cl_used(ctx)==16 && live()==infrastructure+1);
      assert(nml_cl_download(a,output,4,error,sizeof(error))==0 && memcmp(host,output,16)==0);
    }
    assert(nml_cl_train(a,a,op,2,2,0.1f,&b,error,sizeof(error))==0 && b);
    nml_cl_buffer_release(b); b=NULL;
    assert(nml_cl_used(ctx)==16 && live()==infrastructure+1);
  }
  assert(nml_cl_train(a,a,0,2,3,0,&b,error,sizeof(error))==NML_CL_INVALID && !b);
  assert(nml_cl_train(a,a,-1,2,2,0,&b,error,sizeof(error))==NML_CL_INVALID && !b);
  assert(nml_cl_train(a,a,8,2,2,0,&b,error,sizeof(error))==NML_CL_INVALID && !b);
  for(int i=0;i<3;++i) {
    float rate=i==0?0.0f:i==1?INFINITY:NAN;
    assert(nml_cl_train(a,a,4,0,0,rate,&b,error,sizeof(error))==NML_CL_INVALID && !b);
  }
  nml_cl_buffer *empty=NULL;
  assert(nml_cl_upload(ctx,NULL,0,&empty,error,sizeof(error))==0);
  assert(nml_cl_train(empty,empty,3,0,0,0,&b,error,sizeof(error))==NML_CL_INVALID && !b);
  assert(nml_cl_train(empty,empty,5,0,0,0,&b,error,sizeof(error))==NML_CL_INVALID && !b);
  assert(nml_cl_train(empty,empty,1,0,2,0,&b,error,sizeof(error))==0 && b);
  nml_cl_buffer_release(b); b=NULL; nml_cl_buffer_release(empty);
  assert(nml_cl_used(ctx)==16 && live()==infrastructure+1);
  assert(nml_cl_upload(ctx,host,SIZE_MAX,&b,error,sizeof(error))==NML_CL_MEMORY && !b);
  assert(nml_cl_matmul(a,a,2,3,2,&b,error,sizeof(error))==NML_CL_INVALID && !b);
  assert(nml_cl_elementwise(a,a,0,&b,error,sizeof(error))==0);
  assert(nml_cl_used(ctx)==32);
  nml_cl_buffer *failed=NULL;
  assert(nml_cl_elementwise(a,a,0,&failed,error,sizeof(error))==NML_CL_MEMORY && !failed);
  assert(nml_cl_used(ctx)==32);
  nml_cl_buffer_release(b); b=NULL;
  nml_cl_context *other=NULL;
  assert(nml_cl_open(argv[1],1,0,0,&other,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(other,host,4,&b,error,sizeof(error))==0);
  assert(nml_cl_elementwise(a,b,0,&failed,error,sizeof(error))==NML_CL_INVALID && !failed);
  assert(nml_cl_train(a,b,4,0,0,0.1f,&failed,error,sizeof(error))==NML_CL_INVALID && !failed);
  nml_cl_buffer_release(b); nml_cl_release(other);
  assert(live()==infrastructure+1);
  assert(nml_cl_close(ctx,error,sizeof(error))==0);
  assert(nml_cl_close(ctx,error,sizeof(error))==0);
  assert(nml_cl_download(a,output,4,error,sizeof(error))==NML_CL_INVALID);
  assert(nml_cl_train(a,a,4,0,0,0.1f,&failed,error,sizeof(error))==NML_CL_INVALID && !failed);
  assert(nml_cl_sync(ctx,error,sizeof(error))==NML_CL_INVALID);
  nml_cl_release(ctx); /* buffer still retains native context and loader */
  assert(live()==infrastructure+1);
  nml_cl_buffer_release(a); assert(live()==0);
  dlclose(stub);
  puts("PASS OpenCL bridge ownership/failure tests (mock, no GPU qualification)");
  return 0;
}
