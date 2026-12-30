#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/bridge.h"
#include <assert.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
int main(int argc,char **argv) {
  assert(argc==2); char error[2048]; nml_cl_info info;
  void *stub=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(stub);
  int (*live)(void); void *symbol=dlsym(stub,"nml_mock_live");
  memcpy(&live,&symbol,sizeof(symbol)); assert(live);
  nml_cl_context *ctx=NULL; nml_cl_buffer *x=NULL,*out=NULL;
  float data[]={1,2,3,4},readback[4];
  assert(!nml_cl_open(argv[1],1,0,16,&ctx,&info,error,sizeof(error)));
  assert(!nml_cl_upload(ctx,data,4,&x,error,sizeof(error)));
  assert(nml_cl_train(x,NULL,7,0,0,0,&out,error,sizeof(error))==NML_CL_MEMORY && !out);
  nml_cl_buffer_release(x); nml_cl_release(ctx); assert(live()==0);
  assert(!nml_cl_open(argv[1],1,0,0,&ctx,&info,error,sizeof(error)));
  assert(!nml_cl_upload(ctx,data,4,&x,error,sizeof(error)));
  int before=live();
  const char *faults[]={"NIMML_MOCK_ALLOC_FAIL","NIMML_MOCK_ARG_FAIL","NIMML_MOCK_RUN_FAIL"};
  for(int i=0;i<3;++i) {
    setenv(faults[i],"1",1);
    assert(nml_cl_train(x,NULL,7,0,0,0,&out,error,sizeof(error)) && !out);
    unsetenv(faults[i]);
    assert(nml_cl_used(ctx)==sizeof(data) && live()==before);
    assert(!nml_cl_download(x,readback,4,error,sizeof(error)));
    assert(!memcmp(data,readback,sizeof(data)));
  }
  assert(!nml_cl_train(x,NULL,7,0,0,0,&out,error,sizeof(error)));
  assert(out && nml_cl_used(ctx)==2*sizeof(data));
  nml_cl_buffer_release(out); out=NULL;
  assert(!nml_cl_close(ctx,error,sizeof(error)));
  assert(nml_cl_train(x,NULL,7,0,0,0,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  nml_cl_release(ctx); nml_cl_buffer_release(x); assert(live()==0);
  dlclose(stub);
  puts("PASS reshape ownership/failures (non-computing mock, not numerical evidence)");
}
