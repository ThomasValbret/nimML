#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/classification.h"
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define RUN(r,c,op,y) nml_cl_classify(x,y,r,c,op,&out,error,sizeof(error))
int main(int argc,char **argv) {
  assert(argc==2); char error[2048]; nml_cl_info info;
  void *stub=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(stub);
  int (*live_count)(void); void *symbol=dlsym(stub,"nml_mock_live");
  memcpy(&live_count,&symbol,sizeof(symbol)); assert(live_count);
  float host[]={1,2,3,4,5,6},label[]={0,1},copy[6];
  nml_cl_context *ctx=NULL; nml_cl_buffer *x=NULL,*y=NULL,*out=NULL;
  assert(nml_cl_open(argv[1],1,0,32,&ctx,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,host,6,&x,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,label,2,&y,error,sizeof(error))==0);
  int before=live_count();
  for(int op=0;op<4;++op) {
    assert(RUN(2,3,op,y)==NML_CL_MEMORY);
    assert(!out && live_count()==before && nml_cl_used(ctx)==32);
  }
  nml_cl_buffer_release(y); nml_cl_buffer_release(x); nml_cl_release(ctx);
  assert(live_count()==0);
  assert(nml_cl_open(argv[1],1,0,0,&ctx,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,host,6,&x,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,label,2,&y,error,sizeof(error))==0);
  before=live_count();
  assert(RUN(-1,3,0,y)==NML_CL_INVALID);
  assert(RUN(2,4,0,y)==NML_CL_INVALID);
  assert(RUN(2,3,4,y)==NML_CL_INVALID);
  assert(RUN(2,3,1,NULL)==NML_CL_INVALID);
  assert(RUN(2,3,1,x)==NML_CL_INVALID);
  for(int op=0;op<4;++op) {
    for(int stage=0;stage<2;++stage) {
      const char *key=stage?"NIMML_MOCK_RUN_FAIL":"NIMML_MOCK_ARG_FAIL";
      setenv(key,"1",1);
      assert(RUN(2,3,op,y)==NML_CL_RUNTIME);
      assert(!out && nml_cl_used(ctx)==32 && live_count()==before);
      unsetenv(key);
    }
    assert(RUN(2,3,op,y)==0 && out);
    nml_cl_buffer_release(out); out=NULL;
    assert(nml_cl_used(ctx)==32 && live_count()==before);
  }
  assert(nml_cl_download(x,copy,6,error,sizeof(error))==0);
  assert(memcmp(host,copy,sizeof(host))==0);
  nml_cl_context *other=NULL; nml_cl_buffer *foreign=NULL;
  assert(nml_cl_open(argv[1],1,0,0,&other,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(other,label,2,&foreign,error,sizeof(error))==0);
  assert(RUN(2,3,1,foreign)==NML_CL_INVALID && !out);
  nml_cl_buffer_release(foreign); nml_cl_release(other);
  assert(nml_cl_close(ctx,error,sizeof(error))==0);
  assert(RUN(2,3,0,y)==NML_CL_INVALID && !out);
  nml_cl_release(ctx); nml_cl_buffer_release(x); nml_cl_buffer_release(y);
  assert(live_count()==0); dlclose(stub);
  puts("PASS classification bridge ownership/failure (mock only, no numerical evidence)");
  return 0;
}
