#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/adam.h"
#include <assert.h>
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STEP(p,g,m,v,rate,b1,b2,eps,wd,c1,c2,mode) \
  nml_cl_adam(p,g,m,v,rate,b1,b2,eps,wd,c1,c2,mode,&np,&nm,&nv,error,sizeof(error))
int main(int argc,char **argv) {
  assert(argc==2); char error[2048]; nml_cl_info info;
  void *stub=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(stub);
  int (*live)(void); void *symbol=dlsym(stub,"nml_mock_live");
  memcpy(&live,&symbol,sizeof(symbol)); assert(live);
  float host[]={1,2,3,4},output[4];
  nml_cl_buffer *np=NULL,*nm=NULL,*nv=NULL,*p=NULL;
  nml_cl_context *ctx=NULL;
  /* Fail each of the three output allocations, not just the first one. */
  for(int slots=0;slots<3;++slots) {
    assert(nml_cl_open(argv[1],1,0,(size_t)(1+slots)*16,&ctx,&info,error,sizeof(error))==0);
    assert(nml_cl_upload(ctx,host,4,&p,error,sizeof(error))==0);
    int before=live();
    assert(STEP(p,p,NULL,NULL,.01f,.9f,.999f,1e-8f,0,.1f,.001f,0)==NML_CL_MEMORY);
    assert(!np && !nm && !nv && nml_cl_used(ctx)==16 && live()==before);
    assert(nml_cl_download(p,output,4,error,sizeof(error))==0);
    assert(memcmp(host,output,sizeof(host))==0);
    nml_cl_buffer_release(p); nml_cl_release(ctx); assert(live()==0);
  }
  assert(nml_cl_open(argv[1],1,0,0,&ctx,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,host,4,&p,error,sizeof(error))==0);
  int before=live();
  assert(STEP(p,p,NULL,p,.01f,.9f,.999f,1e-8f,0,.1f,.001f,0)==NML_CL_INVALID);
  assert(STEP(p,p,NULL,NULL,.01f,1,.999f,1e-8f,0,.1f,.001f,0)==NML_CL_INVALID);
  assert(STEP(p,p,NULL,NULL,.01f,.9f,.999f,0,0,.1f,.001f,0)==NML_CL_INVALID);
  assert(STEP(p,p,NULL,NULL,.01f,.9f,.999f,1e-8f,-1,.1f,.001f,0)==NML_CL_INVALID);
  assert(STEP(p,p,NULL,NULL,NAN,.9f,.999f,1e-8f,0,.1f,.001f,0)==NML_CL_INVALID);
  assert(STEP(p,p,NULL,NULL,.01f,.9f,.999f,1e-8f,0,0,.001f,0)==NML_CL_INVALID);
  assert(STEP(p,p,NULL,NULL,.01f,.9f,.999f,1e-8f,0,.1f,.001f,2)==NML_CL_INVALID);
  assert(!np && !nm && !nv && live()==before);
  for(int initialized=0;initialized<2;++initialized) {
    for(int stage=0;stage<2;++stage) {
      const char *key=stage?"NIMML_MOCK_RUN_FAIL":"NIMML_MOCK_ARG_FAIL";
      setenv(key,"1",1);
      assert(STEP(p,p,initialized?p:NULL,initialized?p:NULL,
                   .01f,.9f,.999f,1e-8f,.1f,.1f,.001f,1)==NML_CL_RUNTIME);
      assert(!np && !nm && !nv && nml_cl_used(ctx)==16 && live()==before);
      unsetenv(key);
    }
  }
  nml_cl_context *other=NULL; nml_cl_buffer *foreign=NULL;
  assert(nml_cl_open(argv[1],1,0,0,&other,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(other,host,4,&foreign,error,sizeof(error))==0);
  assert(STEP(p,foreign,NULL,NULL,.01f,.9f,.999f,1e-8f,0,.1f,.001f,0)==NML_CL_INVALID);
  assert(STEP(p,p,foreign,foreign,.01f,.9f,.999f,1e-8f,0,.1f,.001f,0)==NML_CL_INVALID);
  nml_cl_buffer_release(foreign); nml_cl_release(other);
  assert(STEP(p,p,NULL,NULL,.01f,.9f,.999f,1e-8f,0,.1f,.001f,0)==0);
  assert(np && nm && nv && np!=nm && np!=nv && nm!=nv);
  assert(nml_cl_used(ctx)==64 && live()==before+3);
  nml_cl_buffer_release(np); nml_cl_buffer_release(nm); nml_cl_buffer_release(nv);
  assert(nml_cl_download(p,output,4,error,sizeof(error))==0 && memcmp(host,output,sizeof(host))==0);
  assert(nml_cl_close(ctx,error,sizeof(error))==0);
  assert(STEP(p,p,NULL,NULL,.01f,.9f,.999f,1e-8f,0,.1f,.001f,0)==NML_CL_INVALID);
  assert(!np && !nm && !nv && nml_cl_used(ctx)==16);
  nml_cl_release(ctx); nml_cl_buffer_release(p); assert(live()==0);
  dlclose(stub);
  puts("PASS Adam bridge cleanup/ownership (mock only, no numerical qualification)");
  return 0;
}
