#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/finite_group.h"
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc,char **argv) {
  assert(argc==2);
  char error[2048]; nml_cl_info info;
  void *stub=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(stub);
  int (*live_count)(void); void *symbol=dlsym(stub,"nml_mock_live");
  memcpy(&live_count,&symbol,sizeof(symbol)); assert(live_count);
  nml_cl_context *ctx=NULL,*other=NULL;
  nml_cl_buffer *a=NULL,*b=NULL,*d=NULL,*out=NULL,*foreign=NULL;
  float x[257], y[513], copy[513];
  for (size_t i=0;i<257;++i) x[i]=(float)i;
  for (size_t i=0;i<513;++i) y[i]=(float)(i+1);
  assert(nml_cl_open(argv[1],1,0,0,&ctx,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,x,257,&a,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,y,513,&b,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,NULL,0,&d,error,sizeof(error))==0);
  size_t used=(257+513)*sizeof(float);
  int before=live_count();
  assert(nml_cl_finite_group(a,NULL,d,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  assert(nml_cl_finite_group(d,d,d,&out,error,sizeof(error))==0 && out);
  assert(nml_cl_download(out,NULL,0,error,sizeof(error))==0);
  nml_cl_buffer_release(out); out=NULL;
  assert(live_count()==before && nml_cl_used(ctx)==used);
  for (int i=0;i<2;++i) {
    const char *key=i?"NIMML_MOCK_FINITE_CREATE_FAIL":"NIMML_MOCK_ALLOC_FAIL";
    setenv(key,"1",1);
    assert(nml_cl_finite_group(a,b,d,&out,error,sizeof(error))!=0 && !out);
    unsetenv(key);
    assert(live_count()==before && nml_cl_used(ctx)==used);
  }
  assert(nml_cl_finite_group(a,b,d,&out,error,sizeof(error))==0 && out);
  assert(nml_cl_used(ctx)==used+3*sizeof(float));
  nml_cl_buffer_release(out); out=NULL;
  int cached=live_count(); assert(cached==before+1);
  for (int i=0;i<3;++i) {
    const char *keys[]={"NIMML_MOCK_ALLOC_FAIL","NIMML_MOCK_ARG_FAIL","NIMML_MOCK_RUN_FAIL"};
    setenv(keys[i],"1",1);
    assert(nml_cl_finite_group(a,b,d,&out,error,sizeof(error))!=0 && !out);
    unsetenv(keys[i]);
    assert(live_count()==cached && nml_cl_used(ctx)==used);
    assert(nml_cl_download(a,copy,257,error,sizeof(error))==0 && memcmp(copy,x,sizeof(x))==0);
    assert(nml_cl_download(b,copy,513,error,sizeof(error))==0 && memcmp(copy,y,sizeof(y))==0);
  }
  /* Reuse the cached kernel with empty first/middle arguments and no third. */
  for (int i=0;i<3;++i) {
    nml_cl_buffer *first=i==0?d:a,*second=i==1?d:b,*third=i==2?NULL:b;
    assert(nml_cl_finite_group(first,second,third,&out,error,sizeof(error))==0 && out);
    assert(nml_cl_used(ctx)==used+3*sizeof(float));
    nml_cl_buffer_release(out); out=NULL;
    assert(live_count()==cached && nml_cl_used(ctx)==used);
  }
  assert(nml_cl_open(argv[1],1,0,0,&other,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(other,NULL,0,&foreign,error,sizeof(error))==0);
  assert(nml_cl_finite_group(a,b,foreign,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  assert(nml_cl_finite_group(a,foreign,NULL,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  nml_cl_buffer_release(foreign); nml_cl_release(other);
  assert(nml_cl_close(ctx,error,sizeof(error))==0);
  assert(nml_cl_finite_group(a,b,NULL,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  nml_cl_release(ctx); nml_cl_buffer_release(a); nml_cl_buffer_release(b); nml_cl_buffer_release(d);
  assert(live_count()==0);
  assert(nml_cl_open(argv[1],1,0,used,&ctx,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,x,257,&a,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,y,513,&b,error,sizeof(error))==0);
  assert(nml_cl_finite_group(a,b,NULL,&out,error,sizeof(error))==NML_CL_MEMORY && !out);
  assert(nml_cl_used(ctx)==used);
  nml_cl_buffer_release(a); nml_cl_buffer_release(b); nml_cl_release(ctx);
  assert(live_count()==0); dlclose(stub);
  puts("PASS grouped finite-check ownership and failure paths (NON-COMPUTING mock)");
  return 0;
}
