#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/finite_group.h"
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_direct(const char *lib,int (*live_count)(void)) {
  char error[2048]; nml_cl_info info;
  float x[4097]={0}, copy[4097], scalar;
  nml_cl_context *ctx=NULL,*other=NULL;
  nml_cl_buffer *a=NULL,*b=NULL,*d=NULL,*out=NULL,*foreign=NULL,*large=NULL;
  assert(nml_cl_open(lib,1,0,0,&ctx,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,x,4093,&a,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,x,3,&b,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,NULL,0,&d,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,x,4097,&large,error,sizeof(error))==0);
  size_t used=nml_cl_used(ctx); int before=live_count();
  assert(nml_cl_finite_direct(NULL,b,d,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  assert(nml_cl_finite_direct(a,NULL,d,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  assert(nml_cl_finite_direct(large,NULL,NULL,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  assert(nml_cl_finite_direct(a,b,b,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  assert(nml_cl_finite_direct(a,b,d,NULL,error,sizeof(error))==NML_CL_INVALID);
  for(int i=0;i<2;++i) {
    const char *key=i?"NIMML_MOCK_FINITE_CREATE_FAIL":"NIMML_MOCK_ALLOC_FAIL";
    setenv(key,"1",1);
    assert(nml_cl_finite_direct(a,b,d,&out,error,sizeof(error))!=0 && !out);
    unsetenv(key);
    assert(live_count()==before && nml_cl_used(ctx)==used);
  }
  assert(nml_cl_finite_direct(a,b,d,&out,error,sizeof(error))==0 && out);
  assert(nml_cl_used(ctx)==used+sizeof(float));
  assert(nml_cl_download(out,&scalar,1,error,sizeof(error))==0);
  nml_cl_buffer_release(out); out=NULL;
  int cached=live_count(); assert(cached==before+1);
  /* This older mock exports no clReleaseEvent: native read must use the
   * established finish/read fallback without requiring a new ICD symbol. */
  scalar=-99;
  assert(nml_cl_finite_direct_read(a,b,d,&scalar,error,sizeof(error))==0 && scalar==0);
  assert(live_count()==cached && nml_cl_used(ctx)==used);
  assert(nml_cl_finite_direct_read(large,NULL,NULL,&scalar,error,sizeof(error))==NML_CL_INVALID && scalar==-1);
  assert(nml_cl_finite_direct_read(a,b,d,NULL,error,sizeof(error))==NML_CL_INVALID);

  for(int i=0;i<3;++i) {
    const char *keys[]={"NIMML_MOCK_ALLOC_FAIL","NIMML_MOCK_ARG_FAIL","NIMML_MOCK_RUN_FAIL"};
    setenv(keys[i],"1",1);
    assert(nml_cl_finite_direct(a,b,d,&out,error,sizeof(error))!=0 && !out);
    unsetenv(keys[i]);
    assert(live_count()==cached && nml_cl_used(ctx)==used);
  }
  nml_cl_buffer *groups[][3]={{d,NULL,NULL},{d,d,d},{d,b,d},{b,b,b},{a,NULL,NULL},{a,b,d}};
  for(size_t i=0;i<sizeof(groups)/sizeof(groups[0]);++i) {
    assert(nml_cl_finite_direct(groups[i][0],groups[i][1],groups[i][2],&out,error,sizeof(error))==0 && out);
    assert(nml_cl_used(ctx)==used+sizeof(float));
    nml_cl_buffer_release(out); out=NULL;
    assert(live_count()==cached && nml_cl_used(ctx)==used);
  }
  assert(nml_cl_download(a,copy,4093,error,sizeof(error))==0 && memcmp(copy,x,4093*sizeof(float))==0);
  assert(nml_cl_open(lib,1,0,0,&other,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(other,NULL,0,&foreign,error,sizeof(error))==0);
  assert(nml_cl_finite_direct(a,b,foreign,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  assert(nml_cl_finite_direct(a,foreign,NULL,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  nml_cl_buffer_release(foreign); nml_cl_release(other);
  assert(nml_cl_close(ctx,error,sizeof(error))==0);
  assert(nml_cl_finite_direct(a,b,d,&out,error,sizeof(error))==NML_CL_INVALID && !out);
  nml_cl_release(ctx); nml_cl_buffer_release(a); nml_cl_buffer_release(b);
  nml_cl_buffer_release(d); nml_cl_buffer_release(large); assert(live_count()==0);
  assert(nml_cl_open(lib,1,0,4096*sizeof(float),&ctx,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,x,4096,&a,error,sizeof(error))==0);
  assert(nml_cl_finite_direct(a,NULL,NULL,&out,error,sizeof(error))==NML_CL_MEMORY && !out);
  assert(nml_cl_used(ctx)==4096*sizeof(float));
  nml_cl_buffer_release(a); nml_cl_release(ctx); assert(live_count()==0);
  puts("PASS direct finite-check ownership and failure paths (NON-COMPUTING mock)");
}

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
  assert(live_count()==0);
  test_direct(argv[1],live_count);
  dlclose(stub);
  puts("PASS grouped finite-check ownership and failure paths (NON-COMPUTING mock)");
  return 0;
}
