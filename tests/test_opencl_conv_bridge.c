#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/convolution.h"
#include <assert.h>
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FORWARD() nml_cl_conv2d(x,w,b,&spec,&y,error,sizeof(error))
#define BACKWARD() nml_cl_conv2d_backward(x,w,g,&spec,&dx,&dw,&db,error,sizeof(error))
int main(int argc,char **argv) {
  assert(argc==2); char error[2048]; nml_cl_info info;
  void *stub=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(stub);
  int (*live_count)(void); void (*inject)(int,int); void *symbol=dlsym(stub,"nml_mock_live");
  memcpy(&live_count,&symbol,sizeof(symbol)); symbol=dlsym(stub,"nml_conv_mock_fail");
  memcpy(&inject,&symbol,sizeof(symbol)); assert(live_count && inject);
  float host[9]={1,2,3,4,5,6,7,8,9}, readback[9];
  const nml_cl_conv2d_spec original={1,1,3,3,1,2,2,1,1,0,0,1,1,1};
  nml_cl_conv2d_spec spec=original;
  nml_cl_context *ctx=NULL;
  nml_cl_buffer *x=NULL,*w=NULL,*b=NULL,*g=NULL,*y=NULL,*dx=NULL,*dw=NULL,*db=NULL;
  /* Native inputs total 72 bytes. Exercise failure at each allocation. */
  const size_t room[]={32,48,52};
  for(int mode=0;mode<3;++mode) {
    assert(nml_cl_open(argv[1],1,0,72+room[mode],&ctx,&info,error,sizeof(error))==0);
    assert(nml_cl_upload(ctx,host,9,&x,error,sizeof(error))==0);
    assert(nml_cl_upload(ctx,host,4,&w,error,sizeof(error))==0);
    assert(nml_cl_upload(ctx,host,1,&b,error,sizeof(error))==0);
    assert(nml_cl_upload(ctx,host,4,&g,error,sizeof(error))==0);
    int before=live_count();
    assert(BACKWARD()==NML_CL_MEMORY);
    assert(!dx && !dw && !db && nml_cl_used(ctx)==72 && live_count()==before);
    nml_cl_buffer_release(x); nml_cl_buffer_release(w);
    nml_cl_buffer_release(b); nml_cl_buffer_release(g); nml_cl_release(ctx);
    assert(live_count()==0);
  }
  assert(nml_cl_open(argv[1],1,0,0,&ctx,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,host,9,&x,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,host,4,&w,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,host,1,&b,error,sizeof(error))==0);
  assert(nml_cl_upload(ctx,host,4,&g,error,sizeof(error))==0);
  int before=live_count();
  for(int mode=0;mode<9;++mode) {
    spec=original;
    switch(mode) {
      case 0: spec.sh=0; break; case 1: spec.groups=2; break;
      case 2: spec.ph=-1; break; case 3: spec.n=-1; break;
      case 4: spec.dh=INT_MAX; spec.kh=INT_MAX; break;
      case 5: spec.n=INT_MAX; spec.ci=INT_MAX; spec.h=INT_MAX; break;
      case 6: spec.h=0; break; case 7: spec.kh=0; break;
      default: spec.ph=INT_MAX; spec.kh=1; break;
    }
    assert(FORWARD()==NML_CL_INVALID && !y);
    assert(BACKWARD()==NML_CL_INVALID && !dx && !dw && !db);
    assert(nml_cl_used(ctx)==72 && live_count()==before);
  }
  spec=original;
  assert(nml_cl_conv2d_backward(x,w,g,&spec,&dx,&dx,&db,error,sizeof(error))==NML_CL_INVALID);
  assert(nml_cl_conv2d(x,w,b,NULL,&y,error,sizeof(error))==NML_CL_INVALID);
  assert(nml_cl_conv2d(x,w,b,&spec,NULL,error,sizeof(error))==NML_CL_INVALID);
  assert(nml_cl_conv2d(x,w,g,&spec,&y,error,sizeof(error))==NML_CL_INVALID);
  assert(nml_cl_conv2d_backward(x,w,b,&spec,&dx,&dw,&db,error,sizeof(error))==NML_CL_INVALID);
  /* Failure after earlier backward kernels have already run: outputs remain private. */
  for(int step=1;step<=3;++step) for(int type=0;type<2;++type) {
    inject(type?0:step,type?step:0);
    assert(BACKWARD()==NML_CL_RUNTIME);
    assert(!dx && !dw && !db && nml_cl_used(ctx)==72 && live_count()==before);
  }
  inject(0,0);
  for(int mode=0;mode<3;++mode) {
    const char *key=mode==0?"NIMML_MOCK_ALLOC_FAIL":mode==1?"NIMML_MOCK_ARG_FAIL":"NIMML_MOCK_RUN_FAIL";
    setenv(key,"1",1);
    const int expected=mode==0?NML_CL_MEMORY:NML_CL_RUNTIME;
    assert(FORWARD()==expected && !y);
    assert(BACKWARD()==expected && !dx && !dw && !db);
    unsetenv(key); assert(nml_cl_used(ctx)==72 && live_count()==before);
  }
  nml_cl_context *other=NULL; nml_cl_buffer *foreign=NULL;
  assert(nml_cl_open(argv[1],1,0,0,&other,&info,error,sizeof(error))==0);
  assert(nml_cl_upload(other,host,4,&foreign,error,sizeof(error))==0);
  assert(nml_cl_conv2d(x,foreign,b,&spec,&y,error,sizeof(error))==NML_CL_INVALID);
  assert(nml_cl_conv2d_backward(x,w,foreign,&spec,&dx,&dw,&db,error,sizeof(error))==NML_CL_INVALID);
  nml_cl_buffer_release(foreign); nml_cl_release(other);
  assert(FORWARD()==0 && y); nml_cl_buffer_release(y); y=NULL;
  assert(BACKWARD()==0 && dx && dw && db && dx!=dw && dx!=db && dw!=db);
  assert(nml_cl_used(ctx)==128);
  nml_cl_buffer_release(dx); nml_cl_buffer_release(dw); nml_cl_buffer_release(db);
  dx=NULL; dw=NULL; db=NULL;
  assert(nml_cl_download(x,readback,9,error,sizeof(error))==0);
  assert(memcmp(host,readback,sizeof(host))==0);
  assert(nml_cl_close(ctx,error,sizeof(error))==0);
  assert(FORWARD()==NML_CL_INVALID && BACKWARD()==NML_CL_INVALID);
  assert(!y && !dx && !dw && !db && nml_cl_used(ctx)==72);
  /* Buffers keep the loader/context alive after release. */
  nml_cl_release(ctx); nml_cl_buffer_release(x); nml_cl_buffer_release(w);
  nml_cl_buffer_release(b); nml_cl_buffer_release(g);
  assert(live_count()==0); dlclose(stub);
  puts("PASS convolution ABI rollback/ownership (NON-COMPUTING mock)");
  return 0;
}
