#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/decoder.h"
#include <assert.h>
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static char err[2048];
static int (*live_count)(void);
static nml_cl_context *openctx(const char *lib,size_t limit) {
  nml_cl_context *c=NULL; nml_cl_info info;
  assert(nml_cl_open(lib,1,0,limit,&c,&info,err,sizeof(err))==0);
  return c;
}
static nml_cl_buffer *upload(nml_cl_context *c,float *data,size_t count) {
  nml_cl_buffer *b=NULL;
  assert(nml_cl_upload(c,data,count,&b,err,sizeof(err))==0 && b); return b;
}
#define PACK() nml_cl_head_layout(x,2,2,3,2,0,&y,err,sizeof(err))
#define UNPACK() nml_cl_head_layout(x,2,2,3,2,1,&y,err,sizeof(err))
#define GATE() nml_cl_swiglu(x,u,&y,err,sizeof(err))
#define EMBED() nml_cl_embedding(ids,w,5,6,&y,err,sizeof(err))
#define GREEDY() nml_cl_greedy_last(x,2,2,6,&y,err,sizeof(err))
int main(int argc,char **argv) {
  assert(argc==2);
  void *stub=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL); assert(stub);
  void *symbol=dlsym(stub,"nml_mock_live"); memcpy(&live_count,&symbol,sizeof(symbol));
  assert(live_count);
  float host[30],observed[30]; for(int i=0;i<30;++i) host[i]=(float)i;
  for(int mode=0;mode<2;++mode) {
    nml_cl_context *c=openctx(argv[1],mode==0?328:0);
    nml_cl_buffer *x=upload(c,host,24),*u=upload(c,host,24),
      *ids=upload(c,host,4),*w=upload(c,host,30),*y=NULL;
    size_t used=nml_cl_used(c); int before=live_count(); assert(used==328);
    if(mode==0) {
      assert(PACK()==NML_CL_MEMORY && !y);
      assert(UNPACK()==NML_CL_MEMORY && !y);
      assert(GATE()==NML_CL_MEMORY && !y);
      assert(EMBED()==NML_CL_MEMORY && !y);
      assert(GREEDY()==NML_CL_MEMORY && !y);
    } else {
      const char *faults[]={"NIMML_MOCK_ARG_FAIL","NIMML_MOCK_ALLOC_FAIL",
        "NIMML_MOCK_RUN_FAIL","NIMML_MOCK_DECODER_CREATE_FAIL"};
      for(int i=0;i<4;++i) {
        setenv(faults[i],"1",1);
        assert(PACK()!=0 && !y);
        assert(UNPACK()!=0 && !y);
        assert(GATE()!=0 && !y);
        assert(EMBED()!=0 && !y);
        assert(GREEDY()!=0 && !y);
        unsetenv(faults[i]);
        assert(nml_cl_used(c)==used && live_count()==before);
      }
      assert(nml_cl_head_layout(x,-1,2,3,2,0,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_head_layout(x,2,2,0,2,0,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_head_layout(x,2,2,3,3,0,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_head_layout(x,2,2,3,2,2,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_head_layout(x,INT_MAX,INT_MAX,INT_MAX,INT_MAX,0,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_embedding(ids,w,16777217,6,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_embedding(ids,w,5,5,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_swiglu(x,ids,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_greedy_last(x,2,0,6,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_greedy_last(x,2,2,5,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_greedy_last(x,1,1,16777217,&y,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_context *other=openctx(argv[1],0);
      nml_cl_buffer *foreign=upload(other,host,24);
      assert(nml_cl_swiglu(x,foreign,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_embedding(foreign,w,5,6,&y,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_buffer_release(foreign); nml_cl_release(other);
      assert(PACK()==0 && y); nml_cl_buffer_release(y); y=NULL;
      assert(UNPACK()==0 && y); nml_cl_buffer_release(y); y=NULL;
      assert(GATE()==0 && y); nml_cl_buffer_release(y); y=NULL;
      assert(EMBED()==0 && y); nml_cl_buffer_release(y); y=NULL;
      assert(GREEDY()==0 && y); nml_cl_buffer_release(y); y=NULL;
      nml_cl_buffer *empty=upload(c,NULL,0);
      assert(nml_cl_head_layout(empty,0,2,3,2,0,&y,err,sizeof(err))==0 && y);
      nml_cl_buffer_release(y); y=NULL;
      assert(nml_cl_swiglu(empty,empty,&y,err,sizeof(err))==0 && y);
      nml_cl_buffer_release(y); y=NULL;
      assert(nml_cl_embedding(empty,w,5,6,&y,err,sizeof(err))==0 && y);
      assert(nml_cl_download(y,NULL,0,err,sizeof(err))==0);
      nml_cl_buffer_release(y); y=NULL; nml_cl_buffer_release(empty);
      assert(nml_cl_download(x,observed,24,err,sizeof(err))==0 && memcmp(host,observed,96)==0);
      assert(nml_cl_close(c,err,sizeof(err))==0);
      assert(PACK()==NML_CL_INVALID && !y);
      assert(GATE()==NML_CL_INVALID && !y);
      assert(EMBED()==NML_CL_INVALID && !y);
      assert(GREEDY()==NML_CL_INVALID && !y);
    }
    assert(nml_cl_used(c)==used && live_count()==before);
    nml_cl_release(c);
    nml_cl_buffer_release(x); nml_cl_buffer_release(u);
    nml_cl_buffer_release(ids); nml_cl_buffer_release(w);
    assert(live_count()==0);
  }
  dlclose(stub);
  puts("PASS native decoder layout, SwiGLU, embedding ownership and errors (NON-COMPUTING mock)");
  return 0;
}
