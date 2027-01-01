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
/* Non-computing ABI checks for independently owned fused results. */
#define FUSED_QKV() nml_cl_decoder_qkv(x,wq,wk,wv,table,2,3,2,1,2,10,7,&q,&k,&v,err,sizeof(err))
#define FUSED_GATE() nml_cl_decoder_gate_up(x,gate,up,6,4,3,&y,err,sizeof(err))
static void test_fused(const char *lib) {
  float host[30],observed[30]; for(int i=0;i<30;++i) host[i]=(float)i;
  const size_t limits[]={400,496,544,0};
  for(int mode=0;mode<4;++mode) {
    nml_cl_context *c=openctx(lib,limits[mode]);
    nml_cl_buffer *x=upload(c,host,24),*wq=upload(c,host,16),
      *wk=upload(c,host,8),*wv=upload(c,host,8),*table=upload(c,host,20),
      *gate=upload(c,host,12),*up=upload(c,host,12);
    nml_cl_buffer *q=NULL,*k=NULL,*v=NULL,*y=NULL;
    size_t used=nml_cl_used(c); int before=live_count(); assert(used==400);
    if(mode<3) {
      /* First, second and third output allocation, respectively. */
      assert(FUSED_QKV()==NML_CL_MEMORY && !q && !k && !v);
      if(mode==0) assert(FUSED_GATE()==NML_CL_MEMORY && !y);
    } else {
      const char *faults[]={"NIMML_MOCK_ARG_FAIL","NIMML_MOCK_ALLOC_FAIL",
        "NIMML_MOCK_RUN_FAIL","NIMML_MOCK_DECODER_CREATE_FAIL"};
      for(int i=0;i<4;++i) {
        setenv(faults[i],"1",1);
        assert(FUSED_QKV()!=0 && !q && !k && !v);
        assert(FUSED_GATE()!=0 && !y);
        unsetenv(faults[i]);
        assert(nml_cl_used(c)==used && live_count()==before);
      }
      assert(nml_cl_decoder_qkv(x,wq,wk,wv,table,2,3,2,1,2,10,7,
             &q,&q,&v,err,sizeof(err))==NML_CL_INVALID);
      const int invalid[][7]={
        {0,3,2,1,2,10,7},{2,0,2,1,2,10,7},{2,4,2,1,2,10,6},
        {2,3,0,1,2,10,7},{2,3,2,0,2,10,7},{2,3,3,2,2,10,7},
        {2,3,2,1,1,10,7},{2,3,2,1,0,10,7},{2,3,2,1,2,0,0},
        {2,3,2,1,2,10,-1},{2,3,2,1,2,10,8},{2,3,2,1,2,9,6},
        {2,3,INT_MAX,1,2,10,7},{2,3,1,1,2,10,7}
      };
      for(size_t i=0;i<sizeof(invalid)/sizeof(invalid[0]);++i) {
        const int *s=invalid[i];
        assert(nml_cl_decoder_qkv(x,wq,wk,wv,table,s[0],s[1],s[2],s[3],s[4],s[5],s[6],
          &q,&k,&v,err,sizeof(err))==NML_CL_INVALID && !q && !k && !v);
      }
      assert(nml_cl_decoder_qkv(x,wq,wq,wv,table,2,3,2,1,2,10,7,
        &q,&k,&v,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_gate_up(x,gate,up,8,4,3,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_gate_up(x,gate,up,6,4,2,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_gate_up(x,gate,up,6,0,3,&y,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_context *other=openctx(lib,0);
      nml_cl_buffer *foreign=upload(other,host,8);
      assert(nml_cl_decoder_qkv(x,wq,foreign,wv,table,2,3,2,1,2,10,7,
        &q,&k,&v,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_gate_up(x,foreign,up,6,4,3,&y,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_buffer_release(foreign); nml_cl_release(other);
      assert(FUSED_QKV()==0 && q && k && v && q!=k && q!=v && k!=v);
      assert(nml_cl_used(c)==used+192);
      nml_cl_buffer_release(q); nml_cl_buffer_release(k); nml_cl_buffer_release(v);
      q=k=v=NULL;
      assert(FUSED_GATE()==0 && y && nml_cl_used(c)==used+72);
      nml_cl_buffer_release(y); y=NULL;
      assert(nml_cl_download(x,observed,24,err,sizeof(err))==0 && memcmp(host,observed,96)==0);
      assert(nml_cl_close(c,err,sizeof(err))==0);
      assert(FUSED_QKV()==NML_CL_INVALID && !q && !k && !v);
      assert(FUSED_GATE()==NML_CL_INVALID && !y);
    }
    assert(nml_cl_used(c)==used && live_count()==before);
    nml_cl_release(c);
    nml_cl_buffer_release(x); nml_cl_buffer_release(wq); nml_cl_buffer_release(wk);
    nml_cl_buffer_release(wv); nml_cl_buffer_release(table);
    nml_cl_buffer_release(gate); nml_cl_buffer_release(up);
    assert(live_count()==0);
  }
  puts("PASS native fused QKV and Gate/Up allocation, geometry and ownership (NON-COMPUTING mock)");
}
#undef FUSED_QKV
#undef FUSED_GATE
static void test_prefill_matmul(const char *lib) {
  /* 9x11 * 11x13 exercises all three tails. Native mock does not calculate. */
  float host[143], observed[143];
  for(int i=0;i<143;++i) host[i]=(float)i/32.0f;
  for(int mode=0;mode<2;++mode) {
    nml_cl_context *c=openctx(lib,mode==0?968:0);
    nml_cl_buffer *a=upload(c,host,99),*b=upload(c,host,143),*y=NULL;
    size_t used=nml_cl_used(c); int before=live_count(); assert(used==968);
    if(mode==0) {
      assert(nml_cl_decoder_prefill_matmul(a,b,9,11,13,&y,err,sizeof(err))==NML_CL_MEMORY && !y);
    } else {
      const char *faults[]={"NIMML_MOCK_ARG_FAIL","NIMML_MOCK_ALLOC_FAIL",
        "NIMML_MOCK_RUN_FAIL","NIMML_MOCK_DECODER_CREATE_FAIL"};
      for(int i=0;i<4;++i) {
        setenv(faults[i],"1",1);
        assert(nml_cl_decoder_prefill_matmul(a,b,9,11,13,&y,err,sizeof(err))!=0 && !y);
        unsetenv(faults[i]);
        assert(nml_cl_used(c)==used && live_count()==before);
      }
      assert(nml_cl_decoder_prefill_matmul(a,b,-1,11,13,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_prefill_matmul(a,b,9,10,13,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_prefill_matmul(a,b,9,11,12,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_prefill_matmul(a,b,INT_MAX,INT_MAX,INT_MAX,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_prefill_matmul(a,b,9,11,13,NULL,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_context *other=openctx(lib,0);
      nml_cl_buffer *foreign=upload(other,host,143);
      assert(nml_cl_decoder_prefill_matmul(a,foreign,9,11,13,&y,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_buffer_release(foreign); nml_cl_release(other);
      assert(nml_cl_decoder_prefill_matmul(a,b,9,11,13,&y,err,sizeof(err))==0 && y);
      assert(nml_cl_used(c)==used+468);
      nml_cl_buffer_release(y); y=NULL;
      assert(nml_cl_download(a,observed,99,err,sizeof(err))==0 && memcmp(host,observed,396)==0);
      assert(nml_cl_download(b,observed,143,err,sizeof(err))==0 && memcmp(host,observed,572)==0);
      assert(nml_cl_close(c,err,sizeof(err))==0);
      assert(nml_cl_decoder_prefill_matmul(a,b,9,11,13,&y,err,sizeof(err))==NML_CL_INVALID && !y);
    }
    assert(nml_cl_used(c)==used && live_count()==before);
    nml_cl_release(c);
    nml_cl_buffer_release(a); nml_cl_buffer_release(b);
    assert(live_count()==0);
  }
  puts("PASS native prefill GEMM4 allocation, geometry and ownership (NON-COMPUTING mock)");
}
/* Exercise actual vector dispatch geometries, not just scalar fallback. */
#define QKV4() nml_cl_decoder_qkv4(x,wq,wk,wv,table,1,1,2,1,8,4,3,&q,&k,&v,err,sizeof(err))
#define GATE4() nml_cl_decoder_gate_up4(x,gate,up,1,16,12,&y,err,sizeof(err))
#define SMALL4() nml_cl_decoder_small_matmul4(x,wq,1,16,16,&y,err,sizeof(err))
static void test_projection4(const char *lib) {
  float host[256], observed[256];
  for(int i=0;i<256;++i) host[i]=(float)i/64.0f;
  const size_t limits[]={3776,3840,3872,0};
  for(int mode=0;mode<4;++mode) {
    nml_cl_context *c=openctx(lib,limits[mode]);
    nml_cl_buffer *x=upload(c,host,16),*wq=upload(c,host,256),
      *wk=upload(c,host,128),*wv=upload(c,host,128),*table=upload(c,host,32),
      *gate=upload(c,host,192),*up=upload(c,host,192);
    nml_cl_buffer *q=NULL,*k=NULL,*v=NULL,*y=NULL;
    size_t used=nml_cl_used(c); int before=live_count(); assert(used==3776);
    if(mode<3) {
      assert(QKV4()==NML_CL_MEMORY && !q && !k && !v);
      if(mode==0) {
        assert(GATE4()==NML_CL_MEMORY && !y);
        assert(SMALL4()==NML_CL_MEMORY && !y);
      }
    } else {
      const char *faults[]={"NIMML_MOCK_ARG_FAIL","NIMML_MOCK_ALLOC_FAIL",
        "NIMML_MOCK_RUN_FAIL","NIMML_MOCK_DECODER_CREATE_FAIL"};
      for(int i=0;i<4;++i) {
        setenv(faults[i],"1",1);
        assert(QKV4()!=0 && !q && !k && !v);
        assert(GATE4()!=0 && !y);
        assert(SMALL4()!=0 && !y);
        unsetenv(faults[i]);
        assert(nml_cl_used(c)==used && live_count()==before);
      }
      assert(nml_cl_decoder_qkv4(x,wq,wk,wv,table,1,1,2,1,8,4,4,&q,&k,&v,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_qkv4(x,wq,wk,wv,table,1,1,2,1,8,4,3,&q,&q,&v,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_gate_up4(x,gate,up,8,16,12,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_small_matmul4(x,wq,1,16,15,&y,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_context *other=openctx(lib,0);
      nml_cl_buffer *foreign=upload(other,host,128);
      assert(nml_cl_decoder_qkv4(x,wq,foreign,wv,table,1,1,2,1,8,4,3,&q,&k,&v,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_gate_up4(x,foreign,up,1,16,12,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_small_matmul4(x,foreign,1,16,8,&y,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_buffer_release(foreign); nml_cl_release(other);
      assert(QKV4()==0 && q && k && v && q!=k && q!=v && k!=v);
      assert(nml_cl_used(c)==used+128);
      nml_cl_buffer_release(q); nml_cl_buffer_release(k); nml_cl_buffer_release(v);
      q=k=v=NULL;
      assert(GATE4()==0 && y && nml_cl_used(c)==used+48);
      nml_cl_buffer_release(y); y=NULL;
      assert(SMALL4()==0 && y && nml_cl_used(c)==used+64);
      nml_cl_buffer_release(y); y=NULL;
      assert(nml_cl_download(x,observed,16,err,sizeof(err))==0 && memcmp(host,observed,64)==0);
      assert(nml_cl_close(c,err,sizeof(err))==0);
      assert(QKV4()==NML_CL_INVALID && !q && !k && !v);
      assert(GATE4()==NML_CL_INVALID && !y);
      assert(SMALL4()==NML_CL_INVALID && !y);
    }
    assert(nml_cl_used(c)==used && live_count()==before);
    nml_cl_release(c);
    nml_cl_buffer_release(x); nml_cl_buffer_release(wq); nml_cl_buffer_release(wk);
    nml_cl_buffer_release(wv); nml_cl_buffer_release(table);
    nml_cl_buffer_release(gate); nml_cl_buffer_release(up);
    assert(live_count()==0);
  }
  puts("PASS native vector QKV, Gate/Up and small GEMM allocation/ownership (NON-COMPUTING mock)");
}
#undef QKV4
#undef GATE4
#undef SMALL4
/* Non-computing mock: one output fits where two would not. */
static void test_residual(const char *lib) {
  float host[12],copy[12];
  for(int i=0;i<12;++i) host[i]=(float)i/32.0f;
  const size_t limits[]={104,136,0};
  for(int mode=0;mode<3;++mode) {
    nml_cl_context *c=openctx(lib,limits[mode]);
    nml_cl_buffer *a=upload(c,host,6),*b=upload(c,host,12),
      *skip=upload(c,host,8),*y=NULL,*p=NULL;
    size_t used=nml_cl_used(c); int before=live_count(); assert(used==104);
#define RES() nml_cl_decoder_residual(a,b,skip,2,3,4,&y,err,sizeof(err))
    if(mode==0) assert(RES()==NML_CL_MEMORY && !y);
    else if(mode==1) {
      assert(nml_cl_matmul(a,b,2,3,4,&p,err,sizeof(err))==0);
      assert(nml_cl_elementwise(skip,p,0,&y,err,sizeof(err))==NML_CL_MEMORY && !y);
      nml_cl_buffer_release(p);
      assert(RES()==0 && y && nml_cl_used(c)==136);
      nml_cl_buffer_release(y); y=NULL;
    } else {
      const char *faults[]={"NIMML_MOCK_ARG_FAIL","NIMML_MOCK_ALLOC_FAIL",
        "NIMML_MOCK_RUN_FAIL","NIMML_MOCK_DECODER_CREATE_FAIL"};
      for(int i=0;i<4;++i) {
        setenv(faults[i],"1",1); assert(RES()!=0 && !y);
        unsetenv(faults[i]); assert(nml_cl_used(c)==used && live_count()==before);
      }
      const int invalid[][3]={{0,3,4},{8,3,4},{2,0,4},{2,3,0},
        {-1,3,4},{2,4,4},{2,3,3},{INT_MAX,INT_MAX,INT_MAX}};
      for(size_t i=0;i<sizeof(invalid)/sizeof(invalid[0]);++i)
        assert(nml_cl_decoder_residual(a,b,skip,invalid[i][0],invalid[i][1],invalid[i][2],
          &y,err,sizeof(err))==NML_CL_INVALID && !y);
      assert(nml_cl_decoder_residual(a,b,NULL,2,3,4,&y,err,sizeof(err))==NML_CL_INVALID);
      assert(nml_cl_decoder_residual(a,b,skip,2,3,4,NULL,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_context *other=openctx(lib,0);
      nml_cl_buffer *foreign=upload(other,host,8);
      assert(nml_cl_decoder_residual(a,b,foreign,2,3,4,&y,err,sizeof(err))==NML_CL_INVALID);
      nml_cl_buffer_release(foreign); nml_cl_release(other);
      assert(RES()==0 && y && y!=a && y!=b && y!=skip);
      nml_cl_buffer_release(y); y=NULL;
      assert(nml_cl_download(a,copy,6,err,sizeof(err))==0 && memcmp(copy,host,24)==0);
      assert(nml_cl_download(b,copy,12,err,sizeof(err))==0 && memcmp(copy,host,48)==0);
      assert(nml_cl_download(skip,copy,8,err,sizeof(err))==0 && memcmp(copy,host,32)==0);
      assert(nml_cl_close(c,err,sizeof(err))==0);
      assert(RES()==NML_CL_INVALID && !y);
    }
#undef RES
    assert(nml_cl_used(c)==used && live_count()==before);
    nml_cl_release(c); nml_cl_buffer_release(a); nml_cl_buffer_release(b);
    nml_cl_buffer_release(skip); assert(live_count()==0);
  }
  puts("PASS fused residual native allocation, budget, geometry and ownership (NON-COMPUTING mock)");
}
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
  test_fused(argv[1]);
  test_prefill_matmul(argv[1]);
  test_projection4(argv[1]);
  test_residual(argv[1]);
  dlclose(stub);
  puts("PASS native decoder layout, SwiGLU, embedding ownership and errors (NON-COMPUTING mock)");
  return 0;
}
