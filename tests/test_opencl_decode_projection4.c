/* Actual CPU OpenCL: vector vs scalar small-row projection correctness
 * and paired isolated timings. Model-level FP64/PyTorch tests are separate. */
#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/decoder.h"
#include "../src/nimml/backend/opencl/buffer_cache.h"
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
  int batch,tokens,hq,hkv,hd,hidden,vocab,positions,offset;
} Shape;
typedef struct { nml_cl_buffer *x,*wq,*wk,*wv,*rope,*gate,*up,*head; } Input;
typedef struct { nml_cl_buffer *p[3]; size_t counts[3]; int count; } Output;
static char err[2048];
static void checked(int status) {
  if(status) { fprintf(stderr,"OpenCL error %d: %s\n",status,err); abort(); }
}
static float *data(size_t n,int salt) {
  float *p=calloc(n?n:1,sizeof(float)); assert(p);
  /* Non-dyadic values test ordered rounding, not only exact binary inputs. */
  for(size_t i=0;i<n;++i) p[i]=(float)((int)((i*17+(size_t)salt)%61)-30)/61.0f;
  return p;
}
static nml_cl_buffer *upload(nml_cl_context *c,const float *p,size_t n) {
  nml_cl_buffer *b=NULL; checked(nml_cl_upload(c,p,n,&b,err,sizeof(err)));
  assert(b); return b;
}
static nml_cl_buffer *fixture(nml_cl_context *c,size_t n,int salt,int special) {
  float *p=data(n,salt);
  if(special==1) for(size_t i=0;i<n;++i) p[i]=i%2?-0.0f:0.0f;
  if(special==2 && n>=3) { p[0]=NAN; p[1]=INFINITY; p[2]=-INFINITY; }
  if(special==3) for(size_t i=0;i<n;++i) p[i]=3e38f;
  nml_cl_buffer *b=upload(c,p,n); free(p); return b;
}
static Input make_input(nml_cl_context *c,Shape s,int special) {
  int d=s.hq*s.hd,kv=s.hkv*s.hd,r=s.batch*s.tokens;
  float *table=data((size_t)s.positions*s.hd,0);
  for(int t=0;t<s.positions;++t) for(int j=0;j<s.hd/2;++j) {
    double angle=(double)t/pow(10000.0,2.0*j/s.hd);
    size_t i=(size_t)t*s.hd+2*(size_t)j;
    table[i]=(float)cos(angle); table[i+1]=(float)sin(angle);
  }
  Input x={0};
  x.x=fixture(c,(size_t)r*d,1,special);
  x.wq=fixture(c,(size_t)d*d,2,special==3?3:0);
  x.wk=fixture(c,(size_t)d*kv,3,0); x.wv=fixture(c,(size_t)d*kv,4,0);
  x.rope=upload(c,table,(size_t)s.positions*s.hd); free(table);
  x.gate=fixture(c,(size_t)d*s.hidden,5,0);
  x.up=fixture(c,(size_t)d*s.hidden,6,special==3?3:0);
  x.head=fixture(c,(size_t)d*s.vocab,7,0);
  return x;
}
static void release_input(Input x) {
  nml_cl_buffer *all[]={x.x,x.wq,x.wk,x.wv,x.rope,x.gate,x.up,x.head};
  for(size_t i=0;i<sizeof(all)/sizeof(all[0]);++i) nml_cl_buffer_release(all[i]);
}
static Output compute(Input x,Shape s,int op,int vec) {
  Output o={0}; int d=s.hq*s.hd,r=s.batch*s.tokens;
  if(op==0) {
    o.count=3; o.counts[0]=(size_t)r*d; o.counts[1]=o.counts[2]=(size_t)r*s.hkv*s.hd;
    if(vec) checked(nml_cl_decoder_qkv4(x.x,x.wq,x.wk,x.wv,x.rope,s.batch,s.tokens,s.hq,s.hkv,
        s.hd,s.positions,s.offset,&o.p[0],&o.p[1],&o.p[2],err,sizeof(err)));
    else checked(nml_cl_decoder_qkv(x.x,x.wq,x.wk,x.wv,x.rope,s.batch,s.tokens,s.hq,s.hkv,
        s.hd,s.positions,s.offset,&o.p[0],&o.p[1],&o.p[2],err,sizeof(err)));
    assert(o.p[0]!=o.p[1] && o.p[0]!=o.p[2] && o.p[1]!=o.p[2]);
  } else if(op==1) {
    o.count=1; o.counts[0]=(size_t)r*s.hidden;
    if(vec) checked(nml_cl_decoder_gate_up4(x.x,x.gate,x.up,r,d,s.hidden,&o.p[0],err,sizeof(err)));
    else checked(nml_cl_decoder_gate_up(x.x,x.gate,x.up,r,d,s.hidden,&o.p[0],err,sizeof(err)));
  } else {
    o.count=1; o.counts[0]=(size_t)r*s.vocab;
    if(vec) checked(nml_cl_decoder_small_matmul4(x.x,x.head,r,d,s.vocab,&o.p[0],err,sizeof(err)));
    else checked(nml_cl_matmul(x.x,x.head,r,d,s.vocab,&o.p[0],err,sizeof(err)));
  }
  for(int j=0;j<o.count;++j) assert(o.p[j]);
  return o;
}
static void release_output(Output o) {
  for(int j=0;j<o.count;++j) nml_cl_buffer_release(o.p[j]);
}
static void check_case(nml_cl_context *c,Shape s,int special) {
  size_t initial=nml_cl_used(c);
  Input x=make_input(c,s,special);
  size_t inputs=nml_cl_used(c);
  for(int op=0;op<3;++op) {
    Output a=compute(x,s,op,0),b=compute(x,s,op,1);
    assert(a.count==b.count);
    for(int j=0;j<a.count;++j) {
      assert(a.counts[j]==b.counts[j] && a.p[j]!=b.p[j]);
      size_t n=a.counts[j];
      float *p=data(n,9),*q=data(n,10);
      checked(nml_cl_download(a.p[j],p,n,err,sizeof(err)));
      checked(nml_cl_download(b.p[j],q,n,err,sizeof(err)));
      for(size_t i=0;i<n;++i) {
        if(isnan(p[i])) assert(isnan(q[i]));
        else assert(memcmp(p+i,q+i,sizeof(float))==0);
        if(special<2) assert(isfinite(q[i]));
      }
      /* Independent FP64 oracle for the unfused output projection. */
      if(op==2 && special==0) {
        int d=s.hq*s.hd,r=s.batch*s.tokens;
        float *input=data((size_t)r*d,1),*w=data((size_t)d*s.vocab,7);
        for(int row=0;row<r;++row) for(int col=0;col<s.vocab;++col) {
          double ref=0;
          for(int k=0;k<d;++k) ref+=(double)input[(size_t)row*d+k]*w[(size_t)k*s.vocab+col];
          assert(fabs((double)q[(size_t)row*s.vocab+col]-ref)<=3e-5+3e-4*fabs(ref));
        }
        free(input); free(w);
      }
      free(p); free(q);
    }
    release_output(a); release_output(b);
    assert(nml_cl_used(c)==inputs);
  }
  release_input(x); assert(nml_cl_used(c)==initial);
}
static uint64_t now_ns(void) {
  struct timespec t; assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
  return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void benchmark(nml_cl_context *c,FILE *out,Shape s,int op,int comma) {
  Input x=make_input(c,s,0);
  uint64_t timings[2][7];
  for(int i=-3;i<7;++i) for(int j=0;j<2;++j) {
    int vec=(i+3+j)%2;
    nml_cl_cache_stats before,after;
    checked(nml_cl_cache_get(c,&before,err,sizeof(err)));
    uint64_t start=now_ns();
    Output y=compute(x,s,op,vec);
    release_output(y);
    uint64_t elapsed=now_ns()-start;
    checked(nml_cl_cache_get(c,&after,err,sizeof(err)));
    if(i>=0) {
      assert(elapsed>0 && after.native_creates==before.native_creates);
      assert(after.reuses==before.reuses+(uint64_t)y.count);
      assert(!after.blocked && !after.release_errors);
      timings[vec][i]=elapsed;
    }
  }
  const char *name=op==0?"qkv":op==1?"gate_up":"output";
  fprintf(out,"%s{\"op\":\"%s\",\"batch\":%d,\"tokens\":%d,\"hq\":%d,\"hkv\":%d,\"head_dim\":%d,\"hidden\":%d,\"vocab\":%d,\"scalar_ns\":[",
      comma?",":"",name,s.batch,s.tokens,s.hq,s.hkv,s.hd,s.hidden,s.vocab);
  for(int i=0;i<7;++i) fprintf(out,"%s%" PRIu64,i?",":"",timings[0][i]);
  fputs("],\"vector_ns\":[",out);
  for(int i=0;i<7;++i) fprintf(out,"%s%" PRIu64,i?",":"",timings[1][i]);
  fputs("]}",out);
  release_input(x); assert(nml_cl_used(c)==0);
}
int main(int argc,char **argv) {
  assert(argc==2);
  nml_cl_context *c=NULL; nml_cl_info info;
  checked(nml_cl_open(NULL,1,0,128*1024*1024,&c,&info,err,sizeof(err)));
  assert(!info.is_gpu);
  const Shape cases[]={
    {1,1,2,1,8,12,16,4,3},
    {2,3,4,2,8,20,28,12,5},
    {1,7,3,1,16,28,36,16,9},
    {1,1,3,3,6,13,19,4,3}, /* deliberately scalar fallback */
    {2,2,2,1,10,16,17,8,6}, /* mixed vector and fallback */
    {1,1,4,2,32,256,512,256,128},
    {2,1,8,2,32,512,1024,256,64},
    {1,1,1,1,8,4,4,1,0}
  };
  int groups=0;
  for(int cache=0;cache<2;++cache) {
    checked(nml_cl_cache_set_limit(c,cache?16*1024*1024:0,err,sizeof(err)));
    for(size_t i=0;i<sizeof(cases)/sizeof(cases[0]);++i) {
      check_case(c,cases[i],0); ++groups;
    }
    for(int special=1;special<=3;++special) {
      check_case(c,cases[0],special); ++groups;
      check_case(c,cases[3],special); ++groups;
    }
    checked(nml_cl_cache_trim(c,err,sizeof(err)));
    nml_cl_cache_stats stats;
    checked(nml_cl_cache_get(c,&stats,err,sizeof(err)));
    assert(stats.reserved_bytes==0 && !stats.blocked && !stats.release_errors);
  }
  checked(nml_cl_cache_set_limit(c,16*1024*1024,err,sizeof(err)));
  FILE *out=fopen(argv[1],"w"); assert(out);
  fprintf(out,"{\"schema\":\"nimml-decode-projection4/v1\",\"success\":true,\"is_gpu\":false,\"groups\":%d,\"warmup_pairs\":3,\"repeats\":7,\"rows\":[",groups);
  const Shape measured[]={{1,1,4,2,32,256,512,256,128},
    {1,1,8,2,32,512,1024,256,64},{2,1,8,2,32,512,1024,256,64},
    {1,1,8,2,64,1024,2048,256,64}};
  int comma=0;
  for(size_t i=0;i<sizeof(measured)/sizeof(measured[0]);++i) {
    check_case(c,measured[i],0);
    for(int op=0;op<3;++op) {
      benchmark(c,out,measured[i],op,comma); comma=1;
    }
  }
  checked(nml_cl_cache_trim(c,err,sizeof(err)));
  nml_cl_cache_stats stats;
  checked(nml_cl_cache_get(c,&stats,err,sizeof(err)));
  assert(stats.reserved_bytes==0);
  fputs("],\"outstanding_device_bytes\":0,\"reserved_bytes_after_trim\":0}\n",out);
  assert(fclose(out)==0); nml_cl_release(c);
  printf("PASS CPU OpenCL vector decode projection: %d groups + 12 paired shapes on %s\n",groups,info.name);
  return 0;
}
