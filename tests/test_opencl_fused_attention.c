/* Actual CPU OpenCL: fused attention vs historical two-stage path.
 * Native mock fault tests are separate, non-computing tests. */
#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/decode.h"
#include "../src/nimml/backend/opencl/profiling.h"
#include "../src/nimml/backend/opencl/buffer_cache.h"
#include "../src/nimml/backend/opencl/decoder_kernel_cache.h"
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static char err[2048];
static void checked(int rc) {
  if(rc) { fprintf(stderr,"OpenCL error %d: %s\n",rc,err); abort(); }
}
static float *data(size_t n,int salt) {
  float *p=calloc(n?n:1,sizeof(float)); assert(p);
  for(size_t i=0;i<n;++i) p[i]=(float)((int)((i*17+(size_t)salt)%61)-30)/61.0f;
  return p;
}
static nml_cl_buffer *upload(nml_cl_context *c,const float *p,size_t n) {
  nml_cl_buffer *b=NULL; checked(nml_cl_upload(c,p,n,&b,err,sizeof(err)));
  assert(b); return b;
}
static size_t qrows(nml_cl_attention_spec s) {
  return (size_t)s.batch*s.query_heads*s.queries;
}
static size_t qcount(nml_cl_attention_spec s) { return qrows(s)*s.width; }
static size_t kcount(nml_cl_attention_spec s) {
  return (size_t)s.batch*s.kv_heads*s.keys*s.width;
}
static int eligible(nml_cl_attention_spec s,int mode) {
  if(!mode || s.batch<=0 || s.queries<=0) return 0;
  if(s.queries<=7/s.batch) return 1;
  return mode>=2 && s.keys>=8 && s.keys<=512 && s.width<=256;
}
static nml_cl_buffer *forward(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    nml_cl_attention_spec s,int fused) {
  nml_cl_buffer *out=NULL;
  checked(fused==3?nml_cl_decoder_prefill_attention4(q,k,v,&s,&out,err,sizeof(err)):
          fused==2?nml_cl_decoder_prefill_attention(q,k,v,&s,&out,err,sizeof(err)):
          fused==1?nml_cl_decoder_attention(q,k,v,&s,&out,err,sizeof(err)):
                   nml_cl_attention(q,k,v,&s,&out,err,sizeof(err)));
  assert(out); return out;
}
static nml_cl_buffer *step(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    nml_cl_buffer *ck,nml_cl_buffer *cv,nml_cl_attention_spec s,int cap,int fused) {
  nml_cl_buffer *out=NULL;
  checked(fused==3?nml_cl_decoder_prefill_kv_step4(q,k,v,ck,cv,&s,cap,&out,err,sizeof(err)):
          fused==2?nml_cl_decoder_prefill_kv_step(q,k,v,ck,cv,&s,cap,&out,err,sizeof(err)):
          fused==1?nml_cl_decoder_kv_step(q,k,v,ck,cv,&s,cap,&out,err,sizeof(err)):
                   nml_cl_kv_step(q,k,v,ck,cv,&s,cap,&out,err,sizeof(err)));
  assert(out); return out;
}
static void accounting(nml_cl_context *c,nml_cl_attention_spec s,int fused,
    int cached,size_t baseline) {
  nml_cl_profile p; checked(nml_cl_profile_get(c,&p,err,sizeof(err)));
  size_t rows=qrows(s),output=4*qcount(s);
  size_t scratch=eligible(s,fused)?0:8*rows;
  uint64_t commands=rows?(scratch?2:1):0;
  if(cached) ++commands;
  assert(p.kernels.commands==commands && p.kernels.completed==commands && p.kernels.timed==commands);
  uint64_t allocations=rows?1u+(unsigned)(scratch!=0):0u;
  assert(p.allocations==allocations);
  assert(p.allocated_bytes==output+scratch && p.peak_bytes==baseline+output+scratch);
  assert(p.live_bytes==baseline+output);
  assert(!p.uploads.commands && !p.downloads.commands && !p.event_release_errors);
  assert(!p.kernels.timing_errors && !p.allocation_failures);
}
static void compare(nml_cl_buffer *a,nml_cl_buffer *b,size_t n,const double *expected) {
  float *x=data(n,0),*y=data(n,0);
  assert(a!=b);
  checked(nml_cl_download(a,x,n,err,sizeof(err)));
  checked(nml_cl_download(b,y,n,err,sizeof(err)));
  for(size_t i=0;i<n;++i) {
    if(isnan(x[i])) assert(isnan(y[i]));
    else assert(memcmp(x+i,y+i,sizeof(float))==0);
    if(expected) assert(isfinite(y[i]) &&
      fabs((double)y[i]-expected[i])<=4e-5+4e-4*fabs(expected[i]));
  }
  free(x); free(y);
}
static void exact_host(nml_cl_buffer *x,const float *host,size_t n) {
  float *copy=data(n,0);
  checked(nml_cl_download(x,copy,n,err,sizeof(err)));
  assert(memcmp(copy,host,4*n)==0); free(copy);
}
static double *oracle(nml_cl_attention_spec s,const float *q,const float *k,const float *v) {
  double *out=calloc(qcount(s)?qcount(s):1,sizeof(double)); assert(out);
  double *prob=calloc((size_t)(s.keys?s.keys:1),sizeof(double)); assert(prob);
  for(size_t r=0;r<qrows(s);++r) {
    int t=(int)(r%(size_t)s.queries);
    size_t head=r/(size_t)s.queries,batch=head/(size_t)s.query_heads;
    int h=(int)(head%(size_t)s.query_heads),d=s.width;
    size_t qi=r*d,kb=(batch*s.kv_heads+(size_t)(h/(s.query_heads/s.kv_heads)))*s.keys*d;
    int end=s.causal?s.query_offset+t+1:s.keys;
    double max=-INFINITY,total=0;
    for(int j=0;j<end;++j) {
      double score=0;
      for(int f=0;f<d;++f) score+=(double)q[qi+f]*k[kb+(size_t)j*d+f];
      prob[j]=score/sqrt((double)d); max=fmax(max,prob[j]);
    }
    for(int j=0;j<end;++j) { prob[j]=exp(prob[j]-max); total+=prob[j]; }
    for(int f=0;f<d;++f) {
      double y=0;
      for(int j=0;j<end;++j) y+=prob[j]/total*v[kb+(size_t)j*d+f];
      out[qi+f]=y;
    }
  }
  free(prob); return out;
}
static void forward_case(nml_cl_context *c,nml_cl_attention_spec s,int special,int mode) {
  s.scale=(float)(1.0/sqrt((double)s.width));
  size_t nq=qcount(s),nk=kcount(s);
  float *q=data(nq,3),*k=data(nk,5),*v=data(nk,7);
  if(special==1) {
    for(size_t i=0;i<nq;++i) q[i]=i%2?-0.0f:0.0f;
  } else if(special==2) {
    for(size_t i=0;i<nq;++i) q[i]*=100;
    for(size_t i=0;i<nk;++i) k[i]*=100;
  } else if(special==3) {
    for(size_t i=0;i<nq;++i) q[i]=1e30f;
    for(size_t i=0;i<nk;++i) k[i]=1e30f;
  } else if(special==4) {
    q[0]=NAN;
  } else if(special==5) {
    /* Raw ABI only: the public wrapper rejects nonfinite inputs. */
    for(int j=s.query_offset+s.queries;j<s.keys;++j)
      for(int f=0;f<s.width;++f) { k[(size_t)j*s.width+f]=NAN; v[(size_t)j*s.width+f]=INFINITY; }
  } else if(special==6) {
    /* First visible group contains an invalid key in lane 3. */
    assert(s.query_offset>=3 && s.keys>=4);
    k[3*(size_t)s.width]=INFINITY;
  } else if(special==7) {
    /* First visible scalar tail, after one complete group of four. */
    assert(s.query_offset==4 && s.keys>=5);
    k[4*(size_t)s.width]=NAN;
  } else if(special==8) {
    /* Nonfinite V at a visible key, raw ABI only. */
    assert(s.keys>0);
    v[0]=INFINITY;
  }
  nml_cl_buffer *dq=upload(c,q,nq),*dk=upload(c,k,nk),*dv=upload(c,v,nk);
  size_t initial=nml_cl_used(c);
  checked(nml_cl_profile_reset(c,err,sizeof(err)));
  int reference=mode==3?2:0;
  nml_cl_buffer *a=forward(dq,dk,dv,s,reference); accounting(c,s,reference,0,initial);
  checked(nml_cl_profile_reset(c,err,sizeof(err)));
  nml_cl_buffer *b=forward(dq,dk,dv,s,mode); accounting(c,s,mode,0,initial+4*nq);
  /* Saturated logits use strict prior-kernel parity rather than an
   * ill-conditioned absolute-error assertion on different arithmetic. */
  double *expected=(special<2||special==5)?oracle(s,q,k,v):NULL;
  compare(a,b,nq,expected); free(expected);
  if(special==3||special==4||special==6||special==7) {
    float *out=data(nq,0);
    checked(nml_cl_download(b,out,nq,err,sizeof(err)));
    for(int f=0;f<s.width;++f) assert(isnan(out[f]));
    free(out);
  }
  exact_host(dq,q,nq); exact_host(dk,k,nk); exact_host(dv,v,nk);
  nml_cl_buffer_release(a); nml_cl_buffer_release(b);
  nml_cl_buffer_release(dq); nml_cl_buffer_release(dk); nml_cl_buffer_release(dv);
  free(q); free(k); free(v); assert(nml_cl_used(c)==0);
}
static void kv_case(nml_cl_context *c,int batch,int hq,int hkv,int width,int cap,
                    const int *chunks,int count,int mode) {
  nml_cl_buffer *ak=NULL,*av=NULL,*bk=NULL,*bv=NULL;
  checked(nml_cl_kv_create(c,batch,hkv,cap,width,&ak,&av,err,sizeof(err)));
  checked(nml_cl_kv_create(c,batch,hkv,cap,width,&bk,&bv,err,sizeof(err)));
  size_t storage=nml_cl_used(c);
  float *fullk=data((size_t)batch*hkv*cap*width,0),*fullv=data((size_t)batch*hkv*cap*width,0);
  int offset=0;
  for(int i=0;i<count;++i) {
    int t=chunks[i],next=offset+t; assert(next<=cap);
    nml_cl_attention_spec s={batch,hq,hkv,t,next,width,1,offset,(float)(1.0/sqrt((double)width))};
    size_t nq=qcount(s),nc=(size_t)batch*hkv*t*width;
    float *q=data(nq,13+i),*k=data(nc,23+i),*v=data(nc,31+i);
    for(int h=0;h<batch*hkv;++h) {
      memcpy(fullk+((size_t)h*cap+offset)*width,k+(size_t)h*t*width,(size_t)t*width*4);
      memcpy(fullv+((size_t)h*cap+offset)*width,v+(size_t)h*t*width,(size_t)t*width*4);
    }
    nml_cl_buffer *dq=upload(c,q,nq),*dk=upload(c,k,nc),*dv=upload(c,v,nc);
    size_t initial=nml_cl_used(c);
    checked(nml_cl_profile_reset(c,err,sizeof(err)));
    int reference=mode==3?2:0;
    nml_cl_buffer *a=step(dq,dk,dv,ak,av,s,cap,reference); accounting(c,s,reference,1,initial);
    checked(nml_cl_profile_reset(c,err,sizeof(err)));
    nml_cl_buffer *b=step(dq,dk,dv,bk,bv,s,cap,mode); accounting(c,s,mode,1,initial+4*nq);
    size_t nk=kcount(s);
    float *compactk=data(nk,0),*compactv=data(nk,0);
    for(int h=0;h<batch*hkv;++h) {
      memcpy(compactk+(size_t)h*next*width,fullk+(size_t)h*cap*width,(size_t)next*width*4);
      memcpy(compactv+(size_t)h*next*width,fullv+(size_t)h*cap*width,(size_t)next*width*4);
    }
    double *expected=oracle(s,q,compactk,compactv);
    compare(a,b,nq,expected);
    nml_cl_buffer *sk=NULL,*sv=NULL,*tk=NULL,*tv=NULL;
    checked(nml_cl_kv_snapshot(ak,av,batch,hkv,cap,width,next,&sk,&sv,err,sizeof(err)));
    checked(nml_cl_kv_snapshot(bk,bv,batch,hkv,cap,width,next,&tk,&tv,err,sizeof(err)));
    compare(sk,tk,nk,NULL); compare(sv,tv,nk,NULL);
    exact_host(tk,compactk,nk); exact_host(tv,compactv,nk);
    exact_host(dq,q,nq); exact_host(dk,k,nc); exact_host(dv,v,nc);
    free(expected); free(compactk); free(compactv);
    nml_cl_buffer_release(sk); nml_cl_buffer_release(sv);
    nml_cl_buffer_release(tk); nml_cl_buffer_release(tv);
    nml_cl_buffer_release(a); nml_cl_buffer_release(b);
    nml_cl_buffer_release(dq); nml_cl_buffer_release(dk); nml_cl_buffer_release(dv);
    free(q); free(k); free(v); assert(nml_cl_used(c)==storage); offset=next;
  }
  nml_cl_buffer_release(ak); nml_cl_buffer_release(av);
  nml_cl_buffer_release(bk); nml_cl_buffer_release(bv);
  free(fullk); free(fullv); assert(nml_cl_used(c)==0);
}
static uint64_t now_ns(void) {
  struct timespec t; assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
  return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void bench(nml_cl_context *c,FILE *out,nml_cl_attention_spec s,int comma,int mode) {
  s.scale=(float)(1.0/sqrt((double)s.width));
  size_t nq=qcount(s),nk=kcount(s);
  float *q=data(nq,3),*k=data(nk,5),*v=data(nk,7);
  nml_cl_buffer *dq=upload(c,q,nq),*dk=upload(c,k,nk),*dv=upload(c,v,nk);
  uint64_t timings[2][15];
  for(int i=-3;i<15;++i) for(int j=0;j<2;++j) {
    int fused=(i+3+j)%2;
    nml_cl_cache_stats before,after;
    checked(nml_cl_cache_get(c,&before,err,sizeof(err)));
    uint64_t started=now_ns();
    int chosen=fused?mode:mode-1;
    nml_cl_buffer *y=forward(dq,dk,dv,s,chosen);
    nml_cl_buffer_release(y);
    uint64_t elapsed=now_ns()-started;
    checked(nml_cl_cache_get(c,&after,err,sizeof(err)));
    if(i>=0) {
      assert(elapsed>0 && before.native_creates==after.native_creates);
      assert(after.reuses==before.reuses+(eligible(s,chosen)?1u:2u));
      assert(!after.blocked && !after.release_errors);
      timings[fused][i]=elapsed;
    }
  }
  fprintf(out,"%s{\"batch\":%d,\"heads\":%d,\"kv_heads\":%d,\"queries\":%d,\"keys\":%d,\"width\":%d,\"reference_ns\":[",
    comma?",":"",s.batch,s.query_heads,s.kv_heads,s.queries,s.keys,s.width);
  for(int i=0;i<15;++i) fprintf(out,"%s%" PRIu64,i?",":"",timings[0][i]);
  fputs("],\"fused_ns\":[",out);
  for(int i=0;i<15;++i) fprintf(out,"%s%" PRIu64,i?",":"",timings[1][i]);
  fputs("]}",out);
  nml_cl_buffer_release(dq); nml_cl_buffer_release(dk); nml_cl_buffer_release(dv);
  free(q); free(k); free(v); assert(nml_cl_used(c)==0);
}
/* Prove selection and caching of both names on actual OpenCL, independently
 * of the equality of numerical results and dispatch/allocator counts. */
static void vector_dispatch(void) {
  nml_cl_context *c=NULL; nml_cl_info info;
  checked(nml_cl_open_profiled(NULL,1,0,32*1024*1024,&c,&info,err,sizeof(err)));
  assert(!info.is_gpu);
  checked(nml_cl_decoder_kernel_cache_set(c,1,err,sizeof(err)));
  const nml_cl_attention_spec shapes[]={
    {1,2,1,8,9,8,1,1,1},{1,2,1,8,9,7,1,1,1},
    {1,2,1,8,9,9,1,1,1},{2,2,1,4,11,13,1,7,1}};
  for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i) {
    nml_cl_attention_spec s=shapes[i];
    s.scale=(float)(1.0/sqrt((double)s.width));
    size_t nq=qcount(s),nk=kcount(s);
    float *q=data(nq,3),*k=data(nk,5),*v=data(nk,7);
    nml_cl_buffer *dq=upload(c,q,nq),*dk=upload(c,k,nk),*dv=upload(c,v,nk);
    size_t initial=nml_cl_used(c);
    checked(nml_cl_profile_reset(c,err,sizeof(err)));
    nml_cl_buffer *a=forward(dq,dk,dv,s,2); accounting(c,s,2,0,initial);
    checked(nml_cl_profile_reset(c,err,sizeof(err)));
    nml_cl_buffer *b=forward(dq,dk,dv,s,3); accounting(c,s,3,0,initial+4*nq);
    compare(a,b,nq,NULL);
    nml_cl_decoder_kernel_stats st;
    checked(nml_cl_decoder_kernel_cache_get(c,&st,err,sizeof(err)));
    assert(st.entries==2 && st.creates==2 && st.create_calls==2 && st.hits==2*i);
    assert(!st.creation_failures && !st.release_errors && !st.blocked && !st.counter_overflow);
    nml_cl_buffer_release(a); nml_cl_buffer_release(b);
    nml_cl_buffer_release(dq); nml_cl_buffer_release(dk); nml_cl_buffer_release(dv);
    free(q); free(k); free(v); assert(nml_cl_used(c)==0);
  }
  checked(nml_cl_decoder_kernel_cache_set(c,0,err,sizeof(err)));
  nml_cl_decoder_kernel_stats st;
  checked(nml_cl_decoder_kernel_cache_get(c,&st,err,sizeof(err)));
  assert(!st.entries && st.release_calls==2);
  nml_cl_release(c);
}
int main(int argc,char **argv) {
  assert(argc==2);
  nml_cl_context *c=NULL; nml_cl_info info;
  checked(nml_cl_open_profiled(NULL,1,0,32*1024*1024,&c,&info,err,sizeof(err)));
  assert(!info.is_gpu);
  const nml_cl_attention_spec shapes[]={
    {1,1,1,1,1,1,1,0,1},{1,4,2,1,17,7,1,16,1},
    {2,4,2,3,11,8,1,4,1},{1,6,1,7,9,13,1,2,1},
    {1,2,2,8,8,5,1,0,1},{2,4,2,4,12,8,1,8,1},
    {1,3,1,3,7,9,0,0,1},{2,2,2,2,13,17,0,0,1},
    {1,2,1,1,257,33,1,256,1},{0,2,1,2,3,4,1,1,1},
    {2,2,1,0,5,4,0,0,1},{2,2,1,0,0,4,0,0,1}};
  int forwards=0,kv_steps=0,prefill_forwards=0,prefill_kv_steps=0;
  int vector_forwards=0,vector_kv_steps=0;
  const int a[]={3,1,2,1},b[]={7,8,1},d[]={4,2,1};
  /* Include both sides of each dispatcher boundary, rectangular attention,
   * distinct capacity stride, all head mappings and partial final rows. */
  const nml_cl_attention_spec prefill_shapes[]={
    {1,2,1,7,9,7,1,2,1},{1,2,1,8,8,7,1,0,1},{1,2,2,9,9,8,1,0,1},
    {2,4,2,4,11,8,1,7,1},{2,3,1,4,7,9,0,0,1},
    {1,2,1,8,511,9,1,503,1},{1,2,1,8,512,9,1,504,1},
    {1,2,1,8,513,9,1,505,1},{1,2,1,16,16,256,1,0,1},
    {1,2,1,16,16,257,1,0,1},{1,4,2,128,128,32,1,0,1},
    {1,2,2,8,37,5,0,0,1},{0,2,1,8,8,4,1,0,1},
    {2,2,1,0,8,4,0,0,1}};
  const int long_chunks[]={8,496,8,8};
  const int mixed_chunks[]={3,4,1,8};
  const nml_cl_attention_spec vector_shapes[]={
    {1,2,1,7,9,8,1,2,1},{1,2,1,8,8,7,1,0,1},
    {1,2,1,8,8,8,1,0,1},{1,2,2,9,9,9,1,0,1},
    {2,4,2,4,11,13,1,7,1},{2,3,1,4,7,9,0,0,1},
    {1,2,1,8,511,9,1,503,1},{1,2,1,8,512,9,1,504,1},
    {1,2,1,8,513,9,1,505,1},{1,2,1,16,16,255,1,0,1},
    {1,2,1,16,16,256,1,0,1},{1,2,1,16,16,257,1,0,1},
    {1,4,2,128,128,32,1,0,1},{1,2,2,8,37,11,0,0,1},
    {0,2,1,8,8,8,1,0,1},{2,2,1,0,8,8,0,0,1}};
  const nml_cl_attention_spec invalid_lane={1,2,1,8,13,9,1,5,1};
  const nml_cl_attention_spec invalid_tail={1,2,1,8,12,13,1,4,1};
  for(int cache=0;cache<2;++cache) {
    checked(nml_cl_cache_set_limit(c,cache?2*1024*1024:0,err,sizeof(err)));
    for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i) {
      forward_case(c,shapes[i],0,1); ++forwards;
    }
    for(int special=1;special<=4;++special) {
      forward_case(c,shapes[2],special,1); ++forwards;
    }
    forward_case(c,(nml_cl_attention_spec){1,2,1,2,9,5,1,1,1},5,1); ++forwards;
    kv_case(c,2,4,2,7,11,a,4,1); kv_steps+=4;
    kv_case(c,1,3,1,9,19,b,3,1); kv_steps+=3;
    kv_case(c,1,2,2,8,7,d,3,1); kv_steps+=3;
    for(size_t i=0;i<sizeof(prefill_shapes)/sizeof(prefill_shapes[0]);++i) {
      forward_case(c,prefill_shapes[i],0,2); ++prefill_forwards;
    }
    for(int special=1;special<=4;++special) {
      forward_case(c,prefill_shapes[3],special,2); ++prefill_forwards;
    }
    /* NaN/Inf in future suffix must remain unread, even at the bound. */
    forward_case(c,(nml_cl_attention_spec){1,2,1,8,512,5,1,500,1},5,2);
    ++prefill_forwards;
    kv_case(c,1,2,1,5,529,long_chunks,4,2); prefill_kv_steps+=4;
    kv_case(c,2,4,2,7,21,mixed_chunks,4,2); prefill_kv_steps+=4;
    for(size_t i=0;i<sizeof(vector_shapes)/sizeof(vector_shapes[0]);++i) {
      forward_case(c,vector_shapes[i],0,3); ++vector_forwards;
    }
    for(int special=1;special<=4;++special) {
      forward_case(c,vector_shapes[4],special,3); ++vector_forwards;
    }
    forward_case(c,(nml_cl_attention_spec){1,2,1,8,512,9,1,500,1},5,3);
    ++vector_forwards;
    forward_case(c,invalid_lane,6,3); ++vector_forwards;
    forward_case(c,invalid_tail,7,3); ++vector_forwards;
    forward_case(c,invalid_tail,8,3); ++vector_forwards;
    kv_case(c,1,2,1,9,529,long_chunks,4,3); vector_kv_steps+=4;
    kv_case(c,2,4,2,13,21,mixed_chunks,4,3); vector_kv_steps+=4;
    checked(nml_cl_cache_trim(c,err,sizeof(err)));
    nml_cl_cache_stats s; checked(nml_cl_cache_get(c,&s,err,sizeof(err)));
    assert(s.reserved_bytes==0 && !s.blocked && !s.release_errors);
  }
  nml_cl_release(c); c=NULL;
  checked(nml_cl_open(NULL,1,0,32*1024*1024,&c,&info,err,sizeof(err)));
  checked(nml_cl_cache_set_limit(c,2*1024*1024,err,sizeof(err)));
  FILE *out=fopen(argv[1],"w"); assert(out);
  fprintf(out,"{\"schema\":\"nimml-fused-attention/v1\",\"success\":true,\"is_gpu\":false,\"forward_cases\":%d,\"kv_steps\":%d,\"warmup_pairs\":3,\"repeats\":15,\"rows\":[",forwards,kv_steps);
  const nml_cl_attention_spec measured[]={
    {1,4,2,1,16,32,1,15,1},{1,4,2,1,128,32,1,127,1},
    {1,8,2,1,64,32,1,63,1},{2,8,2,1,64,32,1,63,1},
    {1,8,2,1,512,32,1,511,1},{1,8,2,7,128,64,1,121,1}};
  for(size_t i=0;i<sizeof(measured)/sizeof(measured[0]);++i)
    bench(c,out,measured[i],i!=0,1);
  fprintf(out,"],\"prefill_forward_cases\":%d,\"prefill_kv_steps\":%d,\"prefill_rows\":[",
          prefill_forwards,prefill_kv_steps);
  const nml_cl_attention_spec prefill_measured[]={
    {1,4,2,16,16,32,1,0,1},{1,4,2,128,128,32,1,0,1},
    {1,8,2,64,64,32,1,0,1},{2,8,2,64,64,32,1,0,1},
    {1,4,2,512,512,32,1,0,1},{1,8,2,256,256,32,1,0,1}};
  for(size_t i=0;i<sizeof(prefill_measured)/sizeof(prefill_measured[0]);++i)
    bench(c,out,prefill_measured[i],i!=0,2);
  /* Same buffer and kernel cache policy for both vector/scalar paths. */
  checked(nml_cl_decoder_kernel_cache_set(c,1,err,sizeof(err)));
  fprintf(out,"],\"vector_forward_cases\":%d,\"vector_kv_steps\":%d,\"vector_rows\":[",
          vector_forwards,vector_kv_steps);
  for(size_t i=0;i<sizeof(prefill_measured)/sizeof(prefill_measured[0]);++i)
    bench(c,out,prefill_measured[i],i!=0,3);
  const nml_cl_attention_spec controls[]={
    {1,2,1,32,32,7,1,0,1},{1,4,2,128,128,33,1,0,1}};
  for(size_t i=0;i<sizeof(controls)/sizeof(controls[0]);++i)
    bench(c,out,controls[i],1,3);
  checked(nml_cl_decoder_kernel_cache_set(c,0,err,sizeof(err)));
  checked(nml_cl_cache_trim(c,err,sizeof(err)));
  nml_cl_cache_stats s; checked(nml_cl_cache_get(c,&s,err,sizeof(err)));
  assert(s.reserved_bytes==0);
  fputs("],\"outstanding_device_bytes\":0,\"reserved_bytes_after_trim\":0}\n",out);
  assert(fclose(out)==0); nml_cl_release(c);
  vector_dispatch();
  printf("PASS fused attention: %d forward cases, %d KV steps; prefill %d forward cases, %d KV steps; vector %d forward cases, %d KV steps; twenty paired timing shapes on %s\n",
    forwards,kv_steps,prefill_forwards,prefill_kv_steps,vector_forwards,vector_kv_steps,info.name);
  return 0;
}
