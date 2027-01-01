/* Actual CPU OpenCL: fused RMS vs existing prepare+affine. */
#define _POSIX_C_SOURCE 200809L
#include "../src/nimml/backend/opencl/normalization.h"
#include "../src/nimml/backend/opencl/profiling.h"
#include "../src/nimml/backend/opencl/buffer_cache.h"
#include <assert.h>
#include <float.h>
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
  float *p=calloc(n,sizeof(float)); assert(p);
  for(size_t i=0;i<n;++i) p[i]=(float)((int)((i*17+(size_t)salt)%61)-30)/61.0f;
  return p;
}
static nml_cl_buffer *upload(nml_cl_context *c,const float *p,size_t n) {
  nml_cl_buffer *b=NULL; checked(nml_cl_upload(c,p,n,&b,err,sizeof(err)));
  assert(b); return b;
}
static nml_cl_buffer *old_rms(nml_cl_buffer *x,nml_cl_buffer *s,int rows,int width,float eps,
    nml_cl_buffer **z,nml_cl_buffer **iv) {
  nml_cl_buffer *y=NULL;
  checked(nml_cl_norm_prepare(x,rows,width,1,eps,z,iv,err,sizeof(err)));
  checked(nml_cl_norm_affine(*z,s,NULL,rows,width,1,&y,err,sizeof(err)));
  return y;
}
static void check_case(nml_cl_context *c,int rows,int width,float eps,int special) {
  size_t n=(size_t)rows*width, initial=nml_cl_used(c);
  float *x=data(n,1),*s=data((size_t)width,9);
  float *a=data(n,0),*b=data(n,0),*zhost=data(n,0),*ivhost=data((size_t)rows,0);
  for(int j=0;j<width;++j) s[j]+=0.7f;
  if(special==1) {
    for(size_t i=0;i<n;++i) x[i]=i%2?-0.0f:0.0f;
    for(int j=0;j<width;++j) s[j]=j%2?-1.0f:1.0f;
  } else if(special==2) {
    for(size_t i=0;i<n;++i) x[i]*=1e30f;
  } else if(special==3) {
    for(size_t i=0;i<n;++i) x[i]*=1e-20f;
  } else if(special==4) {
    x[n-1]=INFINITY; s[width-1]=0;
  } else if(special==5) {
    x[0]=NAN; s[0]=0;
  } else if(special==6) {
    x[0]=FLT_MAX;
    for(int j=0;j<width;++j) s[j]=FLT_MAX;
  }
  nml_cl_buffer *dx=upload(c,x,n),*ds=upload(c,s,(size_t)width);
  size_t used=nml_cl_used(c);
  nml_cl_buffer *z=NULL,*iv=NULL,*old=NULL,*fresh=NULL;
  checked(nml_cl_profile_reset(c,err,sizeof(err)));
  old=old_rms(dx,ds,rows,width,eps,&z,&iv);
  nml_cl_profile p;
  checked(nml_cl_profile_get(c,&p,err,sizeof(err)));
  assert(p.kernels.commands==2 && p.kernels.completed==2 && p.kernels.timed==2);
  assert(p.allocations==3 && p.uploads.commands==0 && p.downloads.commands==0);
  checked(nml_cl_download(old,a,n,err,sizeof(err)));
  checked(nml_cl_download(z,zhost,n,err,sizeof(err)));
  checked(nml_cl_download(iv,ivhost,(size_t)rows,err,sizeof(err)));
  nml_cl_buffer_release(old); nml_cl_buffer_release(z); nml_cl_buffer_release(iv);
  assert(nml_cl_used(c)==used);
  checked(nml_cl_profile_reset(c,err,sizeof(err)));
  checked(nml_cl_decoder_rms_affine(dx,ds,rows,width,eps,&fresh,err,sizeof(err)));
  checked(nml_cl_profile_get(c,&p,err,sizeof(err)));
  assert(p.kernels.commands==1 && p.kernels.completed==1 && p.kernels.timed==1);
  assert(p.allocations==1 && p.allocated_bytes==4*n && p.peak_bytes==used+4*n);
  assert(p.downloads.commands==0 && p.uploads.commands==0 && !p.event_release_errors);
  checked(nml_cl_download(fresh,b,n,err,sizeof(err)));
  int oldvalid=1,newvalid=1;
  for(int i=0;i<rows;++i) if(!isfinite(ivhost[i])) oldvalid=0;
  for(size_t i=0;i<n;++i) {
    if(!isfinite(zhost[i]) || !isfinite(a[i])) oldvalid=0;
    if(!isfinite(b[i])) newvalid=0;
    if(isfinite(a[i]) && isfinite(zhost[i]) && isfinite(ivhost[i/(size_t)width]))
      assert(memcmp(a+i,b+i,sizeof(float))==0);
  }
  assert(oldvalid==newvalid);
  if(special<4) {
    assert(newvalid);
    for(int r=0;r<rows;++r) {
      double sum=0;
      for(int j=0;j<width;++j) {
        double t=x[(size_t)r*width+j]; sum+=t*t;
      }
      double inv=1.0/sqrt(sum/width+(double)eps);
      for(int j=0;j<width;++j) {
        size_t i=(size_t)r*width+j;
        double ref=(double)x[i]*inv*s[j];
        assert(fabs((double)b[i]-ref)<=3e-5+3e-4*fabs(ref));
      }
    }
  }
  checked(nml_cl_download(dx,a,n,err,sizeof(err)));
  assert(memcmp(a,x,n*sizeof(float))==0);
  checked(nml_cl_download(ds,zhost,(size_t)width,err,sizeof(err)));
  assert(memcmp(zhost,s,(size_t)width*sizeof(float))==0);
  nml_cl_buffer_release(fresh); nml_cl_buffer_release(dx); nml_cl_buffer_release(ds);
  assert(nml_cl_used(c)==initial);
  free(x); free(s); free(a); free(b); free(zhost); free(ivhost);
}
static uint64_t now_ns(void) {
  struct timespec t; assert(clock_gettime(CLOCK_MONOTONIC,&t)==0);
  return (uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;
}
static void bench(nml_cl_context *c,FILE *out,int rows,int width,int comma) {
  size_t n=(size_t)rows*width;
  float *x=data(n,1),*s=data((size_t)width,9);
  nml_cl_buffer *dx=upload(c,x,n),*ds=upload(c,s,(size_t)width);
  uint64_t times[2][15];
  for(int i=-3;i<15;++i) for(int j=0;j<2;++j) {
    int fused=(i+3+j)%2;
    nml_cl_cache_stats before,after;
    checked(nml_cl_cache_get(c,&before,err,sizeof(err)));
    nml_cl_buffer *y=NULL,*z=NULL,*iv=NULL;
    uint64_t t=now_ns();
    if(fused) checked(nml_cl_decoder_rms_affine(dx,ds,rows,width,1e-6f,&y,err,sizeof(err)));
    else y=old_rms(dx,ds,rows,width,1e-6f,&z,&iv);
    nml_cl_buffer_release(y); nml_cl_buffer_release(z); nml_cl_buffer_release(iv);
    uint64_t elapsed=now_ns()-t;
    checked(nml_cl_cache_get(c,&after,err,sizeof(err)));
    if(i>=0) {
      assert(elapsed>0 && after.native_creates==before.native_creates);
      assert(after.reuses==before.reuses+(fused?1u:3u));
      assert(!after.blocked && !after.release_errors);
      times[fused][i]=elapsed;
    }
  }
  fprintf(out,"%s{\"rows\":%d,\"width\":%d,\"reference_ns\":[",comma?",":"",rows,width);
  for(int i=0;i<15;++i) fprintf(out,"%s%" PRIu64,i?",":"",times[0][i]);
  fputs("],\"fused_ns\":[",out);
  for(int i=0;i<15;++i) fprintf(out,"%s%" PRIu64,i?",":"",times[1][i]);
  fputs("]}",out);
  nml_cl_buffer_release(dx); nml_cl_buffer_release(ds); free(x); free(s);
  assert(nml_cl_used(c)==0);
}
int main(int argc,char **argv) {
  assert(argc==2);
  nml_cl_context *c=NULL; nml_cl_info info;
  checked(nml_cl_open_profiled(NULL,1,0,32*1024*1024,&c,&info,err,sizeof(err)));
  assert(!info.is_gpu);
  const int widths[]={1,3,7,8,31,128,255,256,257,513,1024,4096};
  int cases=0;
  for(int cache=0;cache<2;++cache) {
    checked(nml_cl_cache_set_limit(c,cache?2*1024*1024:0,err,sizeof(err)));
    for(int rows=1;rows<=7;rows+=2)
      for(size_t i=0;i<sizeof(widths)/sizeof(widths[0]);++i) {
        check_case(c,rows,widths[i],1e-6f,0); ++cases;
      }
    for(int special=1;special<=6;++special) {
      check_case(c,2,7,special==3?1e-20f:1e-6f,special); ++cases;
      check_case(c,7,257,special==3?1e-20f:1e-6f,special); ++cases;
    }
    checked(nml_cl_cache_trim(c,err,sizeof(err)));
    nml_cl_cache_stats st; checked(nml_cl_cache_get(c,&st,err,sizeof(err)));
    assert(st.reserved_bytes==0 && !st.blocked && !st.release_errors);
  }
  nml_cl_release(c); c=NULL;
  checked(nml_cl_open(NULL,1,0,32*1024*1024,&c,&info,err,sizeof(err)));
  checked(nml_cl_cache_set_limit(c,2*1024*1024,err,sizeof(err)));
  FILE *out=fopen(argv[1],"w"); assert(out);
  fprintf(out,"{\"schema\":\"nimml-fused-rms/v1\",\"success\":true,\"cases\":%d,\"is_gpu\":false,\"warmup_pairs\":3,\"repeats\":15,\"rows\":[",cases);
  const int shapes[][2]={{1,128},{1,256},{2,256},{7,256},{1,1024},{1,4096}};
  for(size_t i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i)
    bench(c,out,shapes[i][0],shapes[i][1],i!=0);
  checked(nml_cl_cache_trim(c,err,sizeof(err)));
  nml_cl_cache_stats st; checked(nml_cl_cache_get(c,&st,err,sizeof(err)));
  assert(st.reserved_bytes==0);
  fputs("],\"outstanding_device_bytes\":0,\"reserved_bytes_after_trim\":0}\n",out);
  assert(fclose(out)==0); nml_cl_release(c);
  printf("PASS fused RMS: %d actual OpenCL cases and six paired timing shapes on %s\n",cases,info.name);
  return 0;
}
