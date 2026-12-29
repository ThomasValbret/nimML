/* CPU test double for bridge lifetime/error paths ONLY. Does not execute
 * OpenCL source and must never be treated as GPU/numerical qualification. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
typedef int32_t I; typedef uint32_t U; typedef uint64_t UL; typedef void *H;
static int live;
static int platform,device;
typedef struct Object { size_t bytes; void *data; } Object;
int nml_mock_live(void) { return live; }
static H object(I *err) {
  Object *o=calloc(1,sizeof(*o)); *err=o?0:-6; if(o) ++live; return o;
}
static I release(H h) {
  if(h) { Object *o=h; free(o->data); free(o); --live; } return 0;
}
static I copy(const void *src,size_t bytes,size_t size,void *dst,size_t *actual) {
  if(actual) *actual=bytes;
  if(dst) { if(size<bytes) return -30; memcpy(dst,src,bytes); } return 0;
}
I clGetPlatformIDs(U count,H *out,U *num) { if(num)*num=1; if(out && count) out[0]=&platform; return 0; }
I clGetPlatformInfo(H p,U key,size_t size,void *out,size_t *actual) {
  (void)p;(void)key; const char value[]="NimML lifecycle test double";
  return copy(value,sizeof(value),size,out,actual);
}
I clGetDeviceIDs(H p,UL type,U count,H *out,U *num) {
  (void)p; if(type!=2) { if(num)*num=0; return -1; }
  if(num)*num=1;
  if(out && count)out[0]=&device;
  return 0;
}
I clGetDeviceInfo(H d,U key,size_t size,void *out,size_t *actual) {
  (void)d;
  if(key==0x102B || key==0x102C || key==0x102F) {
    const char name[]="CPU mock (not OpenCL compute)";
    return copy(name,sizeof(name),size,out,actual);
  }
  if(key==0x1000 || key==0x101F || key==0x1010) {
    UL value=key==0x1000?2:1024*1024; return copy(&value,sizeof(value),size,out,actual);
  }
  if(key==0x1027 || key==0x1028) { U yes=1; return copy(&yes,sizeof(yes),size,out,actual); }
  if(key==0x1005) { size_t s[]={256,256,256}; return copy(s,sizeof(s),size,out,actual); }
  return -30;
}
H clCreateContext(const intptr_t *props,U n,const H *ds,void (*cb)(const char*,const void*,size_t,void*),void *u,I *err) {
  (void)props;(void)n;(void)ds;(void)cb;(void)u; return object(err);
}
I clReleaseContext(H h) { return release(h); }
H clCreateCommandQueue(H c,H d,UL flags,I *err) { (void)c;(void)d;(void)flags; return object(err); }
I clReleaseCommandQueue(H h) { return release(h); }
H clCreateProgramWithSource(H c,U n,const char **s,const size_t *lens,I *err) {
  (void)c;(void)n;(void)s;(void)lens; return object(err);
}
I clBuildProgram(H p,U n,const H *d,const char *opts,void (*cb)(H,void*),void *user) {
  (void)p;(void)n;(void)d;(void)opts;(void)cb;(void)user;
  return getenv("NIMML_MOCK_BUILD_FAIL")?-11:0;
}
I clGetProgramBuildInfo(H p,H d,U key,size_t size,void *out,size_t *actual) {
  (void)p;(void)d;(void)key; const char msg[]="injected build error";
  return copy(msg,sizeof(msg),size,out,actual);
}
I clReleaseProgram(H h) { return release(h); }
H clCreateKernel(H p,const char *name,I *err) { (void)p;(void)name; return object(err); }
I clGetKernelWorkGroupInfo(H k,H d,U key,size_t size,void *out,size_t *actual) {
  (void)k;(void)d;(void)key; size_t value=256; return copy(&value,sizeof(value),size,out,actual);
}
I clReleaseKernel(H h) { return release(h); }
H clCreateBuffer(H c,UL flags,size_t bytes,void *src,I *err) {
  (void)c;(void)flags;(void)src;
  if(getenv("NIMML_MOCK_ALLOC_FAIL")){*err=-4; return NULL;}
  Object *o=object(err); if(!o) return NULL;
  o->bytes=bytes; o->data=calloc(bytes,1);
  if(!o->data){release(o);*err=-6;return NULL;} return o;
}
I clReleaseMemObject(H h) { return release(h); }
I clSetKernelArg(H k,U index,size_t bytes,const void *value) {
  (void)k;(void)index;(void)bytes;(void)value;
  return getenv("NIMML_MOCK_ARG_FAIL")?-51:0;
}
I clEnqueueWriteBuffer(H q,H h,U blocking,size_t offset,size_t bytes,const void *src,U count,const H *wait,H *event) {
  (void)q;(void)blocking;(void)count;(void)wait;(void)event;
  if(getenv("NIMML_MOCK_WRITE_FAIL"))return -30;
  Object *o=h; if(offset>o->bytes || bytes>o->bytes-offset)return -30;
  memcpy((char*)o->data+offset,src,bytes);return 0;
}
I clEnqueueReadBuffer(H q,H h,U blocking,size_t offset,size_t bytes,void *dst,U count,const H *wait,H *event) {
  (void)q;(void)blocking;(void)count;(void)wait;(void)event;
  Object *o=h; if(offset>o->bytes || bytes>o->bytes-offset)return -30;
  memcpy(dst,(char*)o->data+offset,bytes);return 0;
}
I clEnqueueNDRangeKernel(H q,H k,U dims,const size_t *off,const size_t *global,const size_t *local,U count,const H *wait,H *event) {
  (void)q;(void)k;(void)dims;(void)off;(void)global;(void)local;(void)count;(void)wait;(void)event;
  return getenv("NIMML_MOCK_RUN_FAIL")?-54:0;
}
I clFinish(H q) {(void)q; return 0;}
