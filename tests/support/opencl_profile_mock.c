/* NON-COMPUTING event/ownership test double. No timing or GPU evidence. */
#define clGetDeviceInfo base_device_info
#define clCreateCommandQueue base_queue
#define clEnqueueWriteBuffer base_write
#define clEnqueueReadBuffer base_read
#define clEnqueueNDRangeKernel base_run
#define clFinish base_finish
#include "opencl_mock.c"
#undef clGetDeviceInfo
#undef clCreateCommandQueue
#undef clEnqueueWriteBuffer
#undef clEnqueueReadBuffer
#undef clEnqueueNDRangeKernel
#undef clFinish
static int events,queries,kernel_complete;
static UL queue_flags;
int nml_mock_events(void) { return events; }
int nml_mock_queries(void) { return queries; }
int nml_mock_queue_flags(void) { return (int)queue_flags; }
I clGetDeviceInfo(H d,U key,size_t size,void *out,size_t *actual) {
  if (key==0x1025) {
    size_t resolution=1;
    if (getenv("NIMML_PROFILE_TIMER_FAIL")) return -30;
    return copy(&resolution,sizeof(resolution),size,out,actual);
  }
  return base_device_info(d,key,size,out,actual);
}
H clCreateCommandQueue(H c,H d,UL flags,I *err) {
  queue_flags=flags;
  if (getenv("NIMML_PROFILE_QUEUE_FAIL")) { *err=-35; return NULL; }
  return base_queue(c,d,flags,err);
}
static I event_result(I rc,H *out,int kind) {
  if (out) {
    *out=NULL;
    if (!getenv("NIMML_PROFILE_NO_EVENT") &&
        (!rc || getenv("NIMML_PROFILE_ERROR_EVENT"))) {
      I err=0;
      Object *e=object(&err);
      if (!e) return err;
      e->bytes=(size_t)kind; *out=e; ++events;
    }
  }
  return rc;
}
I clEnqueueWriteBuffer(H q,H h,U blocking,size_t offset,size_t bytes,const void *src,
                       U count,const H *wait,H *event) {
  return event_result(base_write(q,h,blocking,offset,bytes,src,count,wait,NULL),event,1);
}
I clEnqueueReadBuffer(H q,H h,U blocking,size_t offset,size_t bytes,void *dst,
                      U count,const H *wait,H *event) {
  I rc=getenv("NIMML_PROFILE_READ_FAIL") ? -30 :
    base_read(q,h,blocking,offset,bytes,dst,count,wait,NULL);
  return event_result(rc,event,2);
}
I clEnqueueNDRangeKernel(H q,H k,U dims,const size_t *off,const size_t *global,
                         const size_t *local,U count,const H *wait,H *event) {
  kernel_complete=0;
  return event_result(base_run(q,k,dims,off,global,local,count,wait,NULL),event,3);
}
I clFinish(H q) {
  if (getenv("NIMML_PROFILE_FINISH_FAIL")) return -5;
  kernel_complete=1;
  return base_finish(q);
}
I clGetEventProfilingInfo(H h,U key,size_t size,void *out,size_t *actual) {
  ++queries;
  Object *e=h;
  if (!e || getenv("NIMML_PROFILE_QUERY_FAIL") || (e->bytes==3 && !kernel_complete)) return -7;
  if (key!=0x1282 && key!=0x1283) return -30;
  UL value=100;
  if (key==0x1283) value+=(e->bytes==1?11:e->bytes==2?13:7);
  if (getenv("NIMML_PROFILE_ORDER")) value=(key==0x1282?110:100);
  if (getenv("NIMML_PROFILE_HUGE")) value=(key==0x1282?0:UINT64_MAX);
  I rc=copy(&value,sizeof(value),size,out,actual);
  if (actual && getenv("NIMML_PROFILE_SHORT")) *actual=1;
  return rc;
}
I clReleaseEvent(H h) {
  if (!h) return -58;
  --events;
  release(h);
  /* Error-reporting injection frees the test object; no fake driver leak. */
  return getenv("NIMML_PROFILE_RELEASE_FAIL") ? -58 : 0;
}
