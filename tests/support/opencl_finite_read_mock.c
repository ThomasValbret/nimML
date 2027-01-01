/* Non-computing queue/event test double. The flag is a sentinel written
 * only when a mock command completes; this is NOT numerical evidence. */
#define clGetDeviceInfo base_device_info
#define clSetKernelArg base_arg
#define clEnqueueNDRangeKernel base_run
#define clEnqueueReadBuffer base_read
#define clFinish base_finish
#include "opencl_mock.c"
#undef clGetDeviceInfo
#undef clSetKernelArg
#undef clEnqueueNDRangeKernel
#undef clEnqueueReadBuffer
#undef clFinish

static int runs,reads,finishes,dependencies,events;
static H pending_event,pending_flag,flag_arg;
static int pending;
int nml_mock_runs(void) { return runs; }
int nml_mock_reads(void) { return reads; }
int nml_mock_finishes(void) { return finishes; }
int nml_mock_dependencies(void) { return dependencies; }
int nml_mock_events(void) { return events; }

I clGetDeviceInfo(H d,U key,size_t size,void *out,size_t *actual) {
  if(key==0x1025) {
    size_t timer=1;
    return copy(&timer,sizeof(timer),size,out,actual);
  }
  return base_device_info(d,key,size,out,actual);
}
I clSetKernelArg(H k,U index,size_t bytes,const void *value) {
  I rc=base_arg(k,index,bytes,value);
  if(!rc && index==6 && bytes==sizeof(H)) memcpy(&flag_arg,value,sizeof(H));
  return rc;
}
static I make_event(H *out,size_t kind) {
  if(!out) return 0;
  *out=NULL;
  I rc=0; Object *e=object(&rc);
  if(e) { e->bytes=kind; *out=e; ++events; }
  return rc;
}
static void complete_pending(void) {
  if(pending) {
    Object *b=pending_flag;
    if(b && b->bytes==sizeof(float)) {
      float f=getenv("NIMML_FINREAD_BAD_FLAG")?1.0f:0.0f;
      memcpy(b->data,&f,sizeof(f));
    }
  }
  pending=0; pending_flag=NULL; pending_event=NULL;
}
I clEnqueueNDRangeKernel(H q,H k,U dims,const size_t *off,const size_t *global,
                         const size_t *local,U count,const H *wait,H *event) {
  ++runs;
  if(event) *event=NULL;
  I rc=base_run(q,k,dims,off,global,local,count,wait,NULL);
  if(rc) {
    if(getenv("NIMML_FINREAD_ERROR_EVENT")) (void)make_event(event,3);
    return rc;
  }
  if(pending) return -59;
  if(!getenv("NIMML_FINREAD_NO_EVENT")) {
    rc=make_event(event,3);
    if(rc) return rc;
  }
  pending=1; pending_flag=flag_arg; pending_event=event?*event:NULL;
  return 0;
}
I clEnqueueReadBuffer(H q,H h,U blocking,size_t offset,size_t bytes,void *dst,
                      U count,const H *wait,H *event) {
  ++reads;
  if(event) *event=NULL;
  if(count) {
    ++dependencies;
    if(count!=1 || !wait || !*wait || *wait!=pending_event || !pending || !blocking)
      return -57;
  }
  if(getenv("NIMML_FINREAD_READ_FAIL") ||
      (count && getenv("NIMML_FINREAD_DEPENDENCY_FAIL"))) {
    if(getenv("NIMML_FINREAD_ERROR_EVENT")) (void)make_event(event,2);
    return getenv("NIMML_FINREAD_DEPENDENCY_FAIL")?-14:-30;
  }
  if(pending && (!blocking || count!=1)) return -57;
  complete_pending();
  I rc=base_read(q,h,blocking,offset,bytes,dst,0,NULL,NULL);
  if(!rc) rc=make_event(event,2);
  return rc;
}
I clFinish(H q) {
  ++finishes;
  if(getenv("NIMML_FINREAD_FINISH_FAIL")) {
    /* Broken driver simulation: no future computation, error reported. */
    pending=0; pending_flag=NULL; pending_event=NULL;
    return -5;
  }
  complete_pending();
  return base_finish(q);
}
I clGetEventProfilingInfo(H h,U key,size_t size,void *out,size_t *actual) {
  Object *e=h;
  if(!e || h==pending_event || getenv("NIMML_FINREAD_QUERY_FAIL")) return -7;
  if(key!=0x1282 && key!=0x1283) return -30;
  UL t=100+(key==0x1283?(e->bytes==3?7:13):0);
  return copy(&t,sizeof(t),size,out,actual);
}
I clReleaseEvent(H h) {
  if(!h) return -58;
  --events; release(h);
  /* The test double releases storage even on injected error. */
  return getenv("NIMML_FINREAD_RELEASE_FAIL")?-58:0;
}
