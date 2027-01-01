/* Non-computing mock: inject failures into copy, attention and rotation. */
#define clCreateKernel baseCreateKernel
#define clEnqueueNDRangeKernel baseEnqueueNDRangeKernel
#include "opencl_mock.c"
#undef clCreateKernel
#undef clEnqueueNDRangeKernel
static int run_index,fail_run,fail_kernel;
void nml_decode_mock_fail(int run,int kernel) {
  run_index=0; fail_run=run; fail_kernel=kernel;
}
H clCreateKernel(H p,const char *name,I *err) {
  if(fail_kernel && (strcmp(name,"kv_copy_pair")==0 ||
      strcmp(name,"rope_values")==0 || strcmp(name,"attention_rows")==0 ||
      strcmp(name,"attention_fused_forward")==0)) {
    *err=-48; return NULL;
  }
  return baseCreateKernel(p,name,err);
}
I clEnqueueNDRangeKernel(H q,H k,U dims,const size_t *off,const size_t *global,
                         const size_t *local,U count,const H *wait,H *event) {
  if(++run_index==fail_run) return -54;
  return baseEnqueueNDRangeKernel(q,k,dims,off,global,local,count,wait,event);
}
