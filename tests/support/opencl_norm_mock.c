/* Non-computing fault injector for the normalization ABI. */
#define clCreateKernel baseCreateKernel
#define clEnqueueNDRangeKernel baseEnqueueNDRangeKernel
#include "opencl_mock.c"
#undef clCreateKernel
#undef clEnqueueNDRangeKernel
static int run_index,kernel_index,fail_run,fail_kernel;
void nml_norm_mock_fail(int run,int kernel) {
  run_index=0; kernel_index=0; fail_run=run; fail_kernel=kernel;
}
H clCreateKernel(H p,const char *name,I *err) {
  if((strncmp(name,"norm_",5)==0 || strcmp(name,"decoder_rms_affine")==0) &&
      ++kernel_index==fail_kernel) {
    *err=-48; return NULL;
  }
  return baseCreateKernel(p,name,err);
}
I clEnqueueNDRangeKernel(H q,H k,U dims,const size_t *off,const size_t *global,
                         const size_t *local,U count,const H *wait,H *event) {
  if(++run_index==fail_run) return -54;
  return baseEnqueueNDRangeKernel(q,k,dims,off,global,local,count,wait,event);
}
