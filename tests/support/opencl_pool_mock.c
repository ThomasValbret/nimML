/* NON-COMPUTING fault injector. No numerical/GPU evidence. */
#define clCreateKernel base_clCreateKernel
#include "opencl_mock.c"
#undef clCreateKernel
H clCreateKernel(H p,const char *name,I *err) {
  if(getenv("NIMML_MOCK_POOL_CREATE_FAIL") && strcmp(name,"pool2d_values")==0) {
    *err=-48; return NULL;
  }
  return base_clCreateKernel(p,name,err);
}
