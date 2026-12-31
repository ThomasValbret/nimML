/* Non-computing decoder kernel construction fault injector. */
#define clCreateKernel baseCreateKernel
#include "opencl_mock.c"
#undef clCreateKernel
H clCreateKernel(H p,const char *name,I *err) {
  if(getenv("NIMML_MOCK_DECODER_CREATE_FAIL") && strncmp(name,"decoder_",8)==0) {
    *err=-48; return NULL;
  }
  return baseCreateKernel(p,name,err);
}
