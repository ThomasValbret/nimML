/* NON-COMPUTING fault injector. No numerical evidence. */
#define clCreateKernel base_clCreateKernel
#include "opencl_mock.c"
#undef clCreateKernel
H clCreateKernel(H p,const char *name,I *err) {
  if (getenv("NIMML_MOCK_FINITE_CREATE_FAIL") &&
      (strcmp(name,"finite_group_partials")==0 || strcmp(name,"finite_direct")==0)) {
    *err=-48; return NULL;
  }
  return base_clCreateKernel(p,name,err);
}
