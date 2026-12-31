/* NON-COMPUTING cache fault injector. Actual cl_mem counts, no math. */
#define _POSIX_C_SOURCE 200809L
#define clCreateBuffer base_create_buffer
#define clReleaseMemObject base_release_buffer
#include "opencl_profile_mock.c"
#undef clCreateBuffer
#undef clReleaseMemObject
static int creates,releases;
int nml_mock_create_calls(void) { return creates; }
int nml_mock_release_calls(void) { return releases; }
H clCreateBuffer(H c,UL flags,size_t bytes,void *src,I *err) {
  ++creates;
  if (getenv("NIMML_CACHE_CREATE_ONCE")) {
    unsetenv("NIMML_CACHE_CREATE_ONCE");
    *err=-4; return NULL;
  }
  return base_create_buffer(c,flags,bytes,src,err);
}
I clReleaseMemObject(H h) {
  ++releases;
  I rc=base_release_buffer(h);
  /* Report a driver error, but free the simulated object under ASan. */
  return getenv("NIMML_CACHE_RELEASE_FAIL")?-38:rc;
}
