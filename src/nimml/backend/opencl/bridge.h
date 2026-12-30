#ifndef NIMML_OPENCL_BRIDGE_H
#define NIMML_OPENCL_BRIDGE_H
#include <stddef.h>
#include <stdint.h>
/* Private synchronous Linux ABI. OpenCL SDK headers are not required. */
typedef struct nml_cl_context nml_cl_context;
typedef struct nml_cl_buffer nml_cl_buffer;
typedef struct nml_cl_info {
  char name[256], vendor[256], platform[256], version[256];
  uint64_t global_bytes, max_alloc_bytes;
  int is_gpu;
} nml_cl_info;
enum { NML_CL_OK=0, NML_CL_UNAVAILABLE=1, NML_CL_INVALID=2,
       NML_CL_MEMORY=3, NML_CL_RUNTIME=4 };
/* cpu_test=1 explicitly selects a CPU OpenCL device; never a GPU fallback. */
int nml_cl_probe(const char*, int, int, nml_cl_info*, int*, char*, size_t);
int nml_cl_open(const char*, int, int, size_t, nml_cl_context**, nml_cl_info*, char*, size_t);
int nml_cl_close(nml_cl_context*, char*, size_t);
void nml_cl_release(nml_cl_context*);
int nml_cl_sync(nml_cl_context*, char*, size_t);
size_t nml_cl_used(nml_cl_context*);
int nml_cl_upload(nml_cl_context*, const float*, size_t, nml_cl_buffer**, char*, size_t);
int nml_cl_download(nml_cl_buffer*, float*, size_t, char*, size_t);
void nml_cl_buffer_release(nml_cl_buffer*);
/* op 0:add, 1:mul, 2:relu. Output always owns a fresh device allocation. */
int nml_cl_elementwise(nml_cl_buffer*, nml_cl_buffer*, int, nml_cl_buffer**, char*, size_t);
int nml_cl_matmul(nml_cl_buffer*, nml_cl_buffer*, int, int, int, nml_cl_buffer**, char*, size_t);
/* In-place bias on an internal fresh matrix, not exposed by the Nim API. */
int nml_cl_bias(nml_cl_buffer*, nml_cl_buffer*, int, int, char*, size_t);
/* Pure training operations; on failure *out is NULL, all inputs unchanged.
 * op: 0 transpose, 1 row sum, 2 ReLU VJP, 3 mean MSE VJP,
 *     4 SGD candidate, 5 mean squared-error partials, 6 nonfinite partials,
 *     7 element-preserving device copy (shape metadata belongs to Nim).
 * rows/cols used only by 0/1; partial blocks contain at most 256 elements. */
int nml_cl_train(nml_cl_buffer*, nml_cl_buffer*, int, int, int, float,
                 nml_cl_buffer**, char*, size_t);
#endif
