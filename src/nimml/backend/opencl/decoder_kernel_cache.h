#ifndef NIMML_OPENCL_DECODER_KERNEL_CACHE_H
#define NIMML_OPENCL_DECODER_KERNEL_CACHE_H
#include "bridge.h"
/* Private fixed-name cache, independent of cl_mem reuse and profiling.
 * No compiled source or argument data is cached across contexts. */
#define NML_CL_DECODER_KERNEL_SLOTS 14
typedef struct nml_cl_decoder_kernel_stats {
  uint64_t enabled,blocked,entries,create_calls,creates,hits,
           creation_failures,release_calls,release_errors,counter_overflow;
} nml_cl_decoder_kernel_stats;
/* Internal CPU-context activation. Disabling releases all cached kernels;
 * a command-completion or cache-release failure blocks further reuse.
 * GPU contexts always keep scoped kernels. No commands enqueued. */
int nml_cl_decoder_kernel_cache_set(nml_cl_context *c,int enabled,char *err,size_t cap);
int nml_cl_decoder_kernel_cache_get(nml_cl_context *c,nml_cl_decoder_kernel_stats *out,
                                   char *err,size_t cap);
#endif
