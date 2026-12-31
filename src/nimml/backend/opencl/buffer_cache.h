#ifndef NIMML_OPENCL_BUFFER_CACHE_H
#define NIMML_OPENCL_BUFFER_CACHE_H
#include "bridge.h"

/* Lifetime counters and instantaneous tracked payload, independent of
 * event profiling. Release calls include failures. A driver release error
 * blocks reuse and invalidates exact physical accounting. */
typedef struct nml_cl_cache_stats {
  uint64_t limit_bytes, cached_bytes, cached_buffers, live_bytes, reserved_bytes;
  uint64_t peak_reserved_bytes;
  uint64_t create_calls, native_creates, release_calls, reuses, evictions;
  uint64_t release_errors, counter_overflow, blocked;
} nml_cl_cache_stats;

/* Disabled by default. Zero disables and trims; nonzero sets idle byte cap.
 * A fixed bound of 128 idle entries also applies. The context memory budget
 * covers live plus idle; idle buffers are evicted on pressure. */
int nml_cl_cache_set_limit(nml_cl_context *c,size_t bytes,char *err,size_t cap);
int nml_cl_cache_trim(nml_cl_context *c,char *err,size_t cap);
int nml_cl_cache_get(nml_cl_context *c,nml_cl_cache_stats *out,char *err,size_t cap);
#endif
