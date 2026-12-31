#ifndef NIMML_OPENCL_PROFILING_H
#define NIMML_OPENCL_PROFILING_H
#include "bridge.h"

/* Cumulative counters since reset. Commands counts actual enqueue attempts;
 * bytes counts successfully completed host transfers, not allocation traffic.
 * Device time is END-START for completed events ONLY, never host wall time. */
typedef struct nml_cl_command_profile {
  uint64_t commands, completed, timed, timing_errors, device_ns, bytes;
} nml_cl_command_profile;
typedef struct nml_cl_profile {
  nml_cl_command_profile kernels, uploads, downloads;
  uint64_t allocations, frees, allocated_bytes, allocation_failures;
  uint64_t live_buffers, live_bytes, peak_bytes;
  uint64_t timer_resolution_ns, event_release_errors, counter_overflow;
} nml_cl_profile;

/* Separate opt-in factory: the historical nml_cl_open ABI stays unchanged. */
int nml_cl_open_profiled(const char *lib,int cpu_test,int index,size_t limit,
  nml_cl_context **out,nml_cl_info *info,char *err,size_t cap);
int nml_cl_profile_get(nml_cl_context *ctx,nml_cl_profile *out,char *err,size_t cap);
int nml_cl_profile_reset(nml_cl_context *ctx,char *err,size_t cap);
#endif
