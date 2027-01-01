#ifndef NIMML_OPENCL_FINITE_GROUP_H
#define NIMML_OPENCL_FINITE_GROUP_H
#include "bridge.h"
/* a,b required; d optional. All must share the same live context.
 * Output is a fresh array of max(ceil(count/256)) FP32 zero/one flags.
 * Empty operands have no device reads. On failure *out is NULL. */
int nml_cl_finite_group(nml_cl_buffer *a,nml_cl_buffer *b,nml_cl_buffer *d,
                        nml_cl_buffer **out,char *err,size_t cap);
/* Private decoder small-group check: one owned FP32 zero/one flag.
 * a required; b and d optional, d requires b. Total <= 4096 coefficients.
 * Same live context; all-empty is supported without input reads.
 * No reduction scratch; caller downloads the flag synchronously. */
#define NML_CL_DIRECT_FINITE_LIMIT 4096
int nml_cl_finite_direct(nml_cl_buffer *a,nml_cl_buffer *b,nml_cl_buffer *d,
                         nml_cl_buffer **out,char *err,size_t cap);
#endif
