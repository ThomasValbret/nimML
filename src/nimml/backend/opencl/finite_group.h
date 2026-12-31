#ifndef NIMML_OPENCL_FINITE_GROUP_H
#define NIMML_OPENCL_FINITE_GROUP_H
#include "bridge.h"
/* a,b required; d optional. All must share the same live context.
 * Output is a fresh array of max(ceil(count/256)) FP32 zero/one flags.
 * Empty operands have no device reads. On failure *out is NULL. */
int nml_cl_finite_group(nml_cl_buffer *a,nml_cl_buffer *b,nml_cl_buffer *d,
                        nml_cl_buffer **out,char *err,size_t cap);
#endif
