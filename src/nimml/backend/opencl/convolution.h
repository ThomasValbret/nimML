#ifndef NIMML_OPENCL_CONVOLUTION_H
#define NIMML_OPENCL_CONVOLUTION_H
#include "bridge.h"
/* NCHW cross-correlation, OIHW grouped weights, symmetric zero padding.
 * This private ABI repeats all geometry/context checks before allocation.
 * All outputs own fresh buffers; backward returns all three or none. */
typedef struct nml_cl_conv2d_spec {
  int32_t n, ci, h, w, co, kh, kw;
  int32_t sh, sw, ph, pw, dh, dw, groups;
} nml_cl_conv2d_spec;
int nml_cl_conv2d(nml_cl_buffer*, nml_cl_buffer*, nml_cl_buffer*,
                  const nml_cl_conv2d_spec*, nml_cl_buffer**, char*, size_t);
int nml_cl_conv2d_backward(nml_cl_buffer*, nml_cl_buffer*, nml_cl_buffer*,
                           const nml_cl_conv2d_spec*, nml_cl_buffer**,
                           nml_cl_buffer**, nml_cl_buffer**, char*, size_t);
#endif
