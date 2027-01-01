#ifndef NIMML_OPENCL_NORMALIZATION_H
#define NIMML_OPENCL_NORMALIZATION_H
#include "bridge.h"
/* Private FP32 last-axis normalization. mode: 0 LayerNorm, 1 RMSNorm.
 * prepare writes normalized values and inverse row standard deviations.
 * All outputs are independently owned; failure leaves outputs NULL.
 * Numerical finitude is verified by the Nim wrapper, not this ABI. */
int nml_cl_norm_prepare(nml_cl_buffer *x,int rows,int width,int mode,float eps,
    nml_cl_buffer **z,nml_cl_buffer **inv,char *err,size_t cap);
int nml_cl_norm_affine(nml_cl_buffer *z,nml_cl_buffer *scale,nml_cl_buffer *bias,
    int rows,int width,int mode,nml_cl_buffer **out,char *err,size_t cap);
int nml_cl_norm_backward(nml_cl_buffer *z,nml_cl_buffer *inv,
    nml_cl_buffer *scale,nml_cl_buffer *upstream,int rows,int width,int mode,
    nml_cl_buffer **dx,nml_cl_buffer **ds,nml_cl_buffer **db,char *err,size_t cap);
/* Private decoder CPU small-row RMSNorm, forward only. Same preparation
 * and affine arithmetic, with explicit nonfinite guards on normalized
 * coefficients and inverse statistics before multiplying scale.
 * Rows 1..7, width 1..4096. One independent output; no scratch tensors.
 * Caller must finite-check the output before use. */
#define NML_CL_RMS_FUSED_WIDTH 4096
int nml_cl_decoder_rms_affine(nml_cl_buffer *x,nml_cl_buffer *scale,
    int rows,int width,float eps,nml_cl_buffer **out,char *err,size_t cap);
#endif
