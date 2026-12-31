#ifndef NIMML_OPENCL_POOLING_H
#define NIMML_OPENCL_POOLING_H
#include "bridge.h"
/* NCHW, floor output geometry, no padding/dilation. mode 0=max, 1=mean.
 * Backward recomputes maxima from the unchanged forward input; ties select
 * the first row-major position. Fresh output, no input mutation. */
typedef struct nml_cl_pool2d_spec {
  int n,c,h,w,kh,kw,sh,sw,mode;
} nml_cl_pool2d_spec;
int nml_cl_pool2d(nml_cl_buffer*,nml_cl_buffer*,const nml_cl_pool2d_spec*,int,
                  nml_cl_buffer**,char*,size_t);
#endif
