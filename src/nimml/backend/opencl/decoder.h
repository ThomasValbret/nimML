#ifndef NIMML_OPENCL_DECODER_H
#define NIMML_OPENCL_DECODER_H
#include "bridge.h"
/* Private decoder operations: compact [B,T,H,D] <-> [B,H,T,D].
 * The Nim facade owns shape metadata. All outputs are independently owned. */
int nml_cl_head_layout(nml_cl_buffer *x,int batch,int tokens,int heads,int width,
    int unpack,nml_cl_buffer **out,char *err,size_t cap);
int nml_cl_swiglu(nml_cl_buffer *gate,nml_cl_buffer *up,
    nml_cl_buffer **out,char *err,size_t cap);
/* Tokens are FP32 exact integer IDs, 0 <= id < vocab <= 2^24.
 * Invalid IDs produce a NaN row, verified by the Nim wrapper. */
int nml_cl_embedding(nml_cl_buffer *ids,nml_cl_buffer *weight,int vocab,int width,
    nml_cl_buffer **out,char *err,size_t cap);
/* Select smallest argmax in each final-token row, [B,T,V] -> [B,1]. */
int nml_cl_greedy_last(nml_cl_buffer *x,int batch,int tokens,int vocab,
    nml_cl_buffer **out,char *err,size_t cap);
#endif
