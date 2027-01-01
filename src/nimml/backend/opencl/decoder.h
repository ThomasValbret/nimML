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
/* Small-row (1..7) decoder projections. Q/K are full-head split-half
 * rotated directly into [B,H,T,D]; V is packed without rotation.
 * All outputs are independently owned and unpublished until checked. */
int nml_cl_decoder_qkv(nml_cl_buffer *x,nml_cl_buffer *wq,nml_cl_buffer *wk,
    nml_cl_buffer *wv,nml_cl_buffer *rope,int batch,int tokens,int hq,int hkv,
    int width,int positions,int offset,nml_cl_buffer **q,nml_cl_buffer **k,
    nml_cl_buffer **v,char *err,size_t cap);
/* Ordered gate/up dot products followed by the same guarded SwiGLU. */
int nml_cl_decoder_gate_up(nml_cl_buffer *x,nml_cl_buffer *gate,nml_cl_buffer *up,
    int rows,int inner,int hidden,nml_cl_buffer **out,char *err,size_t cap);
/* Private decoder CPU-test prefill GEMM: 4x4 register blocks, same
 * ordered FMA and tile8 tail padding. No extra device storage.
 * Other geometries delegate to the existing native matmul. */
int nml_cl_decoder_prefill_matmul(nml_cl_buffer *a,nml_cl_buffer *b,
    int rows,int inner,int cols,nml_cl_buffer **out,char *err,size_t cap);
/* CPU-test small-row SIMD variants. Scalar fallback for unsupported
 * geometry. Same ordered per-coefficient FP32 FMA, no packed weights. */
int nml_cl_decoder_qkv4(nml_cl_buffer *x,nml_cl_buffer *wq,nml_cl_buffer *wk,
    nml_cl_buffer *wv,nml_cl_buffer *rope,int batch,int tokens,int hq,int hkv,
    int width,int positions,int offset,nml_cl_buffer **q,nml_cl_buffer **k,
    nml_cl_buffer **v,char *err,size_t cap);
int nml_cl_decoder_gate_up4(nml_cl_buffer *x,nml_cl_buffer *gate,nml_cl_buffer *up,
    int rows,int inner,int hidden,nml_cl_buffer **out,char *err,size_t cap);
int nml_cl_decoder_small_matmul4(nml_cl_buffer *a,nml_cl_buffer *b,
    int rows,int inner,int cols,nml_cl_buffer **out,char *err,size_t cap);
/* Private small-row decoder producer: skip + (a*b), ordered FP32 FMA
 * followed by a separate FP32 addition, never an in-place update.
 * Rows 1..7, positive inner/cols; caller validates output finitude. */
int nml_cl_decoder_residual(nml_cl_buffer *a,nml_cl_buffer *b,nml_cl_buffer *skip,
    int rows,int inner,int cols,nml_cl_buffer **out,char *err,size_t cap);
/* Private CPU decoder GEMM8: aligned 8x8 output blocks, ordered FP32
 * accumulation and historical tile8 padding. Noneligible shapes retain
 * the existing GEMM4 or public fallback. No extra tensor storage. */
int nml_cl_decoder_prefill_matmul8(nml_cl_buffer *a,nml_cl_buffer *b,
    int rows,int inner,int cols,nml_cl_buffer **out,char *err,size_t cap);
#endif
