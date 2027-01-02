#ifndef NIMML_OPENCL_DECODE_H
#define NIMML_OPENCL_DECODE_H
#include "attention.h"
/* Private fixed-capacity KV storage. Only committed prefixes are readable.
 * Callers own the length and must publish it only after output validation. */
int nml_cl_kv_create(nml_cl_context *c,int batch,int heads,int capacity,int width,
    nml_cl_buffer **k,nml_cl_buffer **v,char *err,size_t cap);
int nml_cl_kv_step(nml_cl_buffer *q,nml_cl_buffer *new_k,nml_cl_buffer *new_v,
    nml_cl_buffer *keys,nml_cl_buffer *values,const nml_cl_attention_spec *s,
    int capacity,nml_cl_buffer **out,char *err,size_t cap);
int nml_cl_kv_snapshot(nml_cl_buffer *keys,nml_cl_buffer *values,int batch,int heads,
    int capacity,int width,int length,nml_cl_buffer **k,nml_cl_buffer **v,
    char *err,size_t cap);
/* x [B,H,T,D], table [positions,rotaryDim/2,2] (cos,sin).
 * Layout 0 adjacent, 1 split-half; inverse is the transpose VJP. */
int nml_cl_rope(nml_cl_buffer *x,nml_cl_buffer *table,int batch,int heads,
    int tokens,int width,int rotary_dim,int positions,int offset,int layout,
    int inverse,nml_cl_buffer **out,char *err,size_t cap);
/* Private decoder append: same staged suffix, optionally fused forward.
 * Length publication remains the caller's responsibility. */
int nml_cl_decoder_kv_step(nml_cl_buffer *q,nml_cl_buffer *new_k,nml_cl_buffer *new_v,
    nml_cl_buffer *keys,nml_cl_buffer *values,const nml_cl_attention_spec *s,
    int capacity,nml_cl_buffer **out,char *err,size_t cap);
/* Same transactional suffix copy as the private decoder step; CPU
 * prefill may retain a bounded private score row instead of recomputing. */
int nml_cl_decoder_prefill_kv_step(nml_cl_buffer *q,nml_cl_buffer *new_k,nml_cl_buffer *new_v,
    nml_cl_buffer *keys,nml_cl_buffer *values,const nml_cl_attention_spec *s,
    int capacity,nml_cl_buffer **out,char *err,size_t cap);
/* Vectorized bounded prefill with the same staged suffix contract. */
int nml_cl_decoder_prefill_kv_step4(nml_cl_buffer *q,nml_cl_buffer *new_k,nml_cl_buffer *new_v,
    nml_cl_buffer *keys,nml_cl_buffer *values,const nml_cl_attention_spec *s,
    int capacity,nml_cl_buffer **out,char *err,size_t cap);
#endif
