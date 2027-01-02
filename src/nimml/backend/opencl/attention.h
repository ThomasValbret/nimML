#ifndef NIMML_OPENCL_ATTENTION_H
#define NIMML_OPENCL_ATTENTION_H
#include "bridge.h"
/* Private FP32 attention ABI. Q [B,Hq,Tq,D], K/V [B,Hkv,Tk,D].
 * Causal: key position <= query_offset + query index.
 * All outputs independently owned; no Tq*Tk allocation. */
typedef struct nml_cl_attention_spec {
  int batch,query_heads,kv_heads,queries,keys,width,causal,query_offset;
  float scale; /* 1/sqrt(width), computed as host scalar metadata */
} nml_cl_attention_spec;
int nml_cl_attention(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    const nml_cl_attention_spec *s,nml_cl_buffer **out,char *err,size_t cap);
int nml_cl_attention_backward(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    nml_cl_buffer *g,const nml_cl_attention_spec *s,
    nml_cl_buffer **dq,nml_cl_buffer **dk,nml_cl_buffer **dv,char *err,size_t cap);
/* Private decoder forward: fuse softmax statistics and accumulation for
 * 1..7 flattened B*Tq rows. Larger and empty geometry keeps original path.
 * No global stats allocation; same score, sum and FMA order.
 * Caller checks all operands and output finitude before publication. */
int nml_cl_decoder_attention(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    const nml_cl_attention_spec *s,nml_cl_buffer **out,char *err,size_t cap);
/* Private CPU decoder forward: bounded row-private score reuse for
 * B*Tq>=8, 8<=Tk<=512 and width<=256. Otherwise the historical decoder
 * dispatch remains. No globally allocated scores or statistics. */
#define NML_CL_PREFILL_SCORE_LIMIT 512
#define NML_CL_PREFILL_WIDTH_LIMIT 256
int nml_cl_decoder_prefill_attention(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    const nml_cl_attention_spec *s,nml_cl_buffer **out,char *err,size_t cap);
/* Private CPU decoder: four independent visible key scores per vector,
 * scaled query reused, ordered value accumulation. Same bounded
 * prefill geometry as mode 2, width >=8 for vector dispatch.
 * Other geometries retain the preceding decoder paths. */
int nml_cl_decoder_prefill_attention4(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    const nml_cl_attention_spec *s,nml_cl_buffer **out,char *err,size_t cap);
#endif
