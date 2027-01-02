/* Included once by bridge.c. Every acquire/bind/execute/done sequence
 * holds the context queue lock. Each call rebinds ALL kernel arguments.
 * clSetKernelArg does not retain cl_mem objects; no buffer ownership is
 * stored here. Commands remain synchronous. No public kernel cache API. */
static const char *const decoder_kernel_names[]={
  "decoder_head_layout","decoder_swiglu","decoder_embedding","decoder_greedy_last",
  "decoder_fused_qkv","decoder_fused_qkv4","decoder_fused_gate","decoder_fused_gate4",
  "decoder_prefill_gemm4","decoder_small_gemm4","decoder_residual_projection",
  "decoder_rms_affine","attention_fused_forward","kv_copy_pair","attention_prefill_scores","decoder_prefill_gemm8","attention_prefill_scores4"
};
_Static_assert(sizeof(decoder_kernel_names)/sizeof(decoder_kernel_names[0])==
               NML_CL_DECODER_KERNEL_SLOTS,"decoder cache slot count");
static void decoder_cache_add(nml_cl_context *c,uint64_t *field) {
  if (*field==UINT64_MAX) c->decoder_stats.counter_overflow=1;
  else ++*field;
}
static I decoder_cache_drop(nml_cl_context *c,size_t slot) {
  H k=c->decoder_kernels[slot];
  if (!k) return 0;
  /* Clear before release. Never retry a handle whose release failed. */
  c->decoder_kernels[slot]=NULL;
  --c->decoder_stats.entries;
  decoder_cache_add(c,&c->decoder_stats.release_calls);
  I rc=c->api.release_kernel(k);
  if (rc) {
    decoder_cache_add(c,&c->decoder_stats.release_errors);
    c->decoder_stats.blocked=1;
  }
  return rc;
}
static I decoder_cache_clear(nml_cl_context *c) {
  I first=0;
  for (size_t i=0;i<NML_CL_DECODER_KERNEL_SLOTS;++i) {
    I rc=decoder_cache_drop(c,i);
    if (!first && rc) first=rc;
  }
  return first;
}
static H decoder_kernel_get(nml_cl_context *c,const char *name,int *status,
                            char *err,size_t cap) {
  if (c->decoder_stats.enabled && c->cache_stats.blocked) {
    /* Completion of an earlier command is uncertain. Keep scoped
     * kernel behavior but never reuse a previously bound handle. */
    c->decoder_stats.blocked=1;
    /* Other slots may be borrowed by an enclosing KV operation. Retain
     * those handles until their own done() or explicit context cleanup.
     * Never clear the whole registry during an acquire/done sequence. */
  }
  size_t slot=NML_CL_DECODER_KERNEL_SLOTS;
  if (c->decoder_stats.enabled && !c->decoder_stats.blocked) {
    for (size_t i=0;i<NML_CL_DECODER_KERNEL_SLOTS;++i)
      if (!strcmp(name,decoder_kernel_names[i])) { slot=i; break; }
  }
  if (slot<NML_CL_DECODER_KERNEL_SLOTS && c->decoder_kernels[slot]) {
    decoder_cache_add(c,&c->decoder_stats.hits);
    return c->decoder_kernels[slot];
  }
  I rc=0;
  if (slot<NML_CL_DECODER_KERNEL_SLOTS)
    decoder_cache_add(c,&c->decoder_stats.create_calls);
  H k=c->api.kernel(c->program,name,&rc);
  if (rc || !k) {
    if (slot<NML_CL_DECODER_KERNEL_SLOTS)
      decoder_cache_add(c,&c->decoder_stats.creation_failures);
    if (k) {
      /* Defensive: ICD supplied a handle together with an error. */
      I dropped=c->api.release_kernel(k);
      if (slot<NML_CL_DECODER_KERNEL_SLOTS) {
        decoder_cache_add(c,&c->decoder_stats.release_calls);
        if (dropped) {
          decoder_cache_add(c,&c->decoder_stats.release_errors);
          c->decoder_stats.blocked=1;
        }
      }
    }
    *status=native(rc?rc:-48,"clCreateKernel(decoder)",err,cap);
    return NULL;
  }
  if (slot<NML_CL_DECODER_KERNEL_SLOTS) {
    c->decoder_kernels[slot]=k;
    ++c->decoder_stats.entries;
    decoder_cache_add(c,&c->decoder_stats.creates);
  }
  return k;
}
static void decoder_kernel_done(nml_cl_context *c,H k,int status) {
  if (!k) return;
  for (size_t i=0;i<NML_CL_DECODER_KERNEL_SLOTS;++i) if (c->decoder_kernels[i]==k) {
    if (!status && !c->cache_stats.blocked && !c->decoder_stats.blocked) return;
    /* A partially rebound or unsuccessfully executed kernel is discarded.
     * Preserve the original operation error; never retry the command. */
    (void)decoder_cache_drop(c,i);
    if (c->cache_stats.blocked) c->decoder_stats.blocked=1;
    return;
  }
  /* Scoped path retains the established release behavior. */
  c->api.release_kernel(k);
}
