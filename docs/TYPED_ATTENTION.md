# Lot 52 — Typed scaled dot-product attention and paged KV cache

For the subsequent SIMD implementation and current CPU dispatch, see [Lot 54](ORDERED_ATTENTION.md).

## Contract

`import nimml` (or `nimml/ops/typed_attention`) exposes the additive, CPU
FP32/FP64 operation. Q is [B,H,Q,Dk], K [B,G,K,Dk], V [B,G,K,Dv].
H must be divisible by G; contiguous groups of H/G query heads share each KV
head (MHA, GQA and MQA). Positive dimensions, equal scalar types, finite
coefficients and valid CPU tensors are required. The result is [B,H,Q,Dv].
Strided and offset views are accepted, including a non-unit feature stride.

```nim
let cfg = typedAttentionConfig(causal=true)
let y = typedAttention(q,k,v,cfg) # tracked if any of q,k,v requiresGrad
let fw = typedAttentionForward(q.detach,k.detach,v.detach,cfg)
let grads = typedAttentionBackward(fw.cache,dy.detach)
let cache = newTypedKvCache(1,2,64,64,2048,float32,pageSize=16)
cache.appendKv(kChunk,vChunk)
let decoded = typedAttentionCached(qChunk,cache)
```

Default scale is 1/sqrt(Dk); explicit scale must be positive, finite and
representable in the selected dtype. Causal queryStart=-1 aligns query rows
to the suffix of K, queryStart>=0 chooses explicit positions. A positive
window includes the current query position and at most window-1 earlier keys.
Noncausal attention sees every key, without a window. No arbitrary masks,
dropout, rotary embeddings, attention projections or full Transformer
integration in this lot. Existing FP32 attention and session APIs are unchanged.
FP16/BF16 are not silently promoted; explicit casting is required.

## CPU and memory

- Fused score/online-softmax/value pass; fixed 64-score scratch per worker,
  no Q×K score/probability tensor. Compensated dot products, stable max
  subtraction, normalized output accumulation. Numerical overflow or
  nonfinite inputs fail explicitly rather than returning NaNs. Some extreme
  intermediate products outside the dtype's range may still be rejected.
- Unit-stride pointer loops and direct memcpy of feature rows on cache append;
  fallback for strided data. This is native Nim/C, not an ISA-specific new
  kernel. No speedup claim over the legacy system without a benchmark.
- Inference allocates one output tensor (plus ordinary row flags/metadata).
  Training retains owned immutable copies of Q/K/V/output and two statistics
  per query row; backward recomputes probabilities. It does not retain
  quadratic attention matrices. Parallel forward owns disjoint rows; backward
  owns disjoint (batch, KV head) groups and uses no atomic gradient addition.
- KV storage is allocated lazily in pairs of fixed token pages. The logical
  budget covers rounded-up capacity in bytes, excluding metadata, alignment and
  output tensors; execution-context limits also enforce actual storage
  allocation overhead. Every append validates capacity, geometry and values
  before allocating needed pages, and publishes length only after both K and V
  are stored. No payload reallocation on extension, and no new page metadata
  for appends inside the existing tail. A new page may copy metadata, never
  prior payload. Truncation releases whole unused pages; retained tail slots
  are invisible until overwritten. Access is synchronous and exclusive:
  callers must serialize append/truncate/read on a shared mutable cache.
- Direct paged inference reads K/V in place, not via a materialized history.
  All calculations stay in the selected FP32/FP64 dtype. Dense and page
  boundaries change the summation order; compare within tolerance rather
  than require bit equality across page sizes.

## Verification

Run `bash tools/run_typed_attention.sh release` (also bounds, scalar,
sanitize, fma). The independent Decimal85 fixture uses seven dense reference
cases: MHA, causal GQA suffix, bounded causal window, explicit query
offset, single-key MQA, saturated logits and a 67-key tile boundary.
It verifies output and Q/K/V VJP, contiguous/strided/offset layouts,
autograd snapshots after mutation, cached inference with page sizes 1/3/full,
capacity and nonfinite rejection, memory-limit rollback after a partial
page allocation, truncation/reappend, allocation counts, and deterministic
one/four-thread results. The reference workflow compares actual Nim and
CPU PyTorch SDPA math backend outputs/gradients against the same immutable
Decimal fixture and uploads per-quantity max/mean absolute errors.

Numerical comparisons use a mixed absolute/relative tolerance (FP32 4e-5,
FP64 1e-11); no claim of general superiority over PyTorch, or of FP16/BF16
training support. Future lots: connect typed attention to typed Transformer
blocks and generation sessions, then specialize native kernels per ISA
and profile throughput, peak memory and accuracy before adaptive dispatch.
