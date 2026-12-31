# Resident rotary embeddings and fixed-capacity KV cache — lot 104

Optional Linux OpenCL FP32 primitives for projected tensors in head-major
layout [B,H,T,D]. Classic RoPE only, adjacent pairs (GPT-J / historical
NimML) or split-half pairs (Llama / NeoX), with even rotaryDim <= D.
Features beyond rotaryDim are copied unchanged. A private FP32 sin/cos
table is calculated once in host FP64; maxPositions and maxTableBytes
(default 64 MiB) bound it. Position offset is explicit. No per-token
table upload, device FP64 requirement, NTK/YaRN or other scaling variants.
The backward applies the transpose of the stored rotation to upstream
gradients; the table is constant. Outputs are owned and all input/output
values are finite-checked.

```nim
import nimml
import nimml/gpu

let ctx = newOpenClContext()
let r = newOpenClRope(ctx, 32, 256, layout=oclRopeRotateHalf)
let cache = newOpenClKvCache(ctx, 1, 2, 256, 32)
# One chunk of already projected tokens (prefill or incremental decode).
let q = toDevice(ctx, ones([1, 4, 3, 32]))
let k = toDevice(ctx, ones([1, 2, 3, 32]))
let v = toDevice(ctx, ones([1, 2, 3, 32]))
let rq = rotaryEmbedding(q, r, kvLength(cache))
let rk = rotaryEmbedding(k, r, kvLength(cache))
let y = appendAndAttend(cache, rq, rk, v)
echo kvLength(cache) # 3
close(y); close(rq); close(rk)
close(q); close(k); close(v)
close(cache); close(r); close(ctx)
```

## Inference cache contract

The cache exclusively owns two fixed-capacity buffers [B,Hkv,capacity,D].
There is no capacity-sized CPU tensor or zero upload. Only the committed
prefix is initialized, readable, or exposed. A chunk must be nonempty,
with matching B,D,T, K/V Hkv, divisible Q heads, same context, and fit in
remaining capacity. Supply the same sequence of projected Q/K/V with
RoPE applied to Q/K if desired (not V). The API does not bind or verify
the RoPE table or model weights; caller owns consistency.

appendAndAttend copies new K/V into the suffix and runs the existing
stable causal attention with explicit offset and physical head stride
capacity (ordinary attention uses Tk). Each query sees exactly the
committed prefix plus its preceding/current positions within the chunk.
No prefix materialization, host roundtrip, growing copy or reallocation.
The returned output is independent. The private length is committed only
after successful output validation, so recoverable failures leave the
old prefix and length intact; the inaccessible suffix may contain
partial writes and is overwritten on retry. No guarantee of recovery
from a broken OpenCL driver. Caller must exclusively access a cache
(including reset/close); the existing context mutex serializes commands,
not concurrent modifications of a high-level session.

kvCacheSnapshot copies only the committed prefix into two independent,
compact device tensors, not aliasing live cache storage. Explicit toCpu
is needed for host access. resetKvCache changes length to zero without
allocation or clearing storage; no secure erasure. Close releases both
buffers. Memory limit includes the capacity payload and temporary
buffers as usual. Fixed capacity, no eviction, rolling window, paging,
cross-layer transaction, serialized checkpoint, or training backward
through the cache. Existing attention backward remains unchanged.

## Qualification

The native non-computing mock checks capacity allocation failure at
either output, scratch allocation failure before writes, copy and both
attention command failure points, snapshot and RoPE failures, geometry,
context and close, under ASan/UBSan with leak detection. Actual OpenCL
release/checked tests compare RoPE and its transpose with independent
FP64 references and verify the dot-product adjoint, partial rotary
dimensions, adjacent/half layouts, positions including 65530, empty
leading axes and noncontiguous host views. Chunked and full causal
attention use identical rotated inputs and must match bitwise for
MHA/GQA/MQA, B>1 and multiple KV heads, prefill, token and mixed chunks,
with both buffer-cache settings. Snapshot independence, reset, invalid
inputs, numerical failure after suffix write and memory failure/retry
are verified. Profiling asserts seven kernels and two scalar downloads
(8 bytes) per nonempty append/attend, zero uploads, six logical temporary
allocations, and constant allocated bytes for single-token steps of
unchanged geometry irrespective of prefix length. No GPU speed claim;
PoCL CPU is not physical hardware qualification.
