# Resident causal decoder — lot 105

Optional Linux OpenCL FP32 inference for a bias-free Llama-like architecture:
token embedding, one or more pre-RMSNorm causal MHA/GQA/MQA blocks with
classic full-head split-half RoPE, residuals, SwiGLU feed-forward,
final RMSNorm and untied vocabulary projection. Weights are explicitly
supplied as detached CPU FP32 tensors. This is inference-only and not
a generic conversion of arbitrary CPU Model or LanguageModelLayer.

## Weights and use

```nim
import nimml
import nimml/gpu

# Construct or load detached tensors in the following layout.
let cfg = openClDecoderConfig(128, 4, 2, 256, 1000, 512)
# weights: OpenClDecoderWeights
# embedding [1000,128], finalNorm [128], lmHead [128,1000]
# Each layer: norm1/norm2 [128], wq/wo [128,128],
# wk/wv [128,64], gate/up [128,256], down [256,128].
# W matrices are [in,out]; transpose external [out,in] weights first.
# let model = newOpenClDecoder(ctx, cfg, weights)
# let prompt = toDevice(ctx, ids) # exact FP32 token IDs [B,T]
# let session = newOpenClDecoderSession(model, batch=B, capacity=512)
# let logits = decode(session, prompt) # [B,T,vocab]
# close(logits); close(prompt); close(session); close(model)
```

All CPU weights are checked for exact geometry, detachment and finitude
before any device allocation. The model copies them into private
resident buffers; caller mutations do not alter it. No implicit
parameter tying, bias, dropout, learned positions, padding masks,
sliding window, quantization or LoRA. All batches have the same
nonempty chunk length; integer token IDs are represented exactly as
FP32 (vocabulary at most 2^24). Invalid IDs are rejected before indexing
by the embedding kernel and scalar finitude validation.

predict(model, residentIds) produces full causal logits with no KV
cache. predict(model, cpuIds) explicitly uploads/downloads once each.
predictEmbeddings and decodeEmbeddings accept detached device [B,T,D]
embeddings instead of token IDs. newOpenClDecoderSession binds fixed
batch and capacity to the immutable model, with independent per-layer
cache storage. Multiple sessions can share the model's weights and
RoPE table. decode appends a nonempty resident token chunk and returns
owned logits. The caller selects/samples tokens; no tokenizer, sampling
policy, HF loading convenience or automatic generation loop yet.
Close sessions before closing the model; explicit model/context close
invalidates sessions. Close returned tensors. Device buffer ARC also
reclaims unreferenced objects. Cache snapshots are compact independent
device tensors; their explicit download is outside inference.

## Transaction and resource contract

For every append, all layer cache lengths start at the shared committed
position. Each attention stages only the new suffix into its private
capacity-strided K/V buffers. No layer advances its committed length.
Only after the final projection, finite checks and final logits copy
succeed does the session publish the new length in all layers. Errors
leave every committed prefix and the shared position unchanged;
uncommitted suffix bytes are inaccessible and overwritten on retry.
No host or full-prefix copy. Exclusive access to sessions and model
lifetime is required; no thread-safe concurrent mutation promise or
recovery from a broken driver. resetDecoderSession logically resets all
layers, not secure erasure. No cache serialization.

K/V capacity payload = 8 * layers * B * Hkv * capacity * headDim bytes.
Scratch scales with the current chunk, model geometry and existing
finite checks, not prefix length. Attention arithmetic still scales
with visible keys. Projection uses the existing rank-2 GEMM; new layout
kernels pack/unpack heads, a stable gated SiLU kernel computes
SiLU(gate)*up, and a validated embedding lookup gathers resident rows.
No tensor is copied to CPU internally; only finite flags are read.
Optional buffer reuse remains bounded and compatible. Correctness-first
synchronous implementation, not GPU speed or throughput qualification.

## Qualification

Native non-computing ABI fault injection checks allocation, argument,
kernel creation and dispatch failures, malformed counts/geometry,
foreign contexts, empty buffers, close and input ownership under
ASan/UBSan with leak detection. Actual OpenCL release and checked tests
use an independent scalar FP64 token-major decoder reference for
logits and each layer's K/V. They compare full causal inference and
mixed/token/prefill chunks bitwise, MHA/GQA/MQA, up to three layers and
two batches, both buffer-cache settings, independent sessions, resets,
snapshots and immutable weight ownership. Tests include a final-logit
overflow after all layers have staged KV, memory rollback/retry,
partial cache construction failure and invalid token/shape/config.
Profiling reports exact capacity allocation, no internal host uploads,
scalar-only readbacks, and constant one-token allocation traffic for
fixed geometry across tested prefixes. PoCL CPU is explicitly not
physical GPU qualification; hardware workflow is manual-only.
