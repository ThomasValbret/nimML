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
policy or automatic generation loop here. See [local Llama import and
greedy selection](GPU_LLAMA.md).
Close sessions before closing the model; explicit model/context close
invalidates sessions. Close returned tensors. Device buffer ARC also
reclaims unreferenced objects. Cache snapshots are compact independent
device tensors; their explicit download is outside inference.

## Transaction and resource contract

For every append, all layer cache lengths start at the shared committed
position. Each attention stages only the new suffix into its private
capacity-strided K/V buffers. No layer advances its committed length.
Only after the final projection, finite checks and owned logits shape
transfer succeed does the session publish the new length in all layers. Errors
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

## Lot 107 — decoder proof reuse and owned metadata transfers

No numerical kernel, public primitive, weight format, or cache transaction
equation changes. The private decoder has three proven finite input sources:
the checked token embedding / caller embedding copy, checked residual sums,
and immutable weights and RoPE table validated at construction. Only this
path reuses those proofs. RMSNorm validates its normalized coefficients,
inverse scales and affine output together (the affine kernel has fixed
validated indices). The public forward and backward validation order is
unchanged. Projected Q/K/V are still checked before rotary operations;
exact layout copies preserve this proof. Rotated Q/K and V are validated
together by the existing attention entry point, BEFORE staging any new
KV. A nonfinite projection cannot become finite when added to a finite
residual, so check the sum instead of both the projection and sum.
The guarded SwiGLU output, attention output, and final logits remain
checked. No unchecked public fast mode or deferred commit.

Fresh unpublished projections and attention results are consumed by a
private shape-transfer helper. If T=1 or H=1, the [B,T,H,D] and [B,H,T,D]
orders coincide and no device permutation is needed. Otherwise the
existing layout kernel remains. The fresh final [B*T,V] logits are
retagged [B,T,V] without a vocabulary-sized copy. The old variable is
cleared to prevent double close. No caller buffer is retagged, no public
view alias, and reshapeCopy still returns its own allocation.

The external reference workflow compiles the exact merged lot 106
(68efa07772243fab48b4f11820b214e7454b1f3a) in a separate checkout on the
same runner. Both versions consume the same three actual SafeTensors
checkpoints and prompt; all observations must be bitwise equal in both
allocator-cache modes and continue to match PyTorch. The six measured
steps per case/mode have prior counts 136 kernels, 42 scalar reads and
139 logical allocations; new structural ceilings are 83 kernels,
20 scalar reads (80 bytes) and 86 allocations, with lower allocated
payload and zero internal uploads. No timing threshold or speed claim.
New overflow cases at norm, Q/K/V, rotation, both residual branches and
SwiGLU verify prefix preservation in both layers and retry in both
allocator-cache modes, including nonempty first-layer staged writes.
Existing late final-logit and budget failure tests remain enabled.

## Lot 108 — small-row fused projections

For 1–7 flattened input rows (B*T), the original projections always use
the plain GEMM rather than tile8. The private decoder now dispatches a
single QKV kernel which directly produces independently owned
head-major Q/K/V; each Q/K work item computes a split-half rotary pair
and each V work item computes one coefficient. Both projections use
the original ordered FP32 explicit FMA dot product and the exact
previous rotary expressions with FP_CONTRACT OFF. No packed-weight
copy or additional resident model storage. All raw Q/K pairs are
guarded against nonfinite dots; V nonfinites and rotated results are
rejected by the same grouped validation before attention stages KV.

A single Gate/Up kernel computes both dot products and the same stable
guarded SiLU(gate)*up expression. Both dot products are explicitly
checked before activation (negative infinity cannot be concealed).
The resulting tensor is finite-checked before the down projection.
At B*T>=8 the original projection/GEMM/rotation paths remain unchanged,
preserving tile8 selection, including its tail handling. This is a
dispatch-count optimization for incremental decode and short chunks,
not a new tuned tiled GEMM. No public API or cache transaction change.

The two new native operations stage owned outputs; a failed allocation,
kernel creation, argument setting or execution releases all of them.
Nim publishes no KV length until every layer and final logits succeed.
The native non-computing mock checks each Q/K/V allocation boundary,
Gate/Up allocation, errors, geometry, context, close and input ownership.
OpenCL FP64 oracle cases now cover 7/8/9 flattened rows and transitions
between fused and existing tiled paths, head singleton and multi-batch
layouts, odd hidden widths, and raw K, V and Up overflow in addition to
all previous faults; 20 deferred-validation rollback cases across both
allocator-cache settings.

The existing external reference compiles the exact merged lot 107
(c6662bf0dd8d0e6bc7451dc2835848d35f7e3786) on the same runner. Both versions
must match all logits/tokens bitwise, in addition to PyTorch tolerances
and allocator-cache parity. On the existing two-layer greedy+decode
workload, structural ceilings per token are 67 kernels, 18 scalar reads
(72 bytes), 74 logical allocations, versus 83/20/86. Newly allocated
payload must decrease and internal uploads remain zero. These count
targets are not wall-clock throughput or hardware qualification.

## Lot 110 — CPU-test prefill projection

The private decoder dispatches a register-blocked 4x4 GEMM for CPU
OpenCL contexts when rows>=8, inner>0 and cols>=8. All other cases,
including physical GPU contexts, keep the previous paths. The kernel
reuses float4 weights across four rows without workgroup barriers;
ordered explicit FMA and former tile8 zero-padding are preserved.
No weight copies, additional device scratch, or public API changes.
The existing validation and atomic KV commit remain. See
[paired prefill benchmark](GPU_DECODER_BENCHMARK.md) for qualification
and measured latency methodology. CPU-test execution is explicit,
never a GPU fallback.

## Lot 111 — CPU-test small-row vector projections

The private decoder additionally uses four-column SIMD work items for
1–7 flattened rows on CPU OpenCL. For Q/K, head dimension divisible by
eight ensures each vector lies in one half-head; QKV remains fused with
RoPE. Gate/Up/SwiGLU and small output projections use contiguous groups
of four columns when their output width is a multiple of four. Other
shapes use the prior scalar kernels. Each coefficient keeps its ordered
FMA sequence and original scalar activation/rotation arithmetic.
The CPU prefill GEMM4, physical GPU path, public matmul and transaction
boundaries do not change. No extra buffers or weight packing. See the
[benchmark protocol](GPU_DECODER_BENCHMARK.md).

## Lot 112 — bounded single-dispatch finite check

Only the private decoder uses the CPU OpenCL direct finite scan when
1–3 tensors together contain at most 4096 coefficients. It writes one
owned scalar flag in one dispatch (vector groups and scalar tails),
then reads the scalar synchronously. All numerical validation
boundaries, nonfinite rejection, immutable operands and atomic KV
publication are unchanged. Public primitives, GPU dispatch and larger
groups retain the original two-stage parallel reduction. No additional
model storage or mutable session state; a lazily cached kernel belongs
to the context, and the temporary flag is released on success/error.
The threshold bounds serial work, not a measured optimum. See
[paired benchmark](GPU_DECODER_BENCHMARK.md) for the exact protocol.

### Lot 113 — synchronous dependent finite read

The private CPU decoder's bounded direct finite check now enqueues
its scan and a blocking read dependent on the kernel event under
one context lock. The explicit intermediate queue finish is removed
on success, not the validation or its blocking semantics. The flag
remains private until the read succeeds. Missing event-release
support uses the established finish/read sequence. Errors fail
closed, attempt queue drainage and block buffer reuse when command
completion is uncertain; profiling accounting remains observable.
Public finite APIs, physical GPU path, arithmetic, larger reductions
and atomic KV publication are unchanged. See
[paired benchmark](GPU_DECODER_BENCHMARK.md) for qualification.

## Lot 114 — private CPU small-row RMSNorm fusion

For 1–7 rows and width <=4096, the CPU decoder combines the existing
RMS preparation and affine expressions in one kernel. Inverse and
normalized intermediate validity is encoded in the output before its
existing finite validation; invalid values cannot be concealed by zero
scale. The two temporary tensors are not allocated. Public LayerNorm,
RMSNorm, VJPs, larger shapes and physical GPU behavior stay unchanged.
No changed transaction boundary. See [paired benchmark](GPU_DECODER_BENCHMARK.md).

## Lot 115 — private CPU small-row fused attention

The decoder uses a single ordered forward attention kernel when
1<=B*Tq<=7 on CPU OpenCL. Row maximum and reciprocal shifted exponential
sum remain private instead of occupying a global statistics buffer.
Same score passes and accumulation order, same causal visibility,
same GQA/MQA mapping. The cached path copies new K/V first, as a
separate completed command, and publishes no length until the entire
decoder succeeds. All finite checks, public attention/append APIs,
backward, larger geometry and physical GPU behavior remain unchanged.
See [paired benchmark](GPU_DECODER_BENCHMARK.md).

## Lot 116 — private CPU small-row residual projections

For 1–7 flattened rows, each attention output or feed-forward down
projection computes its ordered dot then adds the unchanged residual
in the same kernel. The scalar and aligned float4 variants preserve the
original per-coefficient FMA sequence, followed by separate FP32
addition with FP_CONTRACT OFF. No projected buffer or mutation of
the skip connection. The residual sum is still checked before use,
and all-layer KV publication is still transactional. Public matmul
and add, larger rows and the physical GPU path are unchanged.
See [paired benchmark](GPU_DECODER_BENCHMARK.md).

## Lot 117 — private CPU decoder kernel-object cache

A successfully constructed CPU OpenCL decoder activates a bounded,
lazy per-context cache of 14 known kernel names (layout, SwiGLU, token
embedding/greedy, scalar/vector fused QKV and Gate/Up, prefill/small
GEMM, residual projection, fused RMS, fused attention and private KV
copy). No cross-context sharing, no unbounded key set. All arguments
are rebound under the queue lock before every enqueue and each
operation remains synchronous. Failed bindings/commands discard the
affected handle; completion or cache-release errors block reuse.
The context owns retained handles and releases them on close even
if buffers keep it alive. Public tensor payload accounting is
unchanged; it excludes native driver object storage as before.
decoderKernelCacheSnapshot reports read-only lifetime counters
separately from buffer reuse and event profiling. GPU contexts,
public attention/backward/append/snapshot and public normalization
paths remain scoped. See [benchmark](GPU_DECODER_BENCHMARK.md).

## Lot 118 — private CPU prefill score reuse

When B*Tq>=8, visible key length is 8–512 and head width<=256,
the private decoder attention forward retains each ordered FP32
score and then shifted exponential in a fixed 512-float private
row. The maximum, denominator and value accumulation use the
same arithmetic/order as the old forward. No global score matrix
or statistics allocation; private storage may spill in a driver.
All score/operand/result checks, causal mask, capacity stride and
transactional suffix publication remain. Unsupported geometries,
small-query generation, public attention/backward/append and physical
GPU retain their previous dispatch. The bounded decoder kernel cache
now has 15 fixed names. See [benchmark](GPU_DECODER_BENCHMARK.md).

## Lot 119 — aligned CPU prefill GEMM8

Private CPU decoder GEMM selects 8x8 register blocks when rows and
columns are multiples of eight and both at least sixteen, with
inner>=32. Eight float8 accumulators reuse each weight vector;
ordered explicit per-coefficient FMA and tile8 zero padding remain
identical. No additional device buffers or packed weights. GEMM4
and public fallbacks handle all other geometries; public matmul,
small-row decode and GPU path are unchanged. The fixed kernel
registry has sixteen entries. All numerical checks and KV commit
semantics are preserved. See [benchmark protocol](GPU_DECODER_BENCHMARK.md).

## Lot 120 — ordered CPU prefill attention SIMD

For the bounded prefill score-cache path with head width 8–256, the
private CPU decoder calculates four independent key scores in
float4 lanes, reusing a scaled FP32 query. No horizontal dot reduction.
Value features accumulate in contiguous groups of four in the original
key order, with scalar tails for both keys and features. The private
scaled-query array is reused as accumulator (3 KiB total private
scratch with the score array, possible driver spill). Same mask,
maximum, denominator, finitude checks, separate KV suffix copy and
all-layer transaction. Smaller head widths use the original scalar
score cache. Other geometry, public APIs and GPU remain unchanged.
The fixed kernel registry has seventeen entries.
See [benchmark protocol](GPU_DECODER_BENCHMARK.md).
