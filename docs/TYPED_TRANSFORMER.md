# Typed Transformer and decoder LM (lot 53)

For the subsequent SIMD gradient accumulation and checkpoint policy, see [Lot 55](ORDERED_GRADIENTS.md).

This additive API lives in `nimml/nn/typed_transformer` and is exported by the
NimML facade. It does not change legacy `Layer`, Transformer, language-model or
generation APIs. It is an initial implementation, not a claim of performance
parity with optimized inference engines.

## Construction and precision

Use `typedTransformerConfig(d, heads, hidden, kvHeads=..., causal=...,
window=..., epsilon=..., ropeBase=..., activation=...)`. The architecture is a
pre-LayerNorm residual stack: Q/K/V projections, scaled dot-product attention,
output projection, LayerNorm, two affine FFN layers with ReLU or tanh-GELU.
Grouped-query attention includes both MHA and MQA. RoPE uses interleaved pairs
and absolute token positions, and `ropeBase=0` disables it. A positive window
includes the current token and the preceding window-1 tokens; zero means full
causal context. For a bidirectional stack use `causal=false, window=0`.

Each `TypedTransformerBlockSpec` names exact `TypedParameter` owners, created
with `newTypedParameter` and a matching `ParameterPrecision`. Use
`typedAffine(weight, bias=nil)` for [input, output] weights and `typedNorm(gamma,
beta)` for two feature vectors. Supply parameters in FP32 or FP64 with all five
precision fields matching the selected compute type. Mixed master/storage/grad
precision is deliberately rejected, never silently cast. Sharing the same owner
is supported; distinct owners with the same stable key are rejected. Frozen
owners receive no pending gradients.

- `newTypedTransformer(cfg, blocks, float32|float64)`: raw [B,T,D] input and
  output. `predict` inference; `accumulateTransformerGradient(x, upstream)`
  returns output, input VJP and a transactional acceptance flag. Raw VJP is
  independent of the legacy autograd graph, supports strided input, and sums
  gradient contributions to shared owners.
- `newTypedLanguageModel(cfg, maxTokens, embedding, blocks, finalNorm, head,
  float32|float64, tieEmbeddings=true|false)`: causal stack, final LayerNorm and
  vocabulary projection. Embedding [vocab,D], untied head [D,vocab]; tied head
  uses the embedding owner transposed (pass `typedAffine(nil)`, or this same
  owner, optionally with a bias). Input uses integer `TokenIds` [B,T].
  `predict` returns [B,T,vocab]. Scoped gather copies only requested embedding
  rows; the owner is never exposed.
- `accumulateLanguageLoss(ids, labels, lossScale=1.0)` returns **sum** CE and
  stages scaled gradients for every trainable owner before atomic validation.
  Labels are explicit (no implicit token shift, padding or masking). To train
  next-token prediction, caller supplies shifted sequences.
- `trainTypedLanguageStep(optimizer, ids, labels, lossScale=1.0)` requires the
  exact same owners and no pending gradients. It applies the existing typed
  optimizer with divisor = token count and the supplied loss scale. Check both
  batch acceptance and optimizer status; `typedNoGradient` and
  `typedSkippedNonFinite` are distinct from `typedApplied`.

The typed path uses existing ordered contractions, stable normalization/logits
and online attention. It does not create a dense attention score matrix or
materialize repeated GQA keys/values. Q/K/V head views are strided; gradients
are staged by unique parameter identity. Dense gradients and saved activations
are still allocated during training. All parameter operations and session use
require exclusive caller synchronization (not a thread-safe multiwriter model).

## Generation

`newTypedGenerationSession(model, capacity, pageSize=16, maxPayloadBytes=0,
sampling=typedLanguageSampling(), eos=-1, seed=0)` owns one sequence, one
lazily allocated paged cache per layer and an RNG. Independent sessions can
use the same unchanged model sequentially. The optional aggregate KV budget
limits the maximum rounded page payload over **all** layers; allocator context
limits apply separately to temporary tensors and allocation overhead.

`appendTypedTokens([ids...], allLogits=false)` accepts a nonempty prompt or
continuation. By default only the last token's vocabulary logits are projected
and returned [1,1,vocab]. With allLogits=true returns [1,chunk,vocab].
`sessionLogits` and `sessionTokens` return independent snapshots.
`sessionStats` gives logical tokens, configured capacity, total pages, reserved
and allocated KV payload bytes and EOS state. Full-history and chunked causal
outputs are numerically equivalent within dtype tolerance. Windowed attention
does not yet evict old pages; capacity is a hard limit.

`generateTypedNext` samples the retained last logits and appends the chosen
token, updating state for the next call. Temperature 0 is greedy (lowest token
id wins ties); positive temperature supports topK followed by topP; seed is
reproducible, not cryptographic. EOS stops automatic generation when sampled.
An append or sampling failure preserves the token history, last logits,
allocated cache pages and RNG. An optimizer update invalidates an existing
session, which rejects further logits/append/generation rather than using stale
keys. Create a fresh session and replay the prompt.

## Checkpoint

`typedLanguageCheckpoint(model, optimizer)` stores a versioned topology,
compute dtype, stable parameter keys, exact typed owner state and optimizer
state using the existing typed snapshot. `restoreTypedLanguageCheckpoint(json,
float32|float64)` reconstructs fresh owners, preserves shared identity and
validates geometry, dtype and optimizer binding. It does not persist live KV
pages, session RNG, process memory or executable objects. There is no implicit
conversion from legacy checkpoints.

## Qualification

Run `bash tools/run_typed_transformer.sh release` (other profiles: bounds,
scalar, fma, sanitize). Immutable Decimal85 scalar reverse-mode fixtures use
dense attention independently of the library, including two-layer tied MQA,
shared norm owner, frozen bias, sliding window, RoPE, untied MHA/ReLU and a true grouped-query 4/2-head case
with two rotary frequency pairs.
Nim test covers LM logits, sum loss, all trainable gradients, raw VJP including
strided views, transactional cache failure, stale sessions and bit-exact
checkpoint continuation. CI also runs
`python tools/typed_transformer_oracle.py --nim build/typed-transformer/release/observations.json --output build/typed-transformer/release/torch-comparison.json`
with pinned CPU PyTorch; results are paired against the same Decimal reference,
not against an assumed exact FP32 PyTorch output.

Run `bash tools/bench_typed_transformer.sh` for repeated host-only timings:
attention decode head widths 64/128, four query heads / one, two or four
KV heads and contexts 128–8192; full two-layer 128-wide LM prefill and cached decode at 128/512 tokens.
FP32/64, one/four threads. Three measured repetitions after warmup; CSV times
exclude compilation, model/cache construction and input preparation. The
context peak is allocator-accounted bytes, not RSS; decode LM peak includes
prefill. CI also pairs the attention-decode subset with real PyTorch CPU math SDPA
(same resident KV input, GQA handling within the timed call); this does not
compare whole-LM performance or guarantee faster execution on any ISA.

## Deliberate remaining work

FP16/BF16 and operation-level precision selection, RMSNorm/SwiGLU/dropout,
padding masks, cross-attention, quantized inference and larger production LM
architectures are not implemented here. Specialization of RoPE, residual and
FFN fusion, packed GEMM and cache eviction/forking need separate qualification.
Prefer measurements before choosing new assembly paths; preserve exact
FP64 mode and strict fallback behavior. No particular architecture speedup is
claimed by this integration.
