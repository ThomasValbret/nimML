# Lot 55 — Ordered SIMD VJP and compensated gradient accumulation

## Contract and selection

Additive typed FP32/FP64 attention and Transformer/LM only. The existing
forward attention, KV format, parameter ownership and optimizer transaction
remain unchanged. No hidden FP16/FP32 casts, approximate softmax, FMA, or
fast-math in the ordered attention kernels.

```nim
import nimml
let cfg = typedAttentionConfig(causal=true, kernel=takAuto,
  gradientAccumulation=tgaCompensated)
let fw = typedAttentionForward(q,k,v,cfg)
let grads = typedAttentionBackward(fw.cache,dy)
let stats = lastTypedAttentionBackwardStats()

let trainCfg = typedTransformerConfig(256,4,512,kvHeads=2,
  gradientAccumulation=tgaCompensated)
# tgaNative is the explicitly selectable same-dtype reference.
```

- `tgaCompensated` (default): Neumaier per output feature in its declared
  FP32 or FP64 dtype. It improves cancellation; it does not promise that
  every final gradient has lower absolute error after upstream rounding.
- `tgaNative`: original ordered additions for dQ/dK/dV, embedding scatter
  and Q/K/V residual branch combination. Dot products and affine bias
  retain the previously compensated arithmetic. Attention forward is
  independent of this setting. Both policies use CPU ISA dispatch.
- The model checkpoint records the new policy in the existing v1 schema.
  A legacy checkpoint with no such field resumes with `tgaNative`; a
  new config defaults to compensation. Invalid policy values are rejected.

## Low-level implementation

The backward pass still recomputes probabilities from captured peak/mass;
the score and dP dots use the existing strict ordered 64/128 feature
microkernels (AVX2, AVX-512, NEON). Nonfinite lanes replay the original
scalar path; a zero probability does not consume dP or update gradients.
The update kernel vectorizes independent features, retaining each dQ lane
in a register across the tile, and updating private dK/dV and compensation
lanes. Exact scalar tails and non-unit upstream feature strides are
handled without copying or reading padding. `takScoreOnly` isolates dots,
`takValuesOnly` isolates vector gradient updates; `takScalar` disables
both. ISA is resolved once on the caller, with the established hardware/OS
capability check, forced-scalar mode and unsupported-platform fallback.
No hand-written assembly is required: architecture-specific C vector types
and intrinsics compile to native instructions. This is not a GPU path.

The traversal is key-tile major, then ascending query head and position.
Each individual dQ element still sees keys in ascending order; each
dK/dV element sees queries in ascending head/position order, independent
of thread count. Workers own complete (batch, KV head) groups, skip
queries outside the causal window, and never perform atomic float adds.
Forward snapshots are immutable. Rejection never exposes partial results.

Scratch payload beyond result tensors:

- one delta per query row, calculated once, in either policy;
- for compensated mode, one Q-sized correction plus at most one 64-key
  K/V correction tile per KV group:
  `sizeof(F) * (B*H*Q*Dk + B*G*min(K,64)*(Dk+Dv))`;
- fixed-size stack arrays of at most 64 scores, dP, probabilities and
  derivatives per worker closure, plus scalar counters and group flags.

Correction and delta tensor allocation is charged to the execution
context before launching workers. There is no Q×K score/probability
matrix, no per-worker full gradient duplicate and no O(K) correction
matrix for K/V independent of tile size. The telemetry exposes correction
and delta *payload* bytes, not RSS or all allocator metadata, along with
actual complete-vector, scalar/replayed keys, update tiles and chunks.
Mixed tiles count in both vector and scalar update counters.

The Transformer additionally uses the same feature-lane SIMD family for
row-wise projection-bias reductions (unchanged Neumaier + scaled overflow
replay), and grouped embedding scatter accumulation. Each touched
embedding row receives its prior tied-head staged gradient followed by
lookup gradient rows in token order; correction remains in a register or
scalar accumulator until the row is complete. Metadata is O(tokens)
rather than a second full vocabulary-sized gradient; ordinary sequence
and table metadata are not tensor-budgeted. The three Q/K/V projection
input gradients are combined using a compensated three-term sum, without
the earlier intermediate residual tensor. All parameter contributions
remain staged until the existing all-owner transaction validates them.

## Qualification and benchmark

```sh
for profile in release bounds sanitize scalar fma; do
  bash tools/run_typed_attention.sh "$profile"
  bash tools/run_typed_transformer.sh "$profile"
done
bash tools/bench_ordered_attention.sh backward
```

Existing Decimal85 fixtures and tolerances are unchanged. The observations
now include `nativeGradients` alongside the existing compensated gradients,
and the test receipts report separate same-executable MAE/max values for
both policies. New exact dyadic cancellation witnesses isolate dQ across
a tile boundary, shared-head dK, dV and tied embedding accumulation: the
expected +1 (or -1) survives compensation whereas native additions lose
the residual. Additional tests cover zero probability despite speculative
dP overflow, scaled score replay, nonfinite gradient rejection, strided
upstream, misaligned row reduction, scalar tails, malformed checkpoints,
old checkpoint compatibility, and allocation rollback near the actual
context peak.

The backward benchmark warms and compares four policies on identical
captured inputs, alternates their order for five repetitions and excludes
forward/cache construction and validation from timings. Grid: both dtypes,
1/4 threads, 32/128/256 causal tokens, four query heads, one/two/four
KV heads and width 64/128, plus explicit hardware-supported AVX2/AVX-512/
NEON trials. It verifies all gradient coefficients against the matching
scalar policy before timing; the report validates complete samples, work
counts, scratch payload and actual dispatch. There is no absolute
performance gate across CPUs. `native_scalar_over_mode` measures against
the new tiled scalar native implementation, not a separately timed old
release. Raw CSV and JSON are emitted to Omnitest proof level 3.

## Local numerical receipt (2026-12-25)

Nim 2.4.0, GCC, AMD EPYC 9V74, AVX2/AVX-512. Same-executable comparison
against the immutable Decimal fixture (gradient coefficients only):

| Operation | Dtype | Native MAE | Compensated MAE | Native maximum | Compensated maximum |
|---|---|---:|---:|---:|---:|
| Attention (823) | FP32 | 4.44523e-9 | 4.05387e-9 | 8.18224e-8 | 8.86700e-8 |
| Attention (823) | FP64 | 8.78170e-18 | 7.70641e-18 | 2.22045e-16 | 2.22045e-16 |
| LM (1,950) | FP32 | 8.47317e-8 | 8.41251e-8 | 1.40482e-6 | 1.52403e-6 |
| LM (1,950) | FP64 | 2.13266e-16 | 2.07353e-16 | 3.33067e-15 | 3.33067e-15 |

MAE improves 8.80% / 12.24% for attention and 0.72% / 2.77% for LM
(FP32/FP64); FP32 maximum rises 8.37% / 8.49%, respectively.
The change is not a uniform coefficient-level precision win. The exact
cancellation witnesses justify compensation independently of fixture
averages. On the same local CPU/compiler, a build of the actual Lot 54
sources at 479ebfaf039ea9a0ed6ea67ddcea8d22a85f8c8c matched every LM
native-policy gradient tensor (72 per dtype); comparisons across
different CI/VPS/compiler configurations are not substituted for this
paired reference. Hosted PyTorch comparisons remain pending lot 55 CI.

Local final qualification: 10/10 profile runs (release, bounds, ASan/UBSan,
forced scalar, global FMA stress for both attention and Transformer). Existing
attention: 3,429 and wide 47,664 coefficient checks per dtype/profile; LM
8,315 per dtype/profile. Additional policy comparison and analytical
witnesses are reported separately. Both ordered attention C and generated
Nim objects contain zero FMA instructions under the x86 FMA stress build.
CI planner: 13/13 tests; exact touched paths select targeted mode, 12 matrix
shards (17 portable, 17 AVX2, 17 ARM, 15 sanitize, 15 bounds, 3 stress,
1 demo cases). No CI or dependency configuration changed.

Remaining limitations: compensation does not remove error in forward
softmax, rounded products or upstream gradients, nor does it universally
recover an overflowing gradient sum. General repeated-owner contributions
other than embedding lookup, accumulation between minibatches, wider
accumulator precision/FP16/BF16 and further GEMM/kernel specialization
remain separate work. NEON is implemented and CI-qualified only when
ARM hardware actually runs the tests; no ARM speedup is inferred from x86.
