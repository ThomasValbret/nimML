# Lot 54 — Ordered CPU SIMD attention

For the subsequent backward SIMD and gradient policies, see [Lot 55](ORDERED_GRADIENTS.md).

## Scope and API

This extends [typed attention](TYPED_ATTENTION.md) and its use by typed
Transformer/LM. It does not change legacy attention, training/backward
algorithms, RoPE, embeddings, optimizer or the KV page format. FP32 remains
FP32; FP64 remains FP64. No reduced-precision path, approximate exponential,
fast-math or change of softmax normalization is introduced.

```nim
let cfg = typedAttentionConfig(causal=true, kernel=takAuto)
let output = typedAttentionCached(q, cache, cfg)
let stats = lastTypedAttentionStats()
let reference = typedAttentionCached(q, cache,
  typedAttentionConfig(causal=true, kernel=takScalar))
```

- `takAuto` (default): resolve the context's CPU ISA safely. AMD64 AVX2 /
  AVX-512, AArch64 NEON; otherwise scalar. `nimmlForceScalar`, a scalar
  execution context, unsupported compiler or missing hardware support all
  keep the scalar implementation.
- `takScoreOnly` and `takValuesOnly` isolate the two phases for benchmarking.
- Statistics on the calling thread record the actually used backend, scalar,
  vector and replayed keys, scalar/vector value tiles, worker chunks and
  the estimated work used by the scheduler. They are for forward only,
  not backward; the ISA name follows the existing dispatcher
  (e.g. isaAvx512Fma) and does not mean this kernel uses FMA.

## Native paths and precision

Score tiles assign lanes to *different keys*, not features of one dot:
products and compensated Neumaier sums stay in native dtype and in original
feature order. A fixed-size contiguous feature stripe is loaded and
transposed through x86 vector unpack/shuffle/permute/insert instructions
(AVX2 8 FP32 or 4 FP64 keys; AVX-512 16/8); there is no persistent transposed
K buffer. NEON uses 4/2 ordered lanes and lane loads. Widths 64/128, unit
feature strides, positive eligible token stride and complete key groups
qualify, including token-major layouts with interleaved heads. Other
widths, nonunit feature strides, masked/tile/page tails remain scalar.
A nonfinite SIMD score is replayed with the original scalar overflow
recovery; if still nonfinite, the original rejection semantics apply.

Value tiles vectorize independent output features, keeping accumulators
in registers while retaining key order, old mass rescaling, normalized
per-key weights, zero skipping and scalar feature remainder. C compilation
isolates the architecture attributes and disables contraction and
reassociation; it does not globally enable ISA features. No reduction tree
or multiply-add fusion changes the arithmetic. The generated Nim attention
translation unit also explicitly disables contraction and fast-math, so
scalar fallback, vector path and VJP remain separately rounded even when
the application enables FMA. The x86 FMA stress profile requires bit parity
as well as the independent Decimal oracle; ARM retains the existing numeric
tolerance until strict compilation has been qualified on ARM hardware.

Scratch remains bounded by the existing 64 scores per worker plus fixed
register microtiles / compiler spill slots. No K×Q matrix, heap allocation
inside a microkernel, or repacked cache/history, and no new tensor
allocation on cached inference. Pages remain lazily allocated and
transactional. Dispatch happens once on the caller, outside workers.
The scheduler estimates score/value work using the selected lane count,
eligible geometry and window; small accelerated jobs avoid a costly launch.
That heuristic affects only parallel scheduling, never the numerical method.

## Reproducible validation

```sh
for profile in release bounds sanitize scalar fma; do
  bash tools/run_typed_attention.sh "$profile"
done
bash tools/run_typed_transformer.sh release
python3 tools/ci/test_plan.py
bash tools/bench_ordered_attention.sh
bash tools/bench_typed_transformer.sh
```

The previous Decimal85 fixture is unchanged. The new compact wide-head
fixture checks all forward outputs and a deterministic sample of every
Q/K/V gradient against independent Decimal85, with full outputs and
full VJP compared against scalar across modes, available ISA and thread
counts. Tests cover MHA/GQA/MQA, causal windows, page/feature tails,
token-major/interleaved/offset/non-unit-strided views, unsupported ISA,
cancellation, overflow replay and rejection, memory allocation counts,
and adaptive worker launch. ARM hardware and scalar builds remain in CI.

The paired benchmark compares the same resident cache, geometry, dtype and
execution context: 128 scalar/auto pairs (two dtypes, 1/2/4/8 threads,
128/512/2048/8192 tokens and four head geometries), five warmed alternating
repetitions per policy. Both paths are numerically compared before timing.
Separate score/value ablations and explicit supported ISA trials use the
same protocol. It publishes raw samples, medians, actual counters,
worker chunks, KV bytes and context peak bytes. It excludes compilation,
cache construction and verification from timing; there is no hardcoded
performance gate across machines. The pre-existing Transformer benchmark
records end-to-end effects, and the hosted PyTorch reference workflow
continues to compare against actual CPU PyTorch on the same host.

## Limitations

At the end of lot 54, backward remains the original scalar algorithm, even though its gradients
are qualified after the new forward. NEON uses a conservative implementation
rather than the x86 transpose; ARM speed is not inferred from x86.
AVX2/AVX-512 availability is detected using the existing capability
contract (including OS state); support for additional ISAs and key widths
can be added after measurement. No manual assembly was needed for this
lot: the explicitly selected intrinsics and compiler vector operations
produce native architecture-specific instructions. Performance depends on
CPU, cache, memory bandwidth, thread scheduling, and geometry.

## Local receipt (2026-12-25)

AMD EPYC 9V74 virtual CPU, Nim 2.4.0, GCC, AVX2 and AVX-512 detected.
Release, bounds, ASan/UBSan, scalar, FMA stress: all pass. Historical
attention 3,429 checks/dtype, unchanged release maximum absolute errors
9.310e-8 FP32 and 2.220e-16 FP64. Wide oracle: 47,664 coefficient checks
per dtype/profile (including repeated policies/layouts), max 1.707e-7
FP32 and 3.886e-16 FP64. Full scalar/SIMD output and VJP bit parity on
x86 in noncontracting profiles (original receipt). Transformer release regression 8,315
checks/dtype: maxima 4.368e-6 and 9.770e-15, unchanged. CI planner:
13 tests pass. No gather or FMA instruction in the new GCC x86 object.

| Paired cached attention | FP32 | FP64 |
|---|---:|---:|
| Median speedup auto vs scalar | 8.886x | 5.853x |
| Minimum / maximum | 3.455x / 26.724x | 2.399x / 19.986x |
| Speed wins | 64/64 | 64/64 |
| 1-thread median | 12.63x | 7.44x |
| 4-thread median | 8.89x | 4.16x |

KV payload and accounted context peak were identical in every auto/scalar
pair. Four long-context ablations per dtype suggest score acceleration
dominates (median 5.68x FP32 / 3.63x FP64 score-only; value-only 1.09x /
1.00x). These are end-to-end ablations, not independent additive
speedups; timings on the virtual host have substantial dispersion.
The private register-transpose selection experiment checked all score
bits against the previous gather candidate and showed lower median time
in all 16 x86 dtype/ISA/width/stride groups; the gather candidate is not
retained as dead code.

The unchanged Lot 53 benchmark executable was also run before the change
and the same benchmark rebuilt after it (80 matched groups, 3 samples
each, separate runs, not interleaved). Median ratios of old/new local
times were 6.81x FP32 / 6.68x FP64 attention decode, 2.46x / 2.94x
two-layer LM prefill, 2.12x / 1.69x LM decode. All 80 groups kept the same
KV payload and accounted context peak. This weaker sequential comparison
includes two FP32 regressions: one small LM decode difference and one
noisy MHA attention decode at K2048, 4 threads. The latter is 7.42x faster
in the actual alternating same-cache comparison. Revalidate on VPS
with the published card; do not treat these ratios as production
guarantees or as measured comparisons to PyTorch. ARM and hosted PyTorch
comparison are pending.


## CI correction (2026-12-25)

The initial hosted x86 attention tests failed the first wide FP32
bit-parity check across both CI workflows. The exact assertion was
reproduced locally by enabling global `-mavx2 -mfma -ffp-contract=fast`
without the prior tolerance escape. The generated Nim attention object
contained 12 FMA instructions while the isolated SIMD C object contained
none. After adding translation-unit-local strict flags to generated Nim
and the external C compilation, the same reproducer passes every bitwise
output/VJP comparison, and both attention objects have zero FMA
instructions under those global flags. Historical and wide max errors
match the noncontracting release receipt. No oracle or tolerance was
loosened; the FMA stress profile now enforces the x86 bit-parity check.
The stock hosted compiler/toolchain combination is to be revalidated by CI.
