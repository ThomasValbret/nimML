# Lot 56 — Product-accurate VJP and measured backward dispatch

## Scope and compatibility

The forward, tensor storage dtype, parameter/optimizer ownership and
transaction protocol are unchanged. Gradient accumulation (lot 55) and
product precision are separate policies. Existing code and old v1
checkpoints remain on `tgpRounded`; no hidden promotion in historical
paths. New checkpoints persist and validate the policy.

```nim
import nimml
let cfg = typedTransformerConfig(256,4,512,kvHeads=2,
  gradientAccumulation=tgaCompensated, gradientProducts=tgpNormOnly)
# tgpRounded, tgpAffineOnly, tgpNormOnly, tgpAccurate (both).
```

All four policies are intentionally selectable, not selected from the
reference fixture. The opt-in operations use a distinct numeric contract:

* **Affine VJP** (input and weight gradients, including transposed tied
  head): binary32 operands are widened **before** multiplication,
  accumulated in binary64, then rounded to binary32 once per cell.
  Binary64 uses a separate rounded product and explicit fused residual
  `fma(a,b,-product)`, added to the ordered compensated sum.
  This is not a correctly rounded arbitrary-length dot guarantee.
* **Normalization VJP**: FP64 intermediates (even for FP32 storage),
  explicit residuals of products in parameter gradients and reductions,
  compensated centered projection. Cached xhat/inverse standard
  deviation are unchanged, so upstream/forward rounding is not removed.
  Output dtype stays unchanged. Nonfinite internal/final values replay
  the established VJP, including its overflow/rejection behavior.
* Bias, scatter, residual combination, attention arithmetic and optimizer
  continue to use their previously selected policy. The widened
  contractions have no full-size promoted tensor or intermediate output.
  Normalization working accumulators are O(features), not O(activations).
  Only detached, privately staged gradients reach the existing owner
  commit. No changes to minibatch accumulation.

## Low-level backend

`matmulProductAccurate(a,b)` is an explicit raw API. The AVX2/AVX512/NEON
C microkernels pack independent complete output cells, retain two rows'
accumulators in registers, reuse each lane vector and preserve K order.
FP32 inputs use 4/8/2 double lanes; FP64 product residual uses explicit
FMA/FMSUB (x86) or FMLA (AArch64). The scalar reference uses libm fma.
Disjoint complete-cell tasks reuse the existing scheduler. Tails and
failed lanes replay the scalar policy. There are no speculative reads,
new tensor allocations beyond the result, global ISA flags or horizontal
K reductions. Rounded-product legacy kernels retain separate multiplication
and addition; FMA is intentionally confined to the new precise products.
The compensated summation and FMA residual do not recover all possible
binary64 product overflow, residual underflow or severe ill-conditioning.

## Adaptive attention backward

On x86 when both AVX2 and AVX512 are available and the actual context is
automatic, the backward selects between the two once per precision,
key/value width (64/128), compensation policy and visible-span bucket.
For very short spans where only a narrow score vector fits, it directly
selects AVX2. Unsupported geometries keep the existing dispatch. Explicit
backend selection, raw TLS override outside a matching auto context,
forced builds and scalar/phase-ablation policies retain priority.
Forward remains unchanged. NEON and portable fallback remain available.

The process-wide 32-entry atomic cache publishes one choice per bucket.
The calibration warms synthetic stack-resident tiles, measures five
alternating samples per ISA with full and partial score/dP tiles plus
scalar tails and updates, then chooses AVX2 only if its median is at
least 10% faster; otherwise preserves baseline AVX512. It contains no
user data, no pool submission or tensor allocation; fixed temporary
stack arrays (<200 KiB in FP64) are not tensor-budgeted. A concurrent
caller during calibration can use the baseline. Numerical ordering
does not depend on timing. The selection is only a microkernel proxy;
actual concurrency, cache topology, frequency and workload may differ.
The explicit backends remain a reproducible escape hatch.

## Qualification

```sh
for profile in release bounds sanitize scalar fma; do
  bash tools/run_typed_attention.sh "$profile"
  bash tools/run_typed_transformer.sh "$profile"
done
bash tools/run_typed_norm_logits.sh release
bash tools/bench_ordered_attention.sh lot56
```

No fixture or tolerance has changed. Existing observations now record
both isolated policy ablations in addition to the combined and historical
native/compensated variants. All policies must match the independent
Decimal85 LM reference inside the existing tolerances and produce
exactly identical forward logits. New tests include an exact product
cancellation witness `(1+e)*(1-e)-1 = -e^2` (e=2^-13 FP32, 2^-27 FP64),
signed dyadic integer-oracle contractions with strided/offset operands,
odd output tails, explicit backend and thread-count parity, complete-cell
parallel execution, checkpoint policy validation/legacy loading and
standalone norm VJP fixture checks. Tests verify actual SIMD lane
execution when supported. All results remain same-dtype tensors.
Existing owner-transaction and budget checks remain in place.

## Local numerical receipt

AMD EPYC 9V74, Nim 2.4.0, GCC, 1,950 LM gradient coefficients per dtype
against the same Decimal85 reference. Error measures are absolute.

| Policy | FP32 MAE | FP32 max | FP64 MAE | FP64 max |
|---|---:|---:|---:|---:|
| Rounded products | 8.41251e-8 | 1.52403e-6 | 2.07353e-16 | 3.33067e-15 |
| Accurate affine | 8.42094e-8 | 1.40482e-6 | 2.10019e-16 | 2.88658e-15 |
| Accurate norm | 7.30025e-8 | 1.29714e-6 | 1.97930e-16 | 2.88658e-15 |
| Both accurate | 7.66919e-8 | 1.10680e-6 | 2.01792e-16 | 3.55271e-15 |

The isolated normalization improves both mean and maximum locally.
The combined policy improves both FP32 errors and FP64 mean, but worsens
FP64 maximum. The policy is therefore opt-in, not a universal precision
win. The exact product witness recovers -1.4901161e-8 / -5.551115123125783e-17
where the rounded-product reference returns zero. Object disassembly
finds explicit FMSUB only in the two new FP64 accurate x86 symbols.
Historical native, compensated and attention results match lot 55 locally.

## Benchmark and campaign

The lot56 benchmark interleaves auto/AVX2/AVX512/NEON (when available),
threads 1/2/4/8, causal 128-token backward at D64/D128, MQA/GQA/MHA,
and three raw matrix geometries with the two product policies. Five
samples per combination, warm forwards, input construction excluded.
Validate coefficient parity across all eligible backends before timing.
Raw CSV and JSON with median, native/scalar cell counts, actual ISA,
chunks and scratch payload reach proof level 3. Optional actual PyTorch
CPU SDPA math backward (same host/dtype/inputs/threads, saved forward,
not a whole training step) runs only if the installed Python has PyTorch
and the SDPA selector; an unavailable result is explicit. No network
installation and no speed threshold. Scratch payload excludes allocator
metadata and does not represent whole-process RSS. Torch may retain
different intermediates; timing is not a memory-equivalence claim.

Local run: 288 groups / 1,440 samples. Auto selects AVX2 for the 24 FP32
attention groups (explicit AVX2 wins 21/24), AVX512 for 24 FP64 groups
(explicit AVX512 wins 16/24). Median explicit AVX512 / auto time: 1.342×
FP32, 1.050× FP64; matched best explicit / auto time 0.951× / 0.994×.
Accurate / rounded contraction time ratio (auto) median 1.055 FP32,
1.198 FP64. Compilations/sanitizer runs were concurrent on the virtual
host, so these times are indicative only, not a hard throughput
guarantee. PyTorch unavailable locally (no module); compare on the
target host and existing reference CI.

Remaining: calibrate on the VPS and repeat on ARM; compare actual PyTorch
backward where installed, extend precise products to attention/rotary
and further upstream errors only after measurements. Full per-stage
Decimal trace, multi-owner/inter-minibatch rounding, and deterministic
parallel MQA within a single KV group are separate work. The latter
needs a bounded strategy for shared dQ with no atomic floating adds.
