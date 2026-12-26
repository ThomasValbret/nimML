# Precision lot 64 — row-local normalization, isolated sites and two-arm attention tuning

The historic arithmetic and attention tuner remain the defaults. No dependency, CI workflow, allocator, or shared dispatch policy changes.

## Public opt-in controls

```nim
let cfg = typedTransformerConfig(256, 4, 384, kvHeads=2,
  gradientProducts=tgpAccurateResidual,
  accurateForwardNorm=true,
  accurateForwardNormSite=0,
  accurateForwardAffine=false,
  attentionBackwardTuning=tbtAnchored)
```

- `accurateForwardNorm` selects precise raw LayerNorm forward. Also available directly through `typedLayerNormForward(..., accurateForward=true)` and the autograd wrapper `typedLayerNorm`. BatchNorm and legacy layers are unchanged. Cache xhat and inverse standard deviation retain the tensor dtype; derivative formulas and gradient policy are unchanged.
- `accurateForwardNormSite=0` means all LayerNorm occurrences. Positive values select only **one occurrence** (not a shared parameter identity): 1/2 for the first block, 3/4 for the second, etc.; the language model's final normalization is `2*blocks+1`. Out-of-range and contradictory configurations are rejected. The selector applies equally to dense forward, training and KV inference.
- FP32 widens each row load and compensated mean/variance reduction to binary64, then computes affine via explicit FMA. FP64 uses two-component binary64 arithmetic, exact-sum residuals, compensated centered squares, refined square root/division, explicit FMA product residuals and single final storage rounding. These are not promoted activation tensors. The forward cache stores rounded xhat and invStd; there is no claim of an exact full Jacobian.
- Native C in the existing precision contraction translation unit is isolated from implicit contraction/fast-math. Runtime x86 dispatch uses the FMA-targeted entry point on verified AVX2/FMA or AVX512/FMA hardware. AArch64 uses the portable strict C entry point (native scalar FMA when compiled by the toolchain); unsupported backends use the established path. This is row-parallel scalar FMA, not a new AVX512/NEON vector reduction. Independent rows use the existing bounded pool; no O(width) or activation-sized scratch. Any unsupported/nonfinite native intermediate replays the **whole operation** using the original scaled normalization.
- `tbtAnchored` is a new optional policy (raw attention or Transformer config). For joint-tuning-eligible shapes, geometry chooses one split layout on the resolved ISA: compact rows, broad-span pairs. It compares with groups in 12 actual VJP calls (2 warmup, 10 measured), vs 18 or 36 for the previous 3/6-arm policy. The 1.15 ratio margin, both temporal directions and periodic paired rechecks retain the incumbent on ambiguous results; the production interval stays at 64. No extra ISA probes, existing scratch cap and fallback remain. In this policy only, joint logical arms 0/1 mean groups/geometry-selected split; consult actual layout/ISA telemetry. Do not equate the second logical arm with historical row arm.
- Checkpoints persist all new controls; absent fields restore false/0/adaptive. Invalid types, ordinal and site are rejected.

## Evidence

Local Decimal85 synthetic normalization suite: 23,375 coefficients per dtype, seven odd/edge widths 1–1025, constant and near-constant rows, strided inputs, 1/4/8 threads, backend parity, extreme-range replay, exact rounded witness and memory budget. Reference is unrounded Decimal on actual binary inputs.

| dtype | Standard MAE | Precise MAE | Standard max | Precise max |
|---|---:|---:|---:|---:|
| FP32 | 2.927e-8 | 8.691e-9 | 3.737e-7 | 5.960e-8 |
| FP64 | 4.927e-17 | 1.600e-17 | 6.107e-16 | 1.110e-16 |

Local three frozen Transformer fixtures, 1950 gradients/dtype, **binary64-rounded** Decimal85 oracle (not the same reference as the preceding table); all four Nim arms use tgpAccurateResidual.

| dtype | Standard | Affine only | Norm only | Both |
|---|---:|---:|---:|---:|
| FP32 MAE | 7.6692e-8 | 8.4119e-8 | 6.6393e-8 | 5.0574e-8 |
| FP64 MAE | 2.0340e-16 | 1.6221e-16 | 9.1175e-17 | 1.0863e-16 |
| FP32 max | 1.1068e-6 | 1.6432e-6 | 1.4755e-6 | 7.3299e-7 |
| FP64 max | 3.5527e-15 | 1.7764e-15 | 1.5543e-15 | 2.2204e-15 |

These are fixture results, not a universal precision or performance guarantee. Default observations remain byte-identical to lot63. FP64 norm-only and FP32 both are promising, not defaults. PyTorch unavailable locally; the campaign performs the comparison if installed.

Diagnostic stage replay is compiled only with nimmlOperatorTrace64 (also requires earlier trace flags). It calls the same backward probability/delta helpers on frozen cache inputs and the resolved ISA and reports score, dP, probability, delta and dS against independent local Decimal85 references. This is a bounded diagnostic replay, not an instrumented timed VJP; zero-probability dP/dS are skipped. The single-occurrence ablations isolate each forward normalization site and retain full model gradients and logits.

## Campaign 1558

```bash
bash tools/bench_ordered_attention.sh lot64-raw
bash tools/bench_ordered_attention.sh lot64-trace
bash tools/run_typed_norm_logits.sh fma
bash tools/run_typed_norm_logits.sh scalar
bash tools/run_typed_norm_logits.sh sanitize
bash tools/run_typed_attention.sh release
bash tools/run_typed_attention.sh sanitize
bash tools/run_typed_transformer.sh fma
bash tools/bench_ordered_attention.sh lot64-norm
bash tools/bench_ordered_attention.sh lot64-lm
bash tools/bench_ordered_attention.sh lot64-tuner 17
bash tools/bench_ordered_attention.sh lot64-tuner 43
```

Raw Decimal oracle rejects missing/repeated geometries or aggregate MAE/max regression. The LM report compares four policies plus each normalization site, and PyTorch if installed. Timings cover 1/4/8 threads, capture and inference, odd widths and complete LM predict/train. Tuner uses two independent process seeds, two independent replicas per policy and a common cache fixed A/A control, 116 real calls/arm with interval 64 including cold, settled and recheck. Exact gradient equivalence and staging budget are asserted on every sample. Full CSV is published; no speed gate or claim of statistical significance from noisy raw timings. Native and historical observations are retained. The campaign uses existing compiler-cache helper and unchanged dependencies.

The exact edited CI-scope paths remain classified as precision leaves and catalogued tests: targeted 85 units / 12 shards; no change to planner or workflow.
