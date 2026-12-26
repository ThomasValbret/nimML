# Lot 63 — conservative attention calibration and opt-in accurate forward

## Public configuration

`typedAttentionConfig(backwardStaging=tasAuto)` uses rectangular sparse
producer staging for unmasked, noncausal attention. Narrow causal windows
retain automatic compact staging and their lot-62 admission thresholds.
`tasFullSpan` explicitly requests the noncausal specialized producer for
comparisons; dense staging overrides it. `tasRectangular` remains the
historical rectangular control; `tasCompact` requests window compaction.
All split paths retain the 4 MiB workspace payload cap and ownership rules.

`tbtAdaptive` now samples candidates in adjacent forward/reverse rounds
and requires a margin-clearing win in each temporal direction in addition
to its paired median. It still uses three arms on a single native ISA,
six when the AVX512/AVX2 comparison is eligible, one warmup plus five
measured calls per arm, and two warmup plus six measured calls per
challenger. Group-to-split admission still requires a 10% margin and
normal rival switches 5%. During initial calibration only, a dense square
causal pair layout may displace rows on a consistent smaller win if it
also beats groups by the full 10%. Periodic ranked challenges compare the
initial samples against the actual incumbent, with the same bounded
round-robin coverage as before. Default recheck interval is still 64.
`tbtJointRankedLegacy` selects the exact lot-62 ranking/order policy,
`tbtJointCyclic` and `tbtLegacy` keep their previous meanings.
`backwardTuneReplica` is a nonnegative diagnostic key discriminator for
independent **joint** tuning states, not a way to increase concurrency.

For typed Transformer and decoder LM, for example:

```nim
let cfg = typedTransformerConfig(256, 4, 384, kvHeads=2,
  gradientProducts=tgpAccurateResidual,
  accurateForwardAffine=true)
```

The optional flag independently selects the existing ordered accurate
product-residual contraction dispatch for every affine forward, including
the tied head and cached decoding. It does not change attention,
normalization, bias addition, activation, gradient policy or optimizer
formulas. It does not allocate a parameter-size shadow copy in production.
The flag is false by default; v1 checkpoints without it restore false;
new snapshots persist it and reject malformed non-boolean values.
No promise of uniform error improvement: local FP64 fixture results
favored the option, while FP32 gradient error worsened. Measure your own
model and hardware before using it. Existing default output bits are
unchanged in the qualified fixtures.

## Reproducible qualification

```bash
bash tools/run_typed_attention.sh release
bash tools/run_typed_attention.sh bounds
bash tools/run_typed_attention.sh fma
bash tools/run_typed_attention.sh scalar
bash tools/run_typed_attention.sh sanitize
bash tools/run_typed_transformer.sh fma
bash tools/bench_ordered_attention.sh lot63-trace
bash tools/bench_ordered_attention.sh lot63-f32
bash tools/bench_ordered_attention.sh lot63-f64
bash tools/bench_ordered_attention.sh lot63-forward
```

The trace is compiled only with `nimmlOperatorTrace` and
`nimmlOperatorTrace63`; historical lot-62 trace remains available. It
compares strand-local forward and VJP results on frozen binary64 inputs
to Decimal85 independent formulas, with alternate affine native
contractions on identical inputs, actual RoPE coefficients, and separate
attention cache substitutions. For the whole-model prototype the reference
is the **binary64-rounded** immutable Decimal85 fixture, not the unrounded
local trace reference. The prototype report also compares PyTorch on the
same reference if it is available (one CPU thread). Timing and local errors do not establish causal
attribution across different input trajectories.

The attention benchmark reports three or four independent auto modes
(legacy lot-62, adaptive, adaptive A/A replica, and noncausal legacy with
rectangular staging), identical fixed groups A/A controls, native
AVX2/AVX512/NEON layouts, 12 fixed repetitions, initial and periodic
calibration, paired settled ratios, empirical noise and conditional
break-even. It tests both sides of the compact 262144-work boundary and
the panel half-query threshold. Diagnostic recheck interval is 9; production
remains 64. PyTorch default/math comparison uses nine samples per
supported mode, separately timed, not interleaved with Nim. The synthetic
LM benchmark compares forward inference and training with the same
accurateResidual gradient policy and twelve paired calls at 1/4/8 threads.
Neither benchmark gates correctness on timing.
