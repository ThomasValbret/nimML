# Lot 57 — Online CPU dispatch, residual normalization and FP64 bias trace

## Goal and compatibility

Lot 56's synthetic attention proxy selected AVX-512 in all 48 target VPS
backward configurations, even though explicit AVX2 won all 24 FP32
configurations. Its separate contraction benchmarks also disagreed by
product policy. This lot replaces that proxy, not the numerical kernels.

Historical tensor dtype, ordered accumulation, scalar replay, forward,
checkpoint ordinals, and four product policies are retained. The ISA
changes are confined to already qualified ordered backward and
homogeneous strict contraction kernels. No new assembly instructions,
hardware requirement, model parameter mutation, tensor promotion, global
compiler ISA flags, or automatic package installs.

## Real-call selector

- Only automatic x86 contexts when validated AVX-512 and AVX2 are
  available; explicit backends, forced builds, scalar/phase ablations,
  NEON and portable fallback remain authoritative.
- Backward attention: true width 64/128, contiguous upstream feature,
  visible span >= 16, estimated work >= 65,536. Key includes dtype,
  accumulation, batch, heads/groups, queries/keys, key/value widths,
  starting position, causal/window mask, all three upstream outer
  strides and configured parallel capacity. Contractions: homogeneous
  strict tiles, work >= 65,536; separate key for dtype, rounded vs
  precise product, M/K/N, four operand strides, add vs overwrite and
  parallel capacity. Other paths remain unchanged.
- The first eight successful *actual* invocations of each exact key
  warm AVX-512 then AVX2, then use three alternating AVX2/AVX512 pairs
  (AB/BA/AB). Each invocation returns its own real result; no extra VJP,
  tensor, synthetic loop, or worker submission is created to tune.
  Timing includes the actual kernel traversal, tails and scheduling;
  backward also includes final finite checks. It excludes setup/
  allocation before the timer.
- Select AVX2 only when at least two of three paired samples AND the
  medians indicate a >5% advantage. Otherwise retain AVX-512. Two
  rejected/replayed/cancelled trials abandon that key to the baseline.
  No timing after settlement or abandonment. The measured samples,
  phase and count are available from the last-operation stats.
- Fixed 256-entry exact-key, open-addressed, thread-local cache shared
  by the two operations; no heap allocation, shared lock, floating
  atomic updates or eviction. A full table leaves new shapes at
  baseline rather than repeatedly calibrating. An initiating thread
  learns independently, including on a heterogeneous or noisy host;
  the selected ISA is not a permanent CPU model rule. Varying shape,
  cache residency, scale/input distribution, SMT or load may prevent
  a stable speed advantage. Explicit execution contexts remain the
  reproducible way to fix ISA. This is intentionally a small bounded
  policy, not an autotuner promising the fastest ISA for every call.

## Residual projection — opt-in, not a global precision change

```nim
let cfg = typedTransformerConfig(256,4,384,kvHeads=2,
  gradientAccumulation=tgaCompensated, gradientProducts=tgpNormResidual)
# tgpAccurateResidual additionally selects precise affine products.
```

The two new values append to the existing checkpoint enum (the previous
four ordinals remain unchanged). The raw norm API accepts
`typedNormBackwardAccurate(cache, dy, residualProjection=true)`.
It retains high and low components of each compensated mean:
`hi = total / n`, `lo = (fma(-hi, n, total) + correction) / n`.
It also retains the low projection through the final multiplication.
FP64 FMA is explicit, not implicit compiler contraction. The working
state remains O(features), with no full-size promoted tensor; the
same cached xhat/inverse standard deviation, output dtype and fallback
remain in use. The original accurate policy is the default.

For frozen xhat=0, invStd=1, gamma=1, upstream [1+ulp,1,1],
the correct VJP is [2*ulp/3,-ulp/3,-ulp/3]. The old same-dtype
projection loses the small component; the residual mode recovers
-3.973643e-8 FP32 and -7.401486830834377e-17 FP64 (FP64 all three
coefficients within one ULP of the correctly rounded rational result).
Standalone LayerNorm/BatchNorm checks include strided, fixed-stat and
subnormal cases. Existing tolerances/fixtures are unchanged.

Local, matched 1,950 gradient coefficients per dtype (same Decimal85
fixtures as lot 56, three small language models):

| Policy | FP32 MAE | FP32 max | FP64 MAE | FP64 max |
|---|---:|---:|---:|---:|
| tgpRounded | 8.41251e-8 | 1.52403e-6 | 2.07353e-16 | 3.33067e-15 |
| tgpNormOnly | 7.30025e-8 | 1.29714e-6 | 1.97930e-16 | 2.88658e-15 |
| tgpNormResidual | 7.30025e-8 | 1.29714e-6 | 1.98458e-16 | 3.33067e-15 |
| tgpAccurate | 7.66919e-8 | 1.10680e-6 | 2.01792e-16 | 3.55271e-15 |
| tgpAccurateResidual | 7.66919e-8 | 1.10680e-6 | 2.03402e-16 | 3.55271e-15 |

The residual ablation is not a universal improvement. The four
historical policies and native-accumulated gradients and logits were
bit-identical to matched lot56 VPS observations in the local release
test. No default changes are justified.

## Frozen affine-bias trace

Optional `captureBiasAdjoints=true` on `accumulateLanguageLoss` records
owned per-affine bias upstream snapshots (diagnostic allocation, not
enabled in normal training). No trace is returned for rejected batches.
The test records these snapshots in existing release observations for
the six FP64 policies, including tied/staged contributions if present.
Recompute the trace independently:

```sh
bash tools/run_typed_transformer.sh release
python3 tools/ordered_attention_bench_report.py \
  build/typed-transformer/release/observations.json \
  build/typed-transformer/release/bias-trace.json --bias-trace
```

Decimal85 sums of exact binary64 snapshot values separate
`observed bias - exact frozen sum` (local reduction) from
`exact frozen sum - published Decimal reference` (inherited error plus
reference's binary64 rounding). On the local host all 852 inspected
bias coefficients (six policies/three fixtures) were correctly rounded
from their frozen inputs. For b0.o.b[1] of gqa_tied_rope_window, using
tgpNormOnly, the signed local error is -8.67e-18 while the inherited
difference is -2.82e-15. It is not evidence that LayerNorm, softmax,
GELU, RoPE or any particular preceding operator is solely responsible.
This trace narrows the next investigation; it is not yet a full
forward/VJP intermediate trace.

## Campaign

```sh
bash tools/run_typed_attention.sh release
bash tools/run_typed_transformer.sh release
bash tools/run_typed_norm_logits.sh release
bash tools/bench_ordered_attention.sh lot57
```

The tuning benchmark matches lot56's 288-group x86 grid: 1/2/4/8
threads, D64/D128, MQA/GQA/MHA and three contraction shapes. It warms
each exact key eight times with interleaved competing backends, then
reports five settled paired timings, actual ISA, cells, chunks, scratch,
raw timing pairs and auto/best explicit ratio. The report independently
checks the selection rule from the timing pairs. No wall-clock speed gate.
Optional installed PyTorch CPU SDPA math backward is measured with the
same inputs/dtype/thread count and saved forward, not claimed to be a
full training or peak-memory comparison. No dependency is installed.

A second synthetic LM performance grid uses two blocks, d=256, 4 query
heads / 2 KV heads, hidden=384, 32 tokens, vocab=128 and tied embedding;
both dtypes, six policies, 1/4 threads, two warmups and three alternating
samples. Timings include forward, backward and transactional gradient
commit, but exclude optimizer update, model creation and parameter
storage. Lifetime allocation-accounted training peak, not RSS, is
reported. Identical forward logits and accepted gradients are checked;
there is no large Decimal oracle, so this is not evidence of numeric
superiority for larger models.

Remaining work: qualify selection and optional Torch on the target
VPS, trace upstream FP64 errors further (separate frozen norm/activation,
attention and logits VJPs from inherited forward errors), and consider
deterministic MQA intra-group parallelism. No new MQA decomposition is
included: a naive split requires shared dQ, reorders compensated sums
or multiplies correction buffers/scratch. Do not trade gradient
precision or memory bounds for speculative speed.
