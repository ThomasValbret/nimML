# Lot 69 — small CPU projections and measured task counts

Campaigns 1562 and 1563 showed that precise K/V projections at model width
128 were still scalar. Splitting contiguous 512 × 256 projections lost all
42 comparisons with the same blocked kernel on one task. The new policy
remains opt-in. The public enum ordinals and the default `tgvLegacy` stay
unchanged.

```nim
let cfg = typedTransformerConfig(128, 4, 192, kvHeads = 2,
  forwardGemv = tgvAdaptive, accurateForwardAffine = true,
  accurateForwardNorm = true, accurateLoss = true)
```

## Kernels

Only homogeneous FP32 and FP64 row-by-matrix products with M = 1, K ≥ 8,
N ≥ 32 and unit column stride qualify for the lower 8,192-product threshold
in `tgvBlocked` and `tgvAdaptive`. The usual 16,384-product gate still applies
to other layouts and the other policies. Unsupported backends retain their
existing fallback. The general multi-vector path handles neighbouring sizes,
tails and signed row or input strides.

For a contiguous, precise [1,128] × [128,64] product, the caller goes
directly to one verified ISA kernel. This avoids constructing a worker
closure, preparing a task table or packing weights. All 64 lanes fit a
single success mask. Each K step broadcasts one scalar to independent
compensated accumulators. The lane order along K is fixed.

| Backend | FP64 lanes per vector | Vectors per broadcast | Output groups |
| --- | ---: | ---: | ---: |
| AVX2 + FMA | 4 | 2 | 8 |
| AVX-512 + FMA | 8 | 4 | 2 |
| AArch64 NEON | 2 | 4 | 8 |

FP32 operands widen before multiplication. The FP64 kernel accumulates the
explicit fused product residual. The fast store checks the rounded output
for finiteness. A failing vector stores its finite lanes individually and
leaves the others for exact scalar replay. No overread or alignment promise
is required. `lastTypedContractionStats().kv64Cells` counts attempted lanes.

## Choosing the task count

The scheduler applies to `tgvParallel` and `tgvAdaptive`. Up to 131,072
products stay local. Above that guard, the following grains bound the
number of candidates. A submission requires at least two grains.

| Layout or contract | Minimum products per task |
| --- | ---: |
| Non-unit column stride | 81,920 |
| Contiguous native FP32 | max(114,688, 8,192 × SIMD lanes) |
| Contiguous precise FP64 | 81,920 |
| Other contiguous FP32/64 | 98,304 |

The limit also respects the number of complete output groups, one 64-byte
line per task on average, the pool, scoped thread budget and the existing
32-task ceiling. Nested submissions stay serial. Each worker owns complete
dot products and writes four counters once. No temporary tensor or split
along K is involved.

1. Let the existing automatic ISA comparison finish first. A conservative
   initial count uses up to one, two or four tasks at the 393,216 and
   786,432 boundaries. A forced ISA still permits task selection.
2. On eligible calls try the distinct counts 1, 2, min(4, limit), limit.
   Warm each once, then measure three rounds in alternating order. Each
   call executes exactly one requested projection. This takes 8, 12 or 16
   successful calls per key. Wall time includes submission and join.
3. Starting at one task, admit a larger count only when its median and
   at least two paired measurements beat the incumbent by a factor above
   1.07. Replays, exceptions and invalid durations are excluded. Two
   failures abandon that key and retain the conservative count.
4. Reuse the choice for this calling thread, effective budget, type, product
   contract, geometry, strides, add mode, policy and verified ISA. Each
   thread has 256 fixed slots with up to 16 probes, no tensor references,
   eviction or shared lock. Saturation keeps the initial count for unseen
   keys. A change of load alone does not retrain an existing entry.

`lastTypedContractionStats().scheduling` reports the phase, limit, completed
steps, chosen count and trial time. `tileTasks` is the actual range count.

## Loss precision

`accurateLoss = true` independently enables FP64 row shifts, exponentials,
compensated sums, log1p and final summation for FP32 cross-entropy. The SUM
loss rounds once back to FP32. The optional mean still divides the public
SUM by the sample count. Native exponentials and the logit gradient remain
unchanged. Training pays for the additional exponentials, with no second
tensor or extra pass over logits. The flag is available on
`crossEntropyLogitsRaw`, `typedCrossEntropy` and `typedTransformerConfig`.
Version 1 checkpoints persist it and default to false when absent. FP64
arithmetic and inference are unchanged by this option.

## Campaign 1564

The 17 commands include release, scalar, bounds, FMA, sanitizer, MLP,
normalization and model checks. The `lot69-trace` command extends the
existing operator trace with independent Decimal85 cross-entropy calculated
from the actual model logits. It qualifies the FP32 rounding on the frozen
cases and preserves the single-thread PyTorch comparison when available.

Run each mode with `bash tools/bench_ordered_attention.sh MODE SEED`.
Seeds 17 and 43 traverse budgets 1/2/4/8 in opposite orders. Keep the CPU
quiet and use Omnitest proof depth 3 for the raw CSV and JSON reports.

| Mode | Work per seed |
| --- | --- |
| `lot69-gemv` | 96 pool timings and 13,248 contraction samples per supported fixed ISA. The 23 shapes include the two threshold regions, strided controls, odd tails and M > 1. |
| `lot69-lm` | 9,432 uninstrumented prefill/decode samples. The d512 precise FP32 case at two threads and prefix 8 has 24 paired repetitions. |
| `lot69-profile` | 9,216 instrumented samples with stage counts, task totals, selected-kernel coverage and tuning state. |

The six arms are legacy, the lot 68 adaptive policy, blocked SIMD, tuned
scheduling with the single-vector kernel, then two replicas of the lot 69
adaptive policy. A benchmark-only switch reproduces the old admission and
task rules in the same binary. Blocked-only keeps the historical matrix
scheduler at and above 1,048,576 products. Balanced positions repeat every
six rounds. The microbenchmark records warm and measured scheduler trials.
The reporter independently reconstructs the vote and checks the chosen
count. The LM benchmark uses separate fresh processes per width and product
contract and three warm rounds before timing. Each session checks prefill
and all four decode logits bitwise.

Report medians of paired reference time divided by the average of both
adaptive replicas. Compare against both legacy and lot 68, by width, seed,
contract and budget. Use the duplicate-arm variation to interpret small
differences. Profiling times include nested work. Only the uninstrumented
binary measures speed. These are short synthetic sequences. Long generation,
training throughput and a default policy change require separate evidence.
