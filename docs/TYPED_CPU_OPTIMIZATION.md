# Lot 51-CPU — strict floating-point CPU optimization

This single optimization lot combines the previously proposed optimizer and
contraction work (51C/51D). Layer normalization and logits losses are separate
functional work, not part of this performance patch. No implicit precision
promotion/demotion, relaxed arithmetic, or replacement of the legacy model API.

## Optimizer

The previous reference performed repeated dtype dispatch, float conversion and
buffer lookup for each coefficient, twice (global preflight then commit).
The homogeneous storage/master/gradient/state/compute FP32 or FP64 case now
dispatches one pointer kernel per eligible owner, with one ISA selection per
step. Complete vectors use AVX2, AVX-512 or AArch64 NEON; the tail uses exact
typed scalar arithmetic. Owners below 32 coefficients, all mixed/compact
owners, unsupported CPUs/compilers and forced scalar stay on the original
Nim reference. SVE detection still resolves to NEON under the existing
dispatch contract; no unqualified SVE kernel is advertised.

SGD (with/without momentum) and AdamW keep the same operand rounding, separate
multiply/add, correction denominators, and division order. No FMA or fast-math.
Preflight verifies finite intermediate/rounded values for **all** owners before
commit; commit repeats the exact expressions without redundant validation.
No tensor-sized scratch or additional tensors, no mutation on a late failure.
Storage remains aliased to master only where the existing owner contract
permits it. The exclusive synchronous ownership requirement is unchanged.
The kernel count in `lastTypedStepStats` includes the native kernel's scalar
tail, counts only successfully preflighted owners, and is not a count of
actual vector lanes or a promise of successful commit.

## Strict contraction

For homogeneous FP32/64 products, accumulation and output, eligible work
(>= 16,384 scalar products, K >= 8, a complete lane group) uses a four-row
register tile. Each loaded vector is reused across four independent output
rows/columns; the accumulator and correction remain live over the **entire**
K sequence, with no horizontal reduction, reassociation, FMA, or packed
full-size copy. The prior ordered/compact route remains for tiny, mixed,
widened and unsupported operations. Negative or zero strides are valid
under the existing checked-view contract. Nonfinite SIMD lanes are not
written; the original scalar path replays them (including add-mode initial
destination and scaled overflow recovery). Complete groups only, scalar
tails; no tensor-sized scratch.

Independent complete-K output tiles can use the existing context pool.
Conservative policy: >= 1,048,576 scalar products before considering parallel
execution, about 262,144 products per logical task, limited by available
budget, <= 32 tasks and the number of tile groups. If the outer axis is
small the inner lane groups can be partitioned instead. No splitting K,
nested pool submissions, concurrent accumulation into the same output cell
or worker-side tensor allocation. The caller collects per-task counters
after the join, using a fixed bounded stack array. `tileTasks` describes
logical ranges (0 for old path, 1 for serial new path), not actual CPU
occupancy. Thresholds are conservative work heuristics, not an autotuned
latency model. Current ARM runtime selection uses NEON even on SVE-capable
hardware until a separately qualified SVE implementation exists.

## Qualification

Exact prior source: lot 51A candidate
`ab778ce82db751f2e1f3ed5c959fdf16232dc9c9`; all 205 source blobs in the
local comparison tree verified against GitHub. All four local profiles
release, bounds, ASan/UBSan (existing exclusions for leak/null), forced
scalar pass these three suites:

- typed optimizer: all 64 mixed precision combinations per optimizer;
  224 additional exact trajectory comparisons per profile (five successive
  snapshots each), SGD plain/momentum and AdamW, tails around vector widths,
  signed zero/subnormal, forced ISA, frozen/tied, restore, late-owner
  nonfinite/finite-overflow rollback, compact fallback, zero step allocations.
- precision primitives: existing exhaustive compact and mixed products,
  strict FP32/64 bitwise per-cell equivalence on one and four threads,
  transpose/negative/broadcast strides, add, special-value replay, partial
  register tiles and inner-axis partitions, no new destination allocations.
- MLP: all 3,794 values per dtype per profile have precisely the same
  receipt as lot 51A. Max absolute error Decimal75 2.2898349882893854e-16
  FP64, 1.1203324512543134e-7 FP32. Receipt SHA256 equals
  `032aa885b990e84194ba66c5fa479682cc0c4b52d10906718b92cd810eb81637`.

Actual native ARM and matched PyTorch rerun are remote qualifications, not
inferred from the x86 results. No ARM performance promise.

## Same-host before/after

[CSV with per-group warm samples, medians and ranges](benchmarks/precision-lot51cpu-local.csv).
AMD EPYC 9V74, shared amd64 environment, Nim 2.4.0, GCC, release -O3, same
updated benchmark harness against the verified lot 51A source and this lot.
Two process runs for each variant, order prior/new then new/prior, no
concurrent compilation/tests; first and warmup excluded, 10 warm samples per
variant/group (1,280 warm observations, 1,792 total recorded rows including
cold/warmup, 64 matched groups). Each total is the median of paired
forward+backward+step samples, not the sum of separate medians. CPU times
include public API overhead and separate transactional validation. Results
are measurements, not hard speed gates on shared CI runners.

Representative backendAuto, manual mode:

| Batch / in-hidden-out | dtype / threads | old total ms | new total ms | speedup | old step ms | new step ms |
|---|---|---:|---:|---:|---:|---:|
| 32 / 128-128-64 | FP32 / 1 | 4.1232 | 1.8341 | 2.25x | 2.2237 | 0.0763 |
| 32 / 128-128-64 | FP64 / 1 | 4.2122 | 1.7013 | 2.48x | 2.2276 | 0.1570 |
| 64 / 256-256-128 | FP32 / 4 | 21.8628 | 6.7615 | 3.23x | 9.0254 | 0.2724 |
| 64 / 256-256-128 | FP64 / 4 | 25.7509 | 9.2202 | 2.79x | 9.9251 | 0.7139 |

At the last shape, F+B falls from 12.4348 to 6.5267 ms (FP32) and 15.2872
to 8.4831 ms (FP64); step speeds up by 33.14x and 13.90x respectively.
The largest F64 step is still roughly twice as slow as F32; avoid claiming
FP64 has no cost. All step tensor-allocation counts remain 0. Tiny shapes
gain much less and medium F64 F+B can regress in this shared-host sample
(e.g. 0.3475 to 0.4151 ms, one thread), while whole training improves.
No universal speed or PyTorch dominance claim. The actual matched Torch CPU
workflow now tests four shapes and five warm samples per configuration and
prints explicit per-phase ratios; prior-run Torch numbers are not compared
to unrelated host measurements. New performance conclusions depend on
qualification on the deployment hardware, with no relaxation of the strict
path.

## Next

51B stable normalization and logits losses remain separate. Further
contraction work should profile larger matrices, transposed gradients, cache
blocking/packing and architecture-specific dispatch thresholds, with strict
reference retained. A potentially faster configurable non-strict policy
requires its own explicit error contract rather than a silent change to this
one. Mixed/half training and SVE specialization remain pending.

## VPS qualification (25 December 2026)

The published [1541 receipt](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261225T071945-c2e542a998d92c0b/report.md)
(7/7 units) and [1542 receipt](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261225T082901-39a79e985231df6b/report.md)
(14/14 units) report the same CPU model AMD EPYC 9354P, eight logical
CPUs, Nim 2.4.2 and GCC 16.2.0. Matching dtype, mode, requested backend,
thread count and shape, there are 48 comparable groups (144 old and
240 comparable new warm samples; 320 new warm samples total). Per group
the median of paired forward+backward+step is compared, not the sum of
independent medians. These are separate campaign runs, not interleaved
A/B trials; CPU contention and measurement variation remain possible.

| Manual auto, batch / dimensions / threads | old total ms | new total ms | speedup | step speedup |
|---|---:|---:|---:|---:|
| FP32, 32 / 128-128-64 / 1 | 2.6100 | 1.1578 | 2.25x | 27.17x |
| FP64, 32 / 128-128-64 / 1 | 2.7754 | 1.3128 | 2.11x | 12.93x |
| FP32, 32 / 128-128-64 / 4 | 2.6818 | 1.3024 | 2.06x | 27.37x |
| FP64, 32 / 128-128-64 / 4 | 2.7698 | 1.3292 | 2.08x | 12.17x |

Median speedup across all 48 matched configurations: 1.23x; 31 improved,
17 regressed, range 0.69–2.86x. A tiny manual forced-scalar FP32 case
regressed 0.0724→0.1049 ms. This argues for small-shape/forced-scalar
threshold profiling, not universal acceleration. New-only batch64,
256-256-128, manual auto, four threads: FP32 4.3742 ms total/0.5445 ms
step; FP64 5.5165 ms total/1.0408 ms step, using AVX512+FMA dispatch.
No old VPS group at that shape, hence no VPS speedup claim there.
All 320 new warm samples report zero tensor allocations in the optimizer
step. [1543](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261225T084016-56b7b2959e3cf9eb/report.md)
passes 5/5 after the scoped no-contraction correction; GitHub
[general CI](https://github.com/ThomasValbret/nimML/actions/runs/51756252290)
and [PyTorch reference](https://github.com/ThomasValbret/nimML/actions/runs/51756252276)
both passed on that corrected SHA. The VPS benchmark is from the earlier
1542 SHA, not a fresh 1543 timing run. The fixes did not remeasure every
performance scenario; none of these numbers are a comparison against
unpaired PyTorch hosts.
