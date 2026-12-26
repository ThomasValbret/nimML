# Lot 58 — CPU attention backward: bounded query/key ownership

## Problem and compatibility

The ordered backward of lots 55–57 gives each worker whole (batch, KV-head)
groups. This preserves gradient order, but MQA exposes only one task per
batch and GQA often exposes fewer tasks than the thread budget. The forward
path and the pre-existing FP32/FP64 formulas, rounding and gradient policies
are unchanged. Legacy layers are unchanged.

`typedAttentionConfig(backwardSchedule=tbsAuto, backwardScratchBytes=0)`
is the default. `tbsGroups` selects the original group-owned path;
`tbsSplit` requests intra-group ownership (including diagnostic one-thread
runs). A request cannot override ISA availability, feature-stride support,
the nested-pool restriction or memory limits. `backwardScratchBytes=0`
uses the built-in 4 MiB maximum staging payload; positive values lower
that maximum and negative values are rejected. The Transformer uses auto
through its existing attention configuration; its checkpoint format is
unchanged.

## Exact decomposition

Each wave consists of consecutive complete 64-key tiles plus the final
tail. One row owner calculates its saved-output delta once, reconstructs
each visible probability and score adjoint once, and updates dQ in
increasing key order. Stage only p and ds for the current wave, zero the
masked probabilities, and never read ds if p == 0. Query position mirroring
balances the causal triangle without changing any element's sum order.

After a synchronous pool barrier, one key owner reduces dK and dV in
ascending query-head then query-position order. C kernels keep each
feature-vector's sum and Neumaier correction in registers and finalize
the key once. Head/token strides of the upstream gradient are passed
directly (including token-major views and unaligned base offsets).
Nonunit feature strides, scalar/unsupported backends and explicit
script isolation modes keep the group path. The second barrier makes
staging reusable. No atomic floating-point updates, tree reductions,
unordered partial-gradient merges or duplicate score/exp evaluations.

Runtime dispatch uses separate strict AVX2, AVX-512 and AArch64 NEON
query/KV kernels. Full vector groups use independent features as lanes;
the scalar remainder preserves the original product and addition order.
The old group kernel retains its feature-major dV loop except for the
measured favorable candidates: native FP64 width 64 on x86 AVX2/512 and
compensated FP32 width 128 on AVX-512. These use contiguous key-major dV
updates, with no change to any individual feature's contribution order.
No global ISA flag, FMA, fast-math, approximate exp or precision reduction.
Local object disassembly was checked for FMA instructions. The NEON path
requires native CI qualification; x86 local tests do not establish ARM
performance.

## Bounded memory and fallback

Let R = B × H × Tq and S = wave slots (integer number of logical key
tiles, possibly with an unused tail). The staging payload is 2 × R × S
× sizeof(dtype), capped at 4 MiB independently of Tk; there is one
aligned, allocator-accounted allocation before launching workers.
Choose S by division before multiplication, also respecting available
ExecutionContext memory after gradient outputs, dQ corrections and
deltas. If one tile cannot fit or a concurrent reservation fails, use
the original group path. Compensated split uses full dQ correction
only, no dK/dV correction arrays; baseline retains one correction tile
per KV group. Memory accounting is allocator payload + alignment,
not RSS or all Nim runtime metadata. Numerical or memory failure never
exposes partial gradients. Scalar fallback and nested pool calls do
not use split staging.

## Real-call scheduling

Auto considers split only when at least two threads are available,
KV groups occupy at most half the capacity, rows >= 4 × capacity,
estimated work >= 1e6, and the visible span is substantial
(at least 32 and at least a quarter of the keys). These are admission
heuristics, not speed guarantees. A 128-entry non-evicting TLS cache
keys exact geometry, dtype, accumulation, mask, upstream strides,
capacity, wave slots and baseline ISA/tuning permission.

The first 8 *real* VJPs are two warmups followed by three alternating
group/split pairs. No extra inference or gradient run is executed.
Choose split only if its median is more than 10% faster by the
ratio comparison and it wins the same margin in at least two pairs.
Otherwise retain groups. Failures/replays do not count as successful
samples; two failed trials abandon the key, full cache retains groups.
The baseline ISA is held fixed during schedule trials. After settling,
the existing separate ISA tuner uses a distinct key for the actual
group or split wave size. Explicit schedules bypass schedule
calibration, explicit ISA selection remains respected. Selection is
timing dependent but the arithmetic is order-equivalent.

`lastTypedAttentionBackwardStats()` adds actual schedule, schedule
trial samples/phase/completed, staging bytes, waves, query/KV closure
invocations, KV key-owner kernel counts and split phase wall times.
The historical update tile counts refer to query tiles on split;
KV key counts are separate. Phase timing includes pool barriers,
not a pure microkernel duration. Worker chunks count actual closure
invocations, not unique threads. Split candidates can lose because of
scratch traffic, synchronization, cache topology or CPU contention;
qualification records losses as well as wins.

## Qualification

- Existing Decimal85 and historical precision policy witnesses;
  new exact same-ISA bitwise gradient comparisons for both native and
  compensated modes, MQA/GQA/MHA, batch > 1, asymmetric lengths,
  causal suffix and window, noncausal masks, odd widths, multiple
  waves, dense/token-major/nonunit feature strides, 1/4/8 threads.
- Exact cancellations across tiles and shared heads, zero probability
  suppressing overflowing dP, score replay, nonfinite gradient
  rejection and successful retry, memory cap and rollback.
- Explicit scheduling and stable sample-selection rule; no hard speed
  gate on shared CI runners.
- `bash tools/bench_ordered_attention.sh lot58`: paired group/split/auto
  cached backward with 1/2/4/8 threads, FP32/64, 128/512 tokens and
  bounded 1024-token MQA; explicit available ISA controls at width 128
  in both gradient policies. Alternate measured schedules after
  warmup; validate all gradients and geometry/counts on every sample.
  The Python report independently checks the schedule decision,
  scratch/wave bounds, and pair completeness. Optional installed
  PyTorch compares default SDPA policy and forced math SDPA on CPU;
  different saved-forward caches, actual default kernel not traced,
  no installation or fabricated result if unavailable. Warm backward
  only; not an end-to-end training or RSS comparison.

Local exploratory microkernel measurements were noisy on the shared
EPYC 9V74 host; do not infer a general speedup or a PyTorch victory
from them. The real-call tuner deliberately keeps the group path if
split fails its margin. Omnitest raw samples and native ARM CI are the
remaining platform evidence.

### Local receipt (25 December 2026)

On the shared EPYC 9V74, Nim 2.4.0, GCC, 9 logical CPUs available:
162 schedule groups × 5 samples = 810 measured backward calls,
plus warmups, in 185 seconds wall including report generation
(no PyTorch installed). All sample gradient checks, wave/cap counts
and schedule decisions passed. Peak staging payload 4,194,304 bytes;
up to 16 waves (FP64 1024-token MQA). Among the 22 auto-admitted
geometries in the automatic-backend grid, 11 settled on split, but
only 8 explicit split medians beat their group counterpart in the
subsequent measurement; median group/split ratio 0.963 and group/auto
0.965. Illustrative FP32 8-thread MQA: 128 tokens 9.17→5.13 ms and
512 tokens 173.37→97.74 ms; FP64 4-thread 1024 tokens 312.14→411.35 ms,
so auto retained groups. These are exploratory wall timings in a
contended VM (qualification jobs were concurrently running);
they establish exercised mechanisms and mixed performance, not a
general improvement. Campaign 1552 will repeat the same grid on VPS
with available PyTorch and emit the raw CSV and validated JSON.

# Lot 59 — packed key pairs, ordered SIMD and three-arm calibration

## Data layout and ownership

`typedAttentionConfig(backwardLayout=tblAuto)` is the default. `tblRows`
retains the lot-58 row-major wave. `tblPairs` packs the same logical wave
into consecutive `[rows,2]` panels, one panel per pair of adjacent keys.
An odd last allocated slot is `[rows,1]`. There is no padding, and the
payload, maximum 4 MiB, and number of waves are unchanged. In a split
wave, the producer constructs up to 64 probabilities and score adjoints
in thread-local stack arrays, updates dQ in the original order, then
packs the weights into panels. Only probabilities of masked keys are
initialized; zero-probability adjoints are never read.

Each KV worker owns one pair of keys (or the final singleton), with
separate sums/corrections for each key. AVX2, AVX-512 and AArch64 NEON
kernels share the contiguous Q/upstream source vector load for both keys.
Each key follows the same head/query order, including scalar feature
tails, within the union of the two causal/window intervals. A zero
probability skips its product and adjoint independently. The final
singleton uses the existing one-key kernel. There are no concurrent
writes to either key's output, and no new floating-point reductions.
Both weights and adjoints remain in the configured FP32 or FP64; no
FMA, approximate exp, or fast-math. Packing is producer work, not free.

Explicit `tbsSplit` with `tblAuto` retains the historical row layout;
use `tblPairs` to explicitly request the new path. Both layouts obey
all lot-58 split safety/cap/fallback constraints. Auto is a real-call
comparison, not a CPU-brand heuristic. For eligible splits with
Tk >= 128 and Dk,Dv >= 64 and available pair kernel, `tblAuto` measures
three arms: whole groups, split/rows, split/pairs. One warmup per arm,
then three Latin-square rounds (12 actual successful VJPs total).
No extra VJP is performed. Either split must beat groups by a ratio of
1.10 in the medians and at least two rounds; pairs must additionally
beat rows by 1.05 if rows qualify. Ties favor the simpler path. Fixed
layout or smaller geometries use the original eight-call two-arm test.
Cache keys distinguish the layout candidate set, dtype, ISA, shape,
mask, strides, threads and wave size. The separate post-settlement
ISA tuner distinguishes row and pair layouts; it is not a joint
exhaustive search, and a later ISA choice may alter relative speeds.
Two failed trials abandon the cache entry; no further sampling on a
full TLS cache. No changes to the forward path or Transformer format.

Telemetry: `layout`, `kvPairs` and `kvSingles` report actual ownership
(`2*kvPairs+kvSingles == B*KVheads*Tk` when split);
`scheduleTuning.arms`, `chosenLayout`, `pairNs` record the candidate
set and raw samples (`splitNs` is the row-arm times for three-way
calibration). Group fallback reports rows and zero KV-owner calls.

## Qualification

`bash tools/bench_ordered_attention.sh lot59` tests fixed, detected ISA
contexts and four arms (groups, rows, pairs, auto), FP32/64, native and
compensated accumulation, 64/128 feature widths, 128/512/1024 contexts,
1/4/8 threads, MQA/GQA and MHA control. It checks dQ/dK/dV bit patterns
on every sample on all architectures, exact visible score/dP counts,
identical staging payload/waves, ownership counts, and calibration
selection independently in the Python report. Five interleaved measured
rounds follow 12 warm calls. The raw CSV and summary are proof-depth 3
artifacts. Timings are not assertions; the row versus pair comparison
measures the combined layout+kernel change (not separate causal
contributions). Phase times include barriers, not hardware counter
measurements. ARM performance and production-host performance require
native qualification; no claim based on x86 emulation. The lot-58
benchmark explicitly retains row staging for historical reproducibility.

## Lot 60: joint dispatch and bounded native tails

The fully automatic, dense three-layout geometry now tunes the complete VJP
(schedule, layout and, where permitted, AVX2 versus AVX512) as a single choice.
Fixed ISA, layout or schedule requests retain their explicit semantics. A
bounded thread-local table holds at most 128 geometries; scratch limits,
strides, accumulation, masks, tail policy and recheck interval isolate keys.
Cold calibration uses one warmup and five rotating measured rounds per arm:
18 requested calls on a single native ISA, 36 with both x86 ISAs. The median
of paired ratios rejects two outlying rounds; a split must beat the group
baseline by 10%, and a competing incumbent by 5%. Timings include staging
allocation, computation, synchronization and final finite checks. No extra
VJP, global ISA flag, gradient or speculative result is produced.

By default, after 64 successful settled calls a cyclic challenger is compared
to the incumbent over two warmups and three paired rounds (eight requested
calls); the same hysteresis applies. An unsuccessful/replayed trial is not
a sample, and two failures abandon the key (initially groups; otherwise the
last accepted incumbent). The bounded table falls back safely when full.
`backwardRecheckCalls=-1` disables the periodic challenger;
`backwardTuning=tbtLegacy` selects the preceding independent calibration
as an experimental control, not a second production default. Small/non-dense
geometries outside the existing three-arm admission retain the old policy.
`lastTypedAttentionBackwardStats().jointTuning` exposes arm identity, phase,
samples, chosen arm and rechecks.

For dense backward score and dP tails of width 64/128, 128-bit native
transpose microkernels replace scalar remainder loops (SSE2 on x86-64,
NEON-width vectors on AArch64). Inactive lanes reuse a valid row; no padding,
overread, reassociation or contraction is allowed. Overflow replays the
existing scaled-dot scalar path. The historical scalar counters still count
remainder keys; scoreTailKeys/dpTailKeys identify the successful native
subset. `backwardScalarTails=true` is the diagnostic scalar-tail control.
Forward arithmetic is unchanged.

Campaign 1554 measures 18 FP32/FP64 geometries, including 31/65/127/128/257/
512/1024 causal tokens, MHA/GQA/MQA and 1/4/8 threads. It retains all 36 cold
and 25 stream calls of three auto policies (historical scalar tails, historical native tails, joint native tails), and nine alternating measurements
of each explicit native ISA/groups/rows/pairs and scalar-tail group control.
The diagnostic recheck period is nine calls (production 64), deliberately
including exploration overhead in the stream. PyTorch default versus forced
math SDPA uses nine measurements on the same saved-forward VJP geometry,
separately timed; it does not prove which kernel PyTorch chose. The Decimal85
stage trace compares captured affine output adjoints against an independent
unrounded reference and separates cross-entropy local error from forward
propagation using the observed binary64 logits. Other stage differences do
not establish local operator causality. No throughput threshold is used as
a correctness gate.

## Lot 61: mask-aware staging, ordered delta, ranked challengers

Campaign 1554 (Omnitest run `run-20261226T020812-47ada30a47eb189d`)
validated all eight commands at the first attempt, with identical FP32/64
attention and Transformer observation hashes to campaign 1553. The native
tail control wins all 36 matched fixed comparisons (median 1.319x);
the joint/native stream versus the historical scalar-tail stream wins all
18 geometries (median 1.433x). At identical native tails the joint policy
alone is nearly neutral (median 1.002x on 12 eligible geometries).
PyTorch default/math SDPA, taking the faster median, is beaten on 17 of 18
saved-forward VJPs (median 3.391x); the FP64 31-token single-thread MHA
geometry is the exception. These are host-specific measurements, not
whole-model training speed or claims about a particular PyTorch kernel.

The split producer no longer clears unobservable masked probabilities.
Row staging stores only the active key interval; pair staging stores its
pair-aligned hull, zeroing only partner lanes outside that interval.
Entirely masked tile visits are skipped. The consumer already visits
exactly the corresponding single-key interval or two-key union. This
preserves the original accumulation order, wave cap, ownership, barrier,
stride handling and NaN/Inf checks. The `backwardDenseStaging=true`
diagnostic retains the historical full initialization and traversal.
`stagingProbabilityWrites` counts logical probability element stores
(including old row initialization), not cache misses, writeback traffic or
physical DRAM bytes; `producerTiles` and `producerEmptyTiles` count visits.
The allocation cap itself is unchanged. For bounds qualification,
`-d:nimmlAttentionPoisonStaging` fills both reused buffers with NaNs
before every wave, to expose any accidental masked read; it is not included
in performance builds.

For contiguous upstream rows with Dv=64/128, reuse the existing strict
native one-active-lane tail microkernel for delta = dot(dY,Y).
No reassociation, FMA, precision change or new ISA requirement is allowed;
nonfinite candidates replay the historical scaled dot. Noncontiguous
upstream rows and the diagnostic `backwardScalarDelta=true` retain the
scalar path; disabling native tails also disables this delta path.
`deltaNativeRows` and `deltaReplayRows` are separate telemetry, and a
replayed calibration trial is excluded. No forward arithmetic is modified.

The default joint calibration now orders challengers by median of cold
paired ratios, strongest initially observed alternatives first. A bounded
visited set ensures every nonincumbent is eventually challenged, rather
than permanently excluding an initially slow arm. Initial 18/36 calls,
eight calls per probe, hysteresis, failure fallback and the production
64-settled-call interval are unchanged. `tbtJointCyclic` retains lot-60
challenger order and `tbtLegacy` the independent tuner. Diagnostic
staging/delta/tuning configurations have separate calibration keys.

`bash tools/bench_ordered_attention.sh lot61` validates 24 FP32/64
geometries, including square causal 31 through 1024, rectangular and
noncausal masks, offset windows of 1/17, odd sizes, MQA/GQA/MHA and
1/4/8 threads. Nine rotating measurements after two warmups compare
fixed dense/sparse row and pair layouts and scalar/native group delta on
each admitted native ISA. Eight joint-eligible geometries compare three
auto policies over 36 initial and 34 stream calls with diagnostic recheck
interval 9, including at least two probes. The report independently checks
expected writes, tile counts, arm/probe coverage, ranking of the first
challenger, and bitwise VJP parity on every call. The same saved-forward
PyTorch comparison uses nine samples for the settled square auto subset.
The original lot-59/60 benchmark modes explicitly request their historical
staging, scalar delta and (where appropriate) cyclic joint policy.
The full CSV and derived summary are depth-3 proofs. No speed gate:
logical work reductions need not yield lower latency on every geometry,
and the new defaults still require native host performance qualification.

## Lot 62: bounded window panels and local FP64 attribution

Sparse traversal alone did not reduce the rectangular payload. With
`backwardStaging=tasAuto` (default), eligible native causal windowed split
backward uses compact panels when `min(Tq, window+1) <= Tq/2`. Each
key or adjacent-key pair reserves at most that many query slots per head;
the actual interval determines the head stride inside the panel. Q/dY
retain their original head stride. There is no prefix-table allocation.
Entirely masked key owners and waves are skipped. The final partial
wave is allocated without padding; an odd last key is a singleton.
Native AVX2/FMA, AVX-512/FMA and AArch64 NEON compact consumers reuse the
ordered row/pair arithmetic. Masked pair partners are initialized to
zero, and the zero-probability derivative guard remains in effect.
Start/end wave handling preserves dQ delta and compensation.
The existing 4 MiB payload cap and context-memory admission still
apply; allocation failure or unsupported/strided execution uses the
established group path. Forced `tasCompact` selects compact panels for
any positive causal window when feasible; `tasRectangular` preserves
the previous sparse split storage and tuning key. Dense diagnostic
staging takes precedence. Auto may admit underfilled group workloads
with at least 262144 estimated operations for narrow compact windows;
all candidates are measured with the existing paired tuner.

Noncausal full-span split gets a separate unmasked producer loop
with direct row writes or pair transpose; no arithmetic or precision
policy changes. `compactStaging`, `fullSpanStaging` and
`kvSkippedKeys` describe actual selected paths, not requested paths.
`stagingBytes` measures allocated payload, not total memory or DRAM traffic.

The two `lot62-f32` and `lot62-f64` benchmark modes each qualify
14 geometries with native fixed ISA and old/new auto controls, including
suffix windows of 1/17/65, Q/K up to 1024/2049, noncausal rows/pairs,
odd lengths and 1/4/8 threads. They independently check exact staging
bytes, waves, skipped key owners, visible writes, tile counts, arm
coverage and VJP bit parity. Nine matched fixed samples and cold/stream
auto traces include actual probes; Torch default/math SDPA is measured
separately on the same saved-forward geometry, explicit boolean masks
for suffix windows and non-square causal cases. No timing gate.
The diagnostic `lot62-trace` compiles the Transformer qualification
with `-d:nimmlOperatorTrace`. It snapshots actual FP64 upstream/cached
inputs and outputs of norm, activation, two/three-term residual and
attention VJPs for all six gradient product policies. Decimal85
evaluates the implemented formulas on frozen binary64 inputs; attention
also compares with freshly recomputed softmax using the same Q/K/V and
scale to decompose local vs saved-forward-cache error. These are not
end-to-end inherited errors from earlier layers. Full-chain affine bias
stage and bias reduction diagnostics are retained separately. No snapshot
code is executed in production builds; no gradient formula was changed.
