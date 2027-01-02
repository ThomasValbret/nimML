# Paired decoder latency campaign — lot 109

Lots 106–108 reduced the number of commands and temporary allocations.
This campaign measures the actual host-observed latency on one runner
instead of assuming that fewer commands guarantee faster execution.
No library runtime code changes in lot 109.

## Workloads

Two seeded, untrained LlamaForCausalLM models are created by Transformers
4.55.4, written to FP32 SafeTensors and reloaded by every worker. Both
use GQA, classic RoPE, RMSNorm and SwiGLU. The small model has D=128,
2 layers, Hq/Hkv=4/2, FFN=256, vocab=512. The medium model has D=256,
4 layers, Hq/Hkv=8/2, FFN=512, vocab=1024. The four workloads are
B=1/T=16 and B=1/T=128 for small; B=1/T=64 and B=2/T=64 for medium.
After prefill each sequence performs four greedy selection + decode
steps. These are larger controlled fixtures, not production-scale LLMs
or pretrained language models.

## Method

The exact merged engine commits for 106, 107 and 108 are checked out
separately. The same worker source is compiled with Nim 2.4.0, release,
O3 C, atomicArc and isolated nimcache. SHA256 identities are recorded.
Each engine is tested with the optional allocation cache off/on (16 MiB
limit, 128 idle entries), and PyTorch CPU eager FP32 with two threads
provides a reference. Both PoCL and PyTorch workers inherit the same
two allowed logical CPUs. These CPUs are not exclusive physical cores.
For every workload, three interleaved rounds each run all seven
participants sequentially with rotated/reversed order. Each invocation
uses two warmup sequences followed by three measured sequences:
nine prefill samples and 36 greedy+decode samples per participant/workload.
All raw samples, schedules, model hashes and receipts are kept.

The native plain measurements use ordinary, unprofiled synchronous
contexts. Prefill times resident token input -> all logits with a
preallocated, reset fixed KV cache. Greedy+decode includes argmax on
device, release of previous logits, and decode of the selected token
until logits are ready. Explicit observation downloads and final output
cleanup occur outside the timer. PyTorch performs CPU eager forward
with its dynamic KV cache; initial allocation is included in prefill,
so its latency is contextual, not a pure kernel or equivalent cache
policy comparison. Model load, context and session setup are separate.
No tokenizer, input transfer, EOS processing or network overhead.
The two clock implementations measure elapsed host time, not device
event durations. The four measured decode positions are also reported
separately, rather than equating different prefix lengths.

One extra diagnostic invocation per native participant/workload (in the
first process, **after** ordinary timing, using a distinct profiled
context) has two warmups and one sampled sequence. It records kernel
and scalar-transfer event sums, logical allocation counts and peak
live payload. Ordinary timing records native create/reuse/release
counts and live/reserved payload independently. Lifetime reserved peak
includes setup and preceding trials, not only the current step.
Event sums are not host times; neither payload includes driver overhead.
All remaining live/idle storage must be released after trim.

Correctness is a precondition for reporting: every measured sequence
must reproduce its observations bitwise within each worker; each
native lot/cache/profile mode and each round must match the original
lot 106 outputs bitwise. All native prefill and generated-token logits
must match PyTorch with the unchanged atol=5e-5, rtol=5e-4; all greedy
IDs must be equal. No tolerance relaxed. Six contract tests reject
incomplete/duplicate rows, bad timing, invalid profiles and numeric
mismatch. Summary includes median, nearest-rank p90, min/max, token/s,
per-prefix medians and ratios of medians within each paired round.
The sample counts are small: p90 is descriptive, not a service-level
tail estimate. No latency pass threshold. Slower results are retained.

## Run

The PR workflow .github/workflows/opencl-decoder-latency.yml runs on
hosted Ubuntu/PoCL CPU, pinned CPU reference stack from lot 106.
It is intentionally scoped to the benchmark sources, not every code
change: it compares fixed historical engines. Manual dispatch with
hardware=true uses a configured self-hosted Linux OpenCL GPU runner
and requires the same Python stack, clinfo and two available logical
CPUs. Default is CPU; hardware qualification is never implicit.

The report artifact contains summaries and raw JSON/logs, source and
worker hashes, environment and full reference/current representative
observations for each workload. Repeated observation binaries are
compared and hashed before removing duplicates; all hashes retained.
A separate fixture artifact preserves both SafeTensors checkpoints.
All four requests are retained in the report. The fixture request file
is overwritten for each workload of that model; weight/config hashes
must remain unchanged. Models are small untrained fixtures and PoCL
is CPU execution, not a physical GPU performance claim.

```sh
# Compile the same tools/bench_decoder_latency.nim source in each
# exact checkout with the workflow's flags, then:
NIMML_OPENCL_TEST_DEVICE=cpu python tools/bench_decoder_latency.py campaign \
  --lot106 build/bench-106 --lot107 build/bench-107 --lot108 build/bench-108 \
  --output build/decoder-bench-report --fixtures build/decoder-bench-fixtures
```

## Lot 110 — compare a prefill candidate to lot 108

Lot 109 measurements on a two-logical-CPU PoCL AMD EPYC 7763 runner:
with the allocator cache enabled, lot 106 to 108 paired median decode
speedups 1.84x, 1.82x, 1.65x, 1.49x (the four workloads above).
Lot 108 median prefill 10.83, 67.83, 203.59, 399.28 ms;
PyTorch CPU 2.58, 4.12, 8.74, 13.24 ms. Kernel event sums were
96.7% and 98.3% of profiled wall prefill for the two medium workloads.
These aggregate durations do not attribute individual kernels, but
motivate directly benchmarking projection arithmetic. Cached steady
state required zero new native allocations on the sampled decode calls.

Lot 110 adds a private CPU OpenCL decoder-only 4x4 register-blocked
matrix projection. It uses FP32 float4 FMA with four row accumulators,
reuses a four-column weight vector, and avoids local barriers. The
existing tile8 accumulation order, including zero FMA padding at the
inner tail when tile8 would have been selected, is preserved. Tail rows
and columns are guarded. Only eligible decoder projections with at least
eight rows and columns are changed. All physical GPU execution, public
matmul, small-row fusion, cache transaction and finite-check contracts
are unchanged. No extra persistent or scratch device allocation.

The isolated actual CPU OpenCL C qualification compares old and new
outputs (including signed zeros, odd tails, empty/small fallback,
NaN/Inf classes and overflowing products) with allocator cache off/on.
Finite cases also compare an independent FP64 scalar oracle. The
non-computing native ASan/UBSan mock adds failure ownership tests.
Six isolated resident shapes use three warmup pairs and seven alternating
timed pairs, cache on, input transfers and validation readbacks excluded.
No new physical allocation during the measured scope; no timing threshold.

The candidate mode of the same benchmark driver preserves the historical
three-version mode. Supply --lot108 and --candidate (without 106/107).
The current checkout SHA and exact baseline, separate binaries, same
fixtures, cache modes, CPU affinity, interleaved rounds, PyTorch reference
and bitwise native parity are required. Five participants, 900 primary
timings and 80 separate diagnostic timings across the same four workloads.
All measurements, including regressions, are retained. The dedicated
opencl-decoder-prefill.yml workflow archives raw reports and fixtures.
This validates CPU OpenCL only; it is not evidence that the kernel
improves a physical GPU.

## Lot 110 results and lot 111 — vectorize small-row projections

The lot 110 paired campaign ran on PoCL CPU AMD EPYC 9V45 with two
allowed logical CPUs. Its 900 ordinary timings and 80 diagnostic
scopes passed; the report archive 18373728552 has SHA256
cebc8285b9785ff06f8ad3042a8c3ca923fbd8d440c34eaa106f3a7bd47c016c
and 142 verified internal hashes. All native observations matched bitwise,
and the fixed PyTorch tolerances and generated IDs passed. Cache-on
paired round median prefill speedups versus 108 were 2.32x, 3.50x, 5.20x,
5.87x for the four workloads; pooled prefill medians fell from
6.019/37.130/109.613/226.866 to 2.539/10.672/21.120/38.403 ms.
The decode path was unchanged and measured medians were essentially stable
(1.799/1.755/5.317/8.294 ms). The isolated prefill GEMMs sped up
6.53x–11.17x on the five larger shapes, 1.06x on the small shape.
These are same-runner observations, not a physical GPU result.

Lot 111 targets the small-row projections: 1–7 flattened rows, CPU OpenCL
only. New QKV/RoPE and Gate/Up/SwiGLU kernels accumulate four independent
contiguous output columns in float4 registers. Q/K rotate four pairs
within one half-head (head dimension divisible by 8); V writes four
contiguous values. Gate/Up and other small decoder matrix projections
use vector lanes when output width is divisible by 4, otherwise retain
the old scalar path. The Q/K and Gate/Up guards and scalar rotary/SiLU
expressions are preserved, with no horizontal reductions or changed
per-coefficient FMA order. No extra storage or public API. Lot 110
prefill and the physical GPU dispatch remain unchanged.

The actual CPU OpenCL isolated C qualification compares all three
vector paths and scalar fallbacks against the previous kernels,
including signed zeros and nonfinite classes, multiple batch/chunk
geometries, head layouts and overflow. Independent FP64 output GEMM
and end-to-end decoder oracles, bitwise full/chunk parity, native
failure injection, and 14 extra aligned-vector rollback cases maintain
the prior safety checks. Twelve isolated timing groups (four geometries,
three operations) use three warmup pairs and seven alternating measured
pairs, no event profiling or new native allocation in measured scopes.
The existing prefill GEMM4 qualification also stays enabled.

The benchmark driver additionally accepts --lot110 and --candidate,
with the exact merged commit 6a0a6a6ceb50c0b765f7bd44ecf1eba30781558f.
The historical lot 109 and 108-candidate modes remain usable.
The projection workflow compares 110 and the exact current checkout
on the same runner, using the same four workloads, 900 primary timings
and 80 diagnostic measurements; require bitwise native parity and
unchanged PyTorch tolerances. No timing pass threshold. Keep slower
results and report the scope of any observed speedup.

## Lot 111 results and lot 112 — direct bounded validation

The lot 111 paired campaign passed all 15 workflows. Its report artifact
18376513547 (SHA256
8095fc76858353a8b11b81b35f3b08ed3809448c648b11a404c2aeda6c1d0e17)
has 142 verified internal hashes. Same-runner PoCL CPU AMD EPYC 7763,
two allowed logical CPUs, all 900 primary timings and 80 diagnostic
scopes, bitwise native parity and PyTorch reference parity.
Cache-on median greedy+decode latency (ms) lot 110 to 111:
3.268 to 2.970, 3.462 to 3.081, 8.895 to 6.261, 12.648 to 7.339.
Paired median round speedups 1.10x, 1.11x, 1.42x, 1.73x.
Isolated vector projection median speedups 1.77x–5.06x.
Prefill was intentionally unchanged; cache-on paired median prefill
ratios 0.975x, 1.004x, 1.002x, 1.011x. The small T16 regression is
retained. In instrumented decode the cumulative kernel durations
were only about 8–33% of wall time for the initial step across these
workloads. These are aggregate measurements, not exclusive accounting
of launch overhead; they motivate reducing avoidable reduction dispatch.

Lot 112 uses a private decoder-only direct finite check on CPU OpenCL
when the SUM of the sizes of 1–3 tensors is at most 4096 coefficients.
A single work item scans float4 lanes and guarded scalar tails, producing
one FP32 zero/one flag. This replaces the existing partial flags and
ordered reduction with one dispatch and one allocation; scalar readback
and synchronous completion remain. No changed floating-point arithmetic,
skipped boundary, deferred validation, or weaker nonfinite policy.
All projected/rotated tensors are still checked before KV staging,
and all residuals/logits before the multi-layer commit. RMSNorm still
validates normalized values, inverses and affine output together.
Public primitives and physical GPU behavior keep their existing
validation path. Larger groups retain the parallel reduction.
Native kernel is cached lazily and released with context; the flag is
independently owned and freed on all failure paths.

The direct C qualification compares flags with an independent host
classification across 1–3 inputs, empty/mixed slots, all vector lanes
and scalar tails, NaN and infinity bit patterns, signed zeros/subnormals,
duplicate operands and the exact sum bound. Profiling asserts one
kernel, one allocation, one 4-byte readback and no upload per check.
Native fault injection covers kernel creation, argument/dispatch,
allocation failure, foreign/closed contexts and cache lifetime.
Six isolated timing shapes compare the original two-dispatch group
reduction with the direct path (3 warmup pairs, 15 measured pairs,
ordinary contexts, zero new native creates).
Decoder tests cover 4095/4096/4097 vocabulary output coefficients
and retain all previous rollback tests. The external three-checkpoint
Llama reference compares the exact merged lot 111 to the current
version: expected CPU greedy+decode counts 67 to 50 kernels,
74 to 57 logical allocations, unchanged 18 scalar reads (72 bytes).
GPU reference counts stay 67/74/18. These are exact structural gates
for the existing small fixture, not latency thresholds.

The driver additionally accepts --lot111 and --candidate (all older
modes preserved). The updated projection/validation workflow compares
exact merged lot 111 b31f0e506408ae9f69e8612366c0258328e5f90e and the
current checkout on the same runner, using the same four workloads,
900 primary timings and 80 diagnostic scopes, bitwise parity and
unchanged PyTorch tolerances. Previous isolated GEMM and vector
projection regressions remain active. No speed claim until measured;
no physical GPU qualification or universal cutoff optimum.

## Lot 113 — Dependent blocking read for bounded finite validation

The exact merged lot 112 (0f39904d1f78e0bf920a8553f74ebf320cf829b4)
passed all fifteen workflows. Its paired benchmark measured CPU decode
speedups 1.10x–1.24x against lot 111. Lot 113 targets the remaining
explicit queue finish between a small finite scan and its scalar read.

For decoder-only CPU checks of up to 4096 total coefficients, the
native bridge allocates the same one-float flag, enqueues the same
kernel, and makes a blocking read with the producer event in its
explicit wait list. Successful completion of this read establishes
completion of the producer and consumer; no intervening clFinish
is required. The context lock covers the entire sequence. Nothing
becomes asynchronous at the public boundary. The old finish/read
path remains available when the optional event-release symbol
cannot be resolved; ordinary contexts resolve it lazily, without
requesting profiling timestamps. The public finite primitives and
GPU dispatch are unchanged.

A failed enqueue, missing producer event, failed dependent read or
dependency execution error returns no valid scalar, attempts to
drain the queue, and permanently blocks buffer reuse as in the
established command-failure policy. The first operation error
survives drainage failure. Every returned event is released once;
a plain-context release error fails the check, while profiling
release/timestamp errors retain their existing observable diagnostic
semantics. No claim is made about recovery from a broken driver.
The private flag is freed only after success or this failure path.
All numerical validation boundaries, finite checks, and global KV
transaction semantics are retained.

The non-computing queue mock verifies the explicit dependency,
zero clFinish calls on success, stale cached-flag overwrite,
failure/drain and event accounting, and optional-symbol fallback.
The actual OpenCL C suite exercises both the old and new paths
against host classification and exact profiling counts. Six isolated
shapes measure the original two-dispatch reduction, lot 112
finish/read, and dependent read, rotating and reversing order
(three warmup rounds and 15 timed rounds), with no timed native
buffer creates. Model-level bitwise tests retain all previous
rollback cases. The reference campaign compares exact lot 112
with the candidate on the same runner, requiring unchanged
50 kernels, 57 logical allocations and 18 scalar reads for the
two-layer CPU greedy+decode fixture (GPU: 67/74/18). clFinish is
not an enqueue or an allocation and is not included in these counts.

The latency driver accepts --lot112 and --candidate, preserving
older modes. The paired campaign retains four workloads, 900
ordinary timings and 80 separate diagnostic scopes, exact native
observations and unchanged PyTorch thresholds. No timing pass gate,
no GPU performance claim and no removal of validation or rollback
coverage.

## Lot 113 results and lot 114 — fused RMSNorm

All fifteen lot 113 workflows passed. The paired report artifact 18392085354
has SHA256 5fcc5754b3d6d4a3e5aed07da8760f88d9359c4d0188d85d2b96993a22db4021
and 142 verified internal hashes. Same runner PoCL CPU Intel Xeon Platinum
8573C, 900 primary timings and 80 separate diagnostic scopes, bitwise
native/PyTorch qualification. Cached median paired round decode speedups
1.158x, 1.226x, 0.900x, 1.123x. Pooled median latencies (ms) lot112 to
113: 1.948 to 1.628, 1.888 to 1.690, 3.277 to 3.608, 4.124 to 3.683.
The medium B1 regression is retained. The isolated dependent reads
speed up the previous direct validation by 1.38x–2.08x. These
measurements do not prove a universal speedup or physical GPU benefit.

Lot 114 changes only private inference RMSNorm on CPU OpenCL, for 1–7
rows and width <=4096. One work item per row uses the same scaled,
compensated FP32 preparation, inverse and normalized expressions as
the previous kernel, then applies the scale directly. Nonfinite inverse
or normalized intermediates become NaN in the output, including when
scale is zero; the existing decoder finite check rejects the result
before use. The normal zero-row-statistic branch preserves the multiply
by scale (including signed zero). No z or inverse tensors are allocated.
No change to the public normalization APIs, backward, LayerNorm, larger
geometries, model arithmetic, or physical GPU dispatch. No fast math.
The dispatch cutoff bounds ordered work; not an optimality claim.

Actual OpenCL C qualification compares old preparation+affine and fused
output bitwise where the original intermediates and output are finite,
with identical rejection classification otherwise. FP64 oracle on
finite cases, signed zero, extreme magnitudes, NaN and Inf even with
zero scale, widths 1–4096, several row counts and both cache settings.
Profiling checks 2 to 1 kernel and 3 to 1 allocations in the isolated
norm producer, no upload/readback in that scope. Native fault tests and
all decoder rollback/full/chunk tests stay enabled. Six isolated shapes,
three warmup and fifteen alternating measured pairs without new native
allocations. Timing excludes validation/observation readbacks and setup.

The paired Llama fixture requires 50 to 45 kernels, 57 to 47 logical
allocations, unchanged 18 scalar reads and 1000 fewer allocated bytes
per two-layer CPU generation step (five RMS norms, two rows, width 24).
All outputs must match bitwise to exact merged lot 113
(38205acd2c2bc09b96118afda46ff09f5a0fda3d), with unchanged PyTorch thresholds. GPU counts unchanged.
The historical benchmark modes remain available; --lot113 --candidate
compares the same four workloads, 900 primary timings and 80 diagnostic
scopes on the same runner. All earlier isolated regressions stay enabled,
no timing pass threshold. No physical GPU qualification.

## Lot 114 results and lot 115 — fused attention forward

All fifteen lot 114 workflows passed. Report artifact 18393560768
SHA256 e2e37ecbef619e910f5852cbc7a974ffa9db71bae0c533b1767d49bf42242866,
ZIP CRC and all 142 internal hashes verified. Same-runner PoCL CPU
AMD EPYC 9V45, 900 primary timings and 80 separate diagnostic scopes,
bitwise native parity and PyTorch reference parity. Cached median paired
round decode speedups over 113: 1.118x, 1.147x, 1.049x, 1.054x.
Pooled decode medians (ms) 1.1925→1.0873, 1.2592→1.0719,
2.6117→2.4485, 3.3707→3.2340. Prefill paired ratios
0.976x/1.029x/1.015x/1.029x. The small T16 regression is retained.
Six isolated RMS timing shapes give ratios 1.63x–2.19x, 120
actual OpenCL correctness cases. These are CPU observations, not GPU
hardware qualification or comparisons across different runners.

Lot 115 uses a private decoder-only CPU OpenCL fused attention forward
for 1–7 flattened B*Tq rows. Each work item retains row maximum and
reciprocal sum privately. It performs the same three passes over
visible scores, same FP32 scaled dot, shifted exponential, ordered
sum and FMA accumulation; no online-rescaling arithmetic change.
The old 2R float statistics buffer (R=B*Hq*Tq) is not allocated.
Nonfinite visible scores mark the whole output row invalid, as before.
The existing decoder finite validation is unchanged. For cached
attention the K/V suffix copy remains a separate completed command:
grouped heads can consume the same keys, so combining it into an
unsynchronized row kernel would be incorrect. Physical capacity stride
and causal offsets are unchanged. Public attention, appendAndAttend,
backward and larger geometry retain their established paths. No extra
resident state, no transaction change, no GPU dispatch change.

Native fault tests cover missing output allocation, invalid geometry,
foreign/closed contexts, kernel creation/arguments/dispatch and both KV
stages. Tight budgets explicitly distinguish the removed scratch.
Actual CPU OpenCL C qualification compares 34 full/rectangular
forward cases and 20 KV appends, including MHA/GQA/MQA, empty queries,
7/8-row boundary, offsets, signed zeros, large logits, invalid scores,
masked future isolation (raw native ABI only), independent FP64
oracles, exact prefix contents and same input bits. Both cache modes;
assert exact producer counts, peak payload and zero outstanding
buffers. Six isolated resident forward shapes, 3 warmup pairs and
15 alternating measured pairs without new native allocations.
Existing decoder rollback tests add a late score-overflow case in
both cache settings with finite Q/K and all-layer prefix preservation.
All older tests and tolerances retained.

The paired Llama fixture (B=2,Hq=4, two layers) requires 45→43 kernels,
47→45 allocations, 18 scalar reads unchanged, 128 fewer newly
allocated bytes per resident generation step. GPU counts unchanged.
All observations match exact merged lot 114
(f7afde3eb31c557783c62090ac540990c25788a3) bitwise and PyTorch within existing
tolerances. The benchmark driver adds --lot114 --candidate, with
all historical modes preserved. Same four workloads, 900 primary
timings and 80 separate diagnostics; no speed threshold or claim
until measurements verified. The small-row cutoff is not a measured
optimum; arithmetic complexity remains quadratic in token pairs.

## Lot 115 results and lot 116 — fuse residual projections

All 15 lot 115 workflows passed. Report artifact 18394440539
SHA256 b186ef76799741c2df39db2c5b8020c759e3157b0ddcd4d79b4fe4ce3b7c5d04,
ZIP CRC and all 142 internal hashes verified. Same-runner PoCL CPU
AMD EPYC 7763, 900 primary timings and 80 separate diagnostic scopes,
bitwise native parity and PyTorch reference parity. Cached median paired
round decode speedups over 114: 1.0593x, 1.0132x, 1.0303x, 1.0250x.
Pooled decode medians (ms) 1.8237→1.7387, 1.9377→1.8347,
4.0659→3.9689, 5.1183→4.9261. Prefill paired ratios
0.9731x/1.0415x/1.0132x/0.9931x; retain the T16 and B2 slowdowns.
Six isolated attention shapes give 1.079x–1.824x, 34 forward cases
and 20 KV appends. First-step profiled kernel durations accounted for
about 14–45% of elapsed decode on these workloads, not exclusive
host overhead. No physical GPU qualification or cross-runner speed claim.

Lot 116 uses a private CPU OpenCL small-row (1–7) residual projection
for both output attention and down projection in the decoder. Ordered
dot-product FMA is identical to the existing scalar or float4
small GEMM; after the dot is complete, a separate FP32 addition
skip + dot is performed, with FP_CONTRACT OFF. No reassociation of skip
into the accumulator, no fast math. Vector groups of four if columns
divisible by four, scalar otherwise. No projected temporary or in-place
write; all inputs remain read-only in the raw native ABI, and output
is separately owned. The private Nim helper releases its consumed
projection input after completion; the original fallback releases it
before the residual add. Existing finite check on the sum remains:
a finite residual cannot mask an invalid dot, and sum overflow is also
rejected. Large rows, physical GPU and public GEMM/add unchanged.
No changes to caches, weight formats, or transaction boundaries.

Native fault tests verify allocation/creation/arguments/dispatch,
geometry, foreign/closed contexts, input ownership and a budget where
the single output fits but two simultaneously live results do not.
Actual OpenCL C qualification compares 46 groups including odd and
aligned columns, rows 1–7, aliases at the raw ABI, signed zero, a
cancellation case sensitive to reassociation, nonfinite operands,
dot overflow and finite-dot residual-add overflow, both cache modes.
Independent FP64 oracle on ordinary finite inputs, prior-kernel
bitwise comparison on finite coefficients and NaN classification,
exact producer accounting 2→1 kernels and allocations, zero
outstanding bytes. Six isolated shapes, 3 warmup pairs and 15
alternating timed pairs, no new native allocation. All previous
isolated regressions stay enabled. Model-level rollback includes
four added cases of finite-dot residual sum overflow (both residuals,
both cache modes) and verifies all prefixes before retry.

The external two-layer CPU Llama fixture (B=2,D=24) requires
43→39 kernels, 45→41 logical allocations, unchanged 18 scalar reads,
768 fewer allocated bytes per greedy+decode step. Physical GPU
counts unchanged. All outputs must match bitwise to the exact merged
lot 115 (80a8a3871c2dc5ce4d77402a8b51254763ef04e9), with unchanged PyTorch thresholds.
The benchmark driver adds --lot115 --candidate while retaining all
previous modes; the same four workloads, 900 unprofiled primary
timings, 80 separate diagnostic scopes and six isolated residual
shapes are compared on the same runner. No timing pass threshold.
Small-row dispatch is an implementation choice, not a measured optimum.

## Lot 116 results and lot 117 — bounded kernel-object reuse

All 15 lot 116 workflows passed. Report artifact 18398207376, SHA256
079c8e93315fc5cd5b6048a7b59fdd4adbfa1e4236d633760df4d68e16b519d6,
ZIP CRC and all 142 internal hashes verified. Same-runner PoCL CPU
AMD EPYC 9V74, 900 primary timings and 80 separate diagnostic scopes,
bitwise native parity and PyTorch reference parity. Cached median paired
round decode speedups over 115: 1.0773x/1.0830x/1.0639x/1.0718x.
Pooled median decode latency (ms) 1.2445→1.1585, 1.2958→1.2357,
3.0138→2.7510, 3.7691→3.5151. PyTorch CPU 1.2185/1.2453/2.2221/2.7486 ms.
Prefill paired ratios 0.9861x/0.9771x/1.0067x/0.9884x; all slower
cases retained. Six isolated residual shapes: 1.088x–1.815x, 46 cases.
No comparison across runners and no physical GPU qualification.

Lot 117 lazily retains up to 14 fixed-name private decoder kernels per
CPU OpenCL context. Activation occurs only after successful model
construction, creates no kernels, and is shared by models/sessions on
that context. The buffer cache and profiling remain independent.
Each call binds every argument again, holding the queue mutex through
completion. The native cache stores cl_kernel handles, not cl_mem
ownership or model tensors. No changes to numerical source, dispatch,
readback, allocation traffic or validation/commit boundaries. Public
attention/backward/append, snapshots, RoPE, and physical GPU behavior
retain the scoped path. The decoder's shared greedy primitive can use
the cache on an activated CPU context.

Argument/dispatch failure discards the affected kernel. On a command
completion or cache-release failure reuse is blocked for the rest
of the context lifetime; other owned handles are retained until their
own completion or explicit context cleanup, avoiding premature
release of the enclosing attention handle during nested KV copy.
Subsequent eligible operations use scoped handles, not the failed
cached object. No automatic replay. On close the registry releases
its handles exactly once even if tensor refs still retain the context.
Release errors are reported or counted, never retried. Driver-internal
object memory is outside the tracked tensor payload budget. This is
a bounded implementation choice, not a measured optimal cache size.

Native mock tests assert every argument rebound before dispatch,
exact creation/release/hit counts, lazy activation and disable/close,
allocation failure, kernel creation failure (including error+handle),
late argument failure, failed finish, copy/attention nested failures,
release failure and no double-release/leaks. Actual CPU OpenCL compares
scoped/cached residual, RMS, KV step and greedy bitwise, including
replacement inputs and distinct contexts. Four isolated shapes, three
warmup and fifteen alternating measured pairs each, ordinary contexts,
buffer cache on both. Candidate cache creates five distinct kernels in
that isolated workload, with no additional creations/releases after
warmup. The decoder suite adds interleaved distinct models/sessions
on a shared context with repeated predictions and greedy calls, FP64
oracles and bitwise parity. Existing rollback suites remain active.

The benchmark worker detects decoderKernelCacheSnapshot at compile
time, so the exact same source compiles on historical engines. It
asserts no new cached kernel creation or release after the two warmup
sequences and records the lifetime counters. The new candidate mode
--lot116 compares the exact merged commit 2547625c07437d2db83051984aa723604dbf0dd8
with the current checkout; 900 primary timings and 80 diagnostic scopes
on the same runner, old modes retained. All previous isolated
regressions remain. The external Llama gate requires unchanged
39 kernels, 41 logical allocations, 18 scalar reads, and identical
allocated bytes on the two-layer CPU fixture; GPU counts unchanged.
All outputs must match the old engine bitwise and PyTorch at unchanged
tolerances. No timing threshold and no speed claim before verified
reports.

## Lot 118 — bounded prefill score reuse

Lot 117 was merged in 7178411a5d14b24b673c72f09502dde914201662, with all fifteen workflows green.
The verified paired lot 117 report (artifact 18428700669, SHA256
ad98b3536b8ff0c6f68f6b9878940833906616ad42df17e98e84a5431e3be306,
142 internal hashes) measured cache-on prefill medians
3.6742/17.9560/35.5043/64.1929 ms versus PyTorch CPU
2.4757/4.1730/9.3098/13.5997 ms on the same AMD EPYC 7763 runner.
Decode medians were 1.4905/1.6370/3.6742/4.6233 ms. This motivates
working on prefill arithmetic, not claiming exclusive time attribution.

Lot 118 adds a private CPU OpenCL forward attention kernel for
B*Tq>=8, 8<=Tk<=512 and head width<=256. Each work item evaluates
each visible scaled dot exactly once using the existing ordered FP32
FMA expression, retains it in a fixed private array of 512 floats,
finds the same maximum, replaces scores with shifted exponentials
and accumulates the same ordered denominator, then uses those
exponentials for ordered FMA accumulation of values. No horizontal
reduction, online rescaling, fast math, or changed causal visibility.
Nonfinite visible scores mark the output row invalid. The same
finite validations and all-layer KV transaction remain; suffix copy
is still a separate completed command. No global Tq*Tk score matrix,
no statistics buffer; bounded 2 KiB private storage per work item
may spill to driver storage, outside tracked tensor payload.
For small queries, >512 keys, width>256 or other unsupported
geometries, retain the previous dispatch. Physical GPU, public
attention/append/backward and small-row inference remain unchanged.
The private kernel registry gains one fixed name (15 slots total).
The historical native decoder forward/step entrypoints remain available
for isolated reference comparisons.

The existing actual CPU OpenCL attention suite preserves all 34
forward cases and 20 KV appends and adds 38 prefill forward cases
and 16 prefill KV appends, including 7/8 rows, 511/512/513 keys,
256/257 head width, MHA/GQA/MQA, causal offsets, masked future,
signed zeros, nonfinite/overflow scores and empty inputs, both
buffer-cache modes. Compare old/new finite bits, nonfinite classes,
independent FP64 oracle, exact prefix contents and producer counts.
Six extra isolated prefill timing shapes extend to 512 keys,
3 warmup pairs and 15 alternating measured pairs each.
Native mock extends the nested KV failure scenarios to the new
kernel name. End-to-end test adds a 521-token case split across the
score bound, and two score-overflow rollback/retry cases after both
layers staged an eight-token suffix. All previous tests retained.

The paired driver adds --lot117 and optional --long-prefill. The latter
keeps the original four workloads and adds small B1/T512 and medium
B1/T256, using identical 1024-position fixtures for baseline, candidate
and PyTorch (old modes still use 256-position fixtures). On one runner,
five participants and six workloads give 1350 ordinary latency samples
and 120 diagnostic scopes. For each prefill scope, assert exactly one
kernel and one logical allocation saved per layer, 8*B*Hq*Tq*layers
fewer allocated bytes and unchanged scalar reads. Decode counters and
allocated bytes stay unchanged. No timing threshold and all regressions
retained. Require unchanged bitwise native parity and PyTorch
tolerances. The old small Llama import fixture remains and compares
to exact lot 117 with unchanged 39/41/18 counts.

## Lot 118 results and lot 119 — aligned GEMM8 register blocking

All fifteen lot 118 workflows passed. Report artifact 18429309029
(9270467 bytes) has SHA256
1a2784adbbbfb99d6897e83bab367c05afb2468f13b1259e0552849b7690bca1,
valid ZIP CRC and all 212 internal hashes verified. Exact merged lot
117 and candidate ran on the same PoCL CPU AMD EPYC 7763 runner,
1350 primary timings and 120 separate diagnostic scopes. Bitwise
native parity and PyTorch thresholds passed; max absolute logit
error 1.3709068298e-6. Cached median paired prefill speedup across
six workloads: 1.0354x/1.3951x/1.1496x/1.1621x/1.7499x/1.4760x.
Pooled prefill medians (ms) 3.6616→3.5458, 18.7200→13.3674,
35.2162→30.5921, 62.7073→54.2954, 132.1998→75.5051,
195.5899→132.9441. Corresponding PyTorch prefill medians
2.4531/4.0765/8.7149/12.8880/20.2241/34.5074 ms, different KV
allocation policies. Six isolated prefill attention shapes: 1.858x–
2.582x, 38 forward and 16 KV additions. Decode paired ratios
0.9747x/1.0226x/0.9984x/1.0035x/1.0005x/1.0100x; retain
all slowdowns. No comparison across runners and no physical GPU.

Lot 119 targets the existing GEMM4 CPU OpenCL decoder prefill path.
A second aligned kernel computes 8 rows by 8 columns per work item
with eight independent float8 accumulators and reused contiguous
weight vectors. Each coefficient keeps the previous ordered explicit
FP32 FMA, including the exact tile8 zero FMA padding when enabled.
No horizontal reduction, reassociation, fast math, local barriers,
packed weights, persistent additional model storage or global scratch.
Dispatch only for CPU-test context with rows>=16, cols>=16,
inner>=32 and rows/cols divisible by 8. Other shapes retain GEMM4
or the existing public fallback. The prior private GEMM4 native
entrypoint remains as an isolated reference. The decoder registry
adds one fixed slot (16 total). All validation/rollback/commit,
public GEMM, small-row decode and physical GPU behavior unchanged.
The shape policy is a bounded implementation choice, not a measured
optimum or guarantee of better vector code generation.

The previous 44 GEMM4 correctness groups and six timing shapes
remain. Add 48 actual CPU OpenCL GEMM8 vs GEMM4 groups, including
non-dyadic coefficients, odd inner padding, aligned and fallback
dimensions, empty outputs, signed zero, NaN/Inf and overflow,
both buffer-cache modes, exact finite bits and independent FP64
oracle, input ownership and zero outstanding tensor storage.
Five profiled geometry comparisons assert one dispatch/allocation,
unchanged output payload and exact cache-entry accounting.
Eight isolated paired shapes (including one fallback control)
compare 4x4 and 8x8, both with kernel and buffer caches active,
three warmup and fifteen alternating measured pairs. Native
non-computing mock verifies dispatch selection via named failures,
full rebind, allocation/creation/arg/run errors and lifecycle.
Four new model scenarios exercise aligned and unaligned chunks
and odd hidden width, FP64 oracle, bitwise full/chunk parity.
Previous failure and rollback regressions remain active.

The paired driver adds --lot118 --candidate --long-prefill,
comparing exact merged lot 118 101dbec251e7e5f84597c679b760b30eeb69e460 against current
checkout on the same six workloads and runner (1350 ordinary
samples and 120 diagnostic scopes). All structural counters for
kernels, logical allocations, allocated bytes and scalar transfers
must be identical, including decode. Native outputs must match
bitwise and PyTorch thresholds stay unchanged. Old benchmark modes
are retained. The small Llama fixture compares to lot 118 and
retains 39/41/18 counts. All previous isolated tests remain; no
timing pass threshold. Actual timings are needed before attributing
any speedup, and no physical GPU qualification is implied.

## Lot 119 results and lot 120 — SIMD across independent attention scores

All fifteen lot 119 workflows passed. Verified report artifact 18430473683
(9271431 bytes, SHA256
6b1d9d4143410588b1a8d2844fd518e7ff262c5408ded588b0f2da3886d44348,
212 internal hashes), same-runner CPU OpenCL AMD EPYC 9V74.
1350 primary timings and 120 separate diagnostics; native outputs
bitwise and PyTorch thresholds passed. Cached median paired prefill
speedups 1.1124x/1.2836x/1.5225x/1.5929x/1.1868x/1.4286x.
Pooled prefill medians (ms) 2.7335→2.4609, 10.6629→8.2088,
23.3619→15.3698, 41.4024→25.9488, 59.2215→49.8552,
101.7749→71.1248; PyTorch CPU 1.8131/3.0585/6.7670/10.7704/
16.3091/27.7415 ms, different KV allocation policies.
Six larger GEMM shapes 2.2838x–3.1797x, small aligned 1.0479x,
fallback control 0.9910x. Decode paired ratios
1.0097/0.9871/0.9986/1.0130/1.0168/0.9929; retain regressions.
All 60 paired diagnostic profiles retain identical dispatch,
allocation, payload and readback counts. No physical GPU qualification
or comparison between runners.

Lot 120 adds a private CPU OpenCL prefill path for the same bounded
score-reuse geometry (B*Tq>=8, 8<=Tk<=512), head width 8..256.
One work item pre-scales its immutable query once in FP32, evaluates
four independent visible key scores with a float4 accumulator
(each lane traverses the head dimension in the original order),
then processes remaining visible keys in a scalar tail. No horizontal
dot-product reduction, reordered softmax maximum or denominator,
fast math, online approximation or new global buffer. Four contiguous
value features accumulate with explicit FMA, in increasing key order,
and a scalar tail covers odd feature widths. Reuse the scaled-query
array for the value accumulator. Private scratch is bounded at 3 KiB
(512 scores + 256 floats), excluding driver overhead/spill. Every
visible score is checked for finiteness; output validity and existing
Nim checks still gate publication. Masked suffix never loaded.
The prior scalar score cache handles width<8; other fallback,
public API/backward, small-row decode, physical GPU and KV commit
semantics unchanged. Retain the native lot 118 entrypoint for isolated
comparison; kernel registry gains one fixed name (17 entries).
SIMD lowering and strided key gathers may vary by CPU and driver.

The existing actual OpenCL suite retains 34 small forward, 20 small KV,
38 prefill forward and 16 prefill KV cases. Add 48 vector forward
and 16 vector KV steps, both buffer-cache modes, width 7/8/9 and
255/256/257, key limit 511/512/513, causal key/feature tails,
MHA/GQA/MQA, offsets, empty/fallback geometry, signed zero, saturated
scores, invalid Q and visible K lanes/tails, invalid V and masked
future NaN/Inf. Compare mode 3 directly to mode 2 bitwise on finite
values and nonfinite classes; independent FP64 oracle for ordinary
inputs, exact prefixes and inputs, exact command/allocation counts.
Four additional profiled dispatch comparisons prove two separately
cached kernel names and unchanged producer payload. Eight paired
timing shapes, including width-7 fallback control and odd width 33,
3 warmup/15 alternating measured pairs, both buffer and kernel caches
active. Native mock adds four nested KV failure groups using the new
kernel, and model suite adds four aligned/tail/head-mapping cases.
Existing prefill score-overflow rollback exercises mode 3, including
both cache settings; all earlier regressions retained.

The paired driver adds --lot119 --candidate --long-prefill, exact
merged lot 119 c851c96b1e6439786d40fc4cb4f8996cf0f9e292, same
six workloads and runner, 1350 primary timings and 120 diagnostic
scopes, no timing threshold. Native bitwise and PyTorch tolerances
unchanged; all 60 paired profiles must preserve dispatch, allocation,
allocated bytes and scalar transfers. Small Llama fixture unchanged
39/41/18 counts. CPU OpenCL only; no physical GPU or latency claim
before measured results.
