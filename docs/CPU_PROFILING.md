# CPU workload profiling and explicit adaptive thread budgets

The appropriate thread count depends on the work: batched prefill, token
decoding, training, sequence length, parameter size, ISA, cache and CPU
topology. More threads are not always faster. NimML's default execution
policy is unchanged; CPU calibration is explicit, never performed in a
production forward/backward or in an inner pool job.

## Public API

```nim
import nimml

# A factory creates an independent workload for every candidate/round.
# Do not capture a production model, optimizer, mutable cache or RNG.
let profile = profileCpuThreads(proc(): CpuProbe =
  let m = sequential(dense(128, 256), dense(256, 64))
  eval(m)
  let x = full([64, 128], 0.1)
  CpuProbe(run: proc() = discard forward(m, x)),
  maxThreads = 8, poolThreads = min(8, cpuProfileBudget()))

echo profile.recommendedThreads
let ctx = newProfiledExecutionContext(profile)
try:
  withContext(ctx):
    # Build and run the actual model here.
    echo parallelCapacity()
finally:
  shutdown(ctx)
```

The example is intentionally small; calibrate against the real architecture,
precision, training/eval mode, batch and sequence shape, not a toy network
when selecting production settings. Candidate budgets default to powers of
two plus the exact allowed ceiling; pass `candidates = [1, 3, 6]` to test
specific values. `maxThreads = 0` means the detected availability, limited
to the existing maximum of 64 participants. Linux checks the calling
thread's real CPU affinity; other platforms fall back to logical CPU count.
CPU quotas, NUMA, thermal throttling and relative P/E core speed are not
inferred from logical CPU count. Supply an explicit cap where appropriate.

Each candidate has a fresh execution context and workload, identical seed
for both context RNG and legacy globalRng initializers, equal warmups and
sample counts. Trials run sequentially; candidate order rotates by round.
A probe has a mandatory `run` closure and optional `prepare` and `check`
closures. Prepare can reset a cache to the same prefix before each sample;
check can reject nonfinite/incorrect outputs outside the timed interval.
Factory, preparation, validation, warmup and teardown are excluded from
the measured interval. Warmups initialize the pool and model workspaces.
A training probe may advance its own optimizer/model; factories need
equivalent state and identical input/operation sequences for every candidate.
Calibration cannot automatically validate semantic equivalence of arbitrary
callbacks; add the appropriate checks. Exceptions propagate and contexts are
shut down; the caller's context, ISA overrides, memory account and legacy RNG
are restored.

`profile.timings` includes raw sample wall times in ms, median and nearest-rank
p95. The recommendation is the smallest budget whose median is within
`tolerance` (default 5%) of the fastest observed median. This is a latency
and core-usage heuristic, not a guaranteed global optimum, energy measure or
tail-latency optimiser. For very short operations, timing noise can dominate:
profile a representative multi-operation workload and repeat on the target.
Do not use a factory which caches mutable objects across trials.

The trial memory limit is a separate context limit (default unlimited);
it is not a bound on total application RSS or on the caller's existing
resident model. Use an explicit `memoryLimit` for constrained hardware, and
profile before allocating the production model when memory is tight.

## Reuse a single existing context (e.g. prefill and decode)

By default each trial pool is sized to its candidate. Set `poolThreads`
to a positive fixed provisioned size to measure phase-dependent caps on
equally-sized pools, matching a production context with that provisioned
size. Pool startup is excluded; a cap of 1 does not start workers for a
single-thread submission. A pool may have idle workers even if a scoped
budget is lower than its configured size.

```nim
# Assume prefillProfile/decodeProfile have been measured for the matching
# workloads, same ISA, deterministic setting and memory limit.
# ctx is an existing context with enough capacity.
withContext(ctx):
  withProfiledThreads(prefillProfile):
    discard m.cachedPrefill(prompt, cache)
  withProfiledThreads(decodeProfile):
    let logits = m.cachedStep(nextToken, cache)
    discard logits
```

`withProfiledThreads` validates the currently available budget, active ISA,
determinism and current memory limit, then temporarily applies the recommended
cap. It does NOT replace the pool or reset RNG/model/cache/optimizer state.
For direct user-specified limits use `withThreadBudget(2): ...`. Scopes may
only narrow enclosing limits and restore them even on exceptions. The
budget is per caller (not a process-wide preference); explicit submissions
remain serialized by the existing pool lock, nested kernels remain serial,
and each submission uses no more participants than its configured pool,
scoped cap and number of tasks. Two concurrent callers cannot mutate each
other's ceiling. `ExecutionContext.threads` remains the provisioned count;
`parallelCapacity()` reports the effective capacity in the caller.

Recalibrate when CPU affinity, hardware, ISA, workload mode/shape, memory
limit or system load changes materially. No profile is persisted or applied
implicitly. A profile that fits one model need not fit another.

## Whole-model benchmark

```bash
nimble benchModels
# Subsequent runs with an explicit cap and common provisioned pool:
./build/bench_models --max-threads=8 --rounds=4 --reps=5 --scoped > models.csv
# Limit to one workload:
./build/bench_models --case=transformer_decode --max-threads=4 --scoped
```

CSV: workload, budget, median/p95 ms, units per second derived from median,
unit (tokens or examples), recommendation, number of samples and raw samples
(ms, separated by semicolons). Metadata (Nim, architecture, ISA, available CPUs,
cap, rounds and pool size) goes to stderr. Timing includes only the explicitly
measured computation, not model construction or correctness checking.

- Transformer and MoE: two full causal LM blocks (width 128, four query/two
  KV heads, FFN hidden 384, vocab 1024, RoPE, MoE four experts/top-2).
  Prefill uses contiguous KV, batch 2 × 128 tokens; decode executes a single
  cached token at fixed prefix length 128 (truncation outside timed interval);
  train runs full forward, masked token loss, backward and AdamW update on
  2 × 128 target tokens. Sampling, tokenizer, I/O, MoE auxiliary-loss training
  not added by this benchmark.
- SSM: two selective SSM blocks, width 64, state 16, expansion 2;
  inference and MSE + backward + optimizer step on 2 × 256 tokens; recurrent
  decode of one token on both blocks after 128 untimed steps. This is a
  stacked SSM workload, not a complete tokenizer-to-LM pipeline.
- MLP VAE: input 256, hidden 256/128, latent 32, batch 64; reconstruction
  forward and full ELBO/autograd/SGD step. ConvVAE is not covered.

All weights/data are synthetic and seeded; no dataset or downloaded model
required. Do not extrapolate these small architectures to large real-weight
LMs. The benchmark reports wall latency and throughput, not CPU utilisation,
energy, kernel breakdown or peak RSS. CI runs numerical and concurrency
assertions, not timing thresholds; x86-64 and ARM64 are qualified separately
by the existing CI matrix.

## Measured example — 2026-12-18

Nim 2.4.0, portable release with runtime AVX-512/FMA dispatch, AMD EPYC 9V74,
CPU affinity 0–7, fixed provisioned pool of 8 threads and scoped budgets
1/2/4/8. Four rotated rounds, two warmup and five timed samples per round
(20 measurements per case/budget). [Raw CSV](benchmarks/cpu_models_20261218_x86_scoped.csv).
Median latency in milliseconds (lower is better). Recommendation chooses
smallest budget within 5% of the best observed median.

| Workload | 1 | 2 | 4 | 8 | Selected | 1t / selected | 8t / selected |
|---|---:|---:|---:|---:|---:|---:|---:|
| transformer_prefill | 38.422 | 31.759 | 30.207 | 26.137 | 8 | 1.47× | 1.00× |
| transformer_decode | 0.961 | 1.095 | 1.055 | 0.987 | 1 | 1.00× | 1.03× |
| transformer_train | 115.925 | 92.494 | 76.726 | 84.712 | 4 | 1.51× | 1.10× |
| moe_prefill | 47.053 | 36.443 | 26.431 | 24.615 | 8 | 1.91× | 1.00× |
| moe_decode | 1.307 | 1.046 | 1.027 | 1.110 | 2 | 1.25× | 1.06× |
| moe_train | 170.285 | 114.076 | 87.406 | 101.871 | 4 | 1.95× | 1.17× |
| ssm_forward | 44.398 | 31.710 | 19.428 | 24.792 | 4 | 2.29× | 1.28× |
| ssm_train | 122.326 | 96.443 | 75.143 | 72.496 | 4 | 1.63× | 0.96× |
| ssm_decode | 0.118 | 0.119 | 0.118 | 0.118 | 1 | 1.00× | 1.00× |
| vae_forward | 0.722 | 0.723 | 0.720 | 0.699 | 1 | 1.00× | 0.97× |
| vae_train | 2.914 | 3.475 | 4.378 | 5.448 | 1 | 1.00× | 1.87× |

These figures compare thread budgets on the same implementation, not a
new-kernel speedup relative to main. Some close results are within noise:
for example, an earlier exploratory run with separately sized pools selected
2 rather than 1 for VAE training. The fixed-pool measurement avoids nearly
2× overhead from using eight threads for this small VAE; it does not prove
a universal improvement for all VAEs. SSM training selects four threads even
though eight measured slightly faster, per the explicit 5% rule. Inspect
the p95/individual samples in the CSV; latency-sensitive users may prefer a
different choice. ARM64 throughput is not yet measured.

## Generation-specific calibration and kernel measurements — 2026-12-19

Use [GENERATION_SESSION.md](GENERATION_SESSION.md) for the public session
profile API. Reproduce the end-to-end calibration with:

```sh
nimble benchGenerationProfiles
./build/bench_generation_profiles --max-threads=8 --rounds=2 --reps=3
nim c -d:release -o:build/bench_paged_core tools/bench_paged_core.nim
./build/bench_paged_core 1
```

Local test: AMD EPYC 9V74, Nim 2.4.0, runtime AVX-512/FMA, affinity CPUs
0–7, a single provisioned pool of 8 with caps 1/2/4/8. Synthetic two-layer
transformer, width 128, vocabulary 1024, prompt 128, capacity 256, batch 1,
eight greedy decode steps. INT4/INT8 use reversible quantized projections
(the weights remain packed for the computation; float originals are retained).
Ring mode is exercised without wrap here because the session is shorter than
capacity; ring wrap is covered by numerical unit tests at the attention level.
The old implementation was measured both before and after the new run.
Main = `7579600d0f73a3d6d357e538e5917d213d3a2f15`. Six timed samples per
case/budget/run, two rounds; main medians below pool the two baseline runs
(12 samples); new medians use six. Full [samples and recommendations](benchmarks/generation_profiles_20261219_x86.csv).

Representative same-budget comparisons (milliseconds; lower is better):

| Case | Threads | Main median | Lot median | Main / lot |
|---|---:|---:|---:|---:|
| INT4 contiguous prefill | 1 | 244.399 | 79.418 | 3.08× |
| INT4 contiguous prefill | 8 | 47.850 | 22.965 | 2.08× |
| INT4 paged prefill | 8 | 46.341 | 21.783 | 2.13× |
| INT4 paged decode 8 | 1 | 18.316 | 7.975 | 2.30× |
| INT4 ring decode 8 | 8 | 16.406 | 8.192 | 2.00× |
| INT8 paged prefill | 8 | 9.191 | 7.155 | 1.28× |
| INT8 paged decode 8 | 1 | 4.381 | 3.875 | 1.13× |
| F32 paged prefill | 1 | 12.367 | 10.311 | 1.20× |
| F32 paged prefill | 8 | 7.510 | 8.088 | 0.93× |
| F32 paged decode 8 | 1 | 7.130 | 7.792 | 0.92× |
| F32 contiguous prefill | 8 | 8.008 | 8.855 | 0.90× |

The unchanged F32 contiguous path also varied by about 10% at eight
threads, so small end-to-end differences must not be interpreted as
proven kernel gains or regressions. The large INT4 improvements are
consistent across all three cache choices and budgets. Packed INT8 SIMD
was not rewritten; the end-to-end INT8 paged gains include attention
improvements, not solely projection gains.

The isolated paged core uses the same Q/K/V shapes on both versions:
512 keys, 128 queries, scalar ISA, one pinned CPU, four query/two KV
heads, seeded weights/inputs. Two alternating runs, each median of 11
timed calls. Median of the per-run medians:

| Width | Page | Main ms | Lot ms | Main / lot |
|---|---:|---:|---:|---:|
| 128 | 16 | 24.458 | 15.886 | 1.54× |
| 128 | 64 | 22.569 | 15.010 | 1.50× |
| 128 | 65 | 22.158 | 23.016 | 0.96× |
| 256 | 16 | 39.976 | 25.486 | 1.57× |
| 256 | 64 | 39.129 | 24.361 | 1.61× |
| 256 | 65 | 37.934 | 38.196 | 0.99× |

[Per-run medians including single-query measurements](benchmarks/paged_core_20261219_x86.csv).
Pages up to 64 keep first-pass scores in 512 bytes of worker-local scratch;
larger pages use the historical double-pass specialization, preserving
tile/reduction order without growing scratch. Neither path materializes
dense K/V. The test corpus includes masks, GQA, ALiBi, ring wrap, irregular
page sizes and all-masked rows. Timings are local observations, not CI
gates or guarantees on other CPUs. No real-weight or ARM64 performance
measurements have been made.

The new session recommendations varied by workload: for INT4 paged
prefill 8 threads, decode 4; for INT4 contiguous prefill 8, decode 1;
for INT8 paged prefill 4, decode 1 (5% tolerance). This illustrates why
one uniform cap is not optimal and why recalibration is required.

## Whole-generation multi-session batching (lot 6)

`nimble benchGenerationBatching` or run the compiled benchmark:

```sh
taskset -c 0-3 ./build/bench_generation_batching --threads=4 --reps=3 --width=256 --vocab=2048 --prompt=64 --decode=8
```

Local measurement: AMD EPYC 9V74, Nim 2.4.0, runtime AVX512/FMA, affinity
CPUs 0–3, four provisioned workers, release. Synthetic two-layer RMS/SwiGLU
GQA model, width 256, 8 query/2 KV heads, vocab 2048, RoPE, prompt 64
(uniform or ragged), eight generated tokens per session, greedy decoding,
compact weights for INT8/INT4. Identical request sets, seed and memory policy
per comparison. Three paired rounds alternating serial/batched order;
raw samples and medians are in
[CSV](benchmarks/generation_batching_20261219_x86.csv).
The same benchmark was compiled on the preceding revision
`caa333d1375fba26a8e0c9131db230557dbab750` with `--serial-only`.
Every pair checks exact greedy token sequence, equal KV allocation and
zero materializations. Timing includes creation/prefill or sampling+decode,
not model creation.

Decode throughput ratio (batch / same-revision sequential sessions at the
same CPU budget; range over uniform/ragged and contiguous/paged):

| Weights | 1 session | 2 sessions | 4 sessions | 8 sessions |
|---|---:|---:|---:|---:|
| F32 | 0.98–1.01× | 2.44–2.93× | 3.91–4.34× | 4.52–4.87× |
| INT8 | 0.97–1.03× | 1.41–1.47× | 1.71–1.99× | 2.27–2.42× |
| INT4 | 0.78–1.31× | 1.26–1.31× | 1.56–1.90× | 1.85–2.18× |

For eight sessions, prefill ratios were F32 1.19–1.51×, INT8 0.99–1.33×,
INT4 0.98–1.29×. Ragged prompts are grouped by length, not padded, so
prefill benefits vary; some cases are slower. The separate previous
revision serial run gives median ratios (current / previous, across each
precision's 16 cases) for prefill/decode of 1.05/1.02 (F32), 0.95/1.02
(INT8), 1.01/0.95 (INT4). This non-interleaved baseline and the spread of
singleton measurements indicate timing noise; there is no claim of
universal acceleration or proof of zero performance regression. Token
and KV parity are checked separately. No production-weight or ARM64
performance measurements yet. Timings are not CI pass/fail gates.

Calibrate the whole batch with `generationBatchCpuProbeFactory` instead
of assuming a single-request recommendation holds at every batch size.
See [GENERATION_SESSION.md](GENERATION_SESSION.md).

## Dynamic scheduler and greedy sampling (lot 7)

`nimble benchGenerationScheduler` runs the enclosed benchmark; for the
measurement below we built the same source on the preceding revision
`f88e991f726ff13cd4b37b7e901132928674689b` and this lot:

```sh
taskset -c 0-3 ./build/bench_generation_scheduler --threads=4 --reps=3 --width=128 --vocab=2048 --requests=16
taskset -c 0 ./build/bench_generation_scheduler --sampling --reps=5
```

AMD EPYC 9V74, Nim 2.4.0, runtime AVX512/FMA, release, four pinned CPUs
(one for sampling). Synthetic 2-layer RMS/SwiGLU GQA model, width 128,
vocab 2048, 16 independent queued requests, 32/39/46-token prompts and
4/8/12/16 new tokens (160 total), page size 8, greedy, compact INT8/INT4.
Compare serial generation, a manual caller-managed dynamic batch loop,
and the new scheduler (same maximum active count 4 or 8, no artificial
budget blockage). Model construction outside timing. Three rotated trial
orders on each version, baseline run before candidate; all trials verify
the exact same generated tokens as the serial oracle. The raw per-trial
samples are in [scheduler CSV](benchmarks/generation_scheduler_20261219_x86.csv).

Wall time includes admission, prefill, decode and collection (milliseconds,
lower is better). Ratios compare same-revision sequential and manual
paths with the scheduler.

| Precision | Active cap | Previous manual | Current serial | Current manual | Scheduler | Serial / scheduler |
|---|---:|---:|---:|---:|---:|---:|
| F32 | 4 | 138.64 | 141.22 | 99.42 | 97.04 | 1.46× |
| F32 | 8 | 115.26 | 137.07 | 75.52 | 74.63 | 1.84× |
| INT8 | 4 | 115.10 | 93.54 | 71.32 | 71.96 | 1.30× |
| INT8 | 8 | 102.27 | 94.64 | 60.54 | 60.02 | 1.58× |
| INT4 | 4 | 252.07 | 271.71 | 222.16 | 200.65 | 1.35× |
| INT4 | 8 | 240.22 | 276.28 | 199.81 | 190.93 | 1.45× |

Current manual/scheduler ratio 0.99–1.11×: no material overhead apparent
in this small workload, **not** evidence that the controller alone makes
model kernels faster. Previous manual/scheduler 1.26–1.70× includes the
greedy sampling improvement and page bookkeeping changes; the previous
revision was run separately, so noise matters. Measured peak allocated KV
payload was identical for the current manual and scheduler cases (114,688
or 204,800 bytes, respectively; reservations are larger). Policy and
budget enforcement are qualified in functional tests, not inferred from
timings. No real-weight or ARM64 measurements yet.

The no-penalty greedy path now selects the finite maximum in one scan
rather than allocating ranking arrays and sorting all logits. Tie-break
still selects the smallest token index, every logit is checked for
finiteness, RNG is unchanged; history penalties and non-greedy paths
retain the previous ranking code. The isolated benchmark executes 32
selections per sample, five samples, identical seeded logits and expected
token:

| Vocab | Previous ms | Current ms | Speedup |
|---:|---:|---:|---:|
| 32,000 | 72.409 | 3.591 | 20.16× |
| 128,000 | 348.301 | 14.277 | 24.40× |

[Sampling CSV](benchmarks/greedy_sampling_20261219_x86.csv). This is
sampler-only, not a 20× LM inference claim. Timings are local observations
not CI pass/fail gates or a cross-machine performance guarantee.

## Paired quantized projections and optional chunked prefill (lot 8)

Base: `5f08eda95c7bfbc53b1ea7d8c37b0f1a7444b870`. Same Nim 2.4.0
release build on AMD EPYC 9V74, CPUs 0–3, four worker budget,
hardware AVX512/FMA. Two ABBA campaigns: the pilot paired packed SIMD
at dimensions >=64, the qualified candidate retains that kernel only
at dimensions >=256 in both axes; all other pairing still requires
dimensions >=64 and sufficient output tiles to occupy the current pool.
No permanent weight unpacking. The benchmark checks each result against
the same layer's singleton projection (2e-6 relative/absolute mixture).
Run the same source on the base and candidate:

```sh
nimble benchQuantPairs
taskset -c 0-3 ./build/bench_quant_pairs 3 4
taskset -c 0-3 ./build/bench_chunked_prefill 4 5
```

[Direct results, all raw samples, pilot and qualified](benchmarks/quant_pairs_20261219_x86.csv).
Shapes 65x97, 256x256, 512x1024, 1024x4096; rows 1/2/4/8/17,
scalar and auto, packed and code-only INT8, INT4 codes. Repeated calls
per sample chosen to target 16M multiply-adds (1..100 calls);
three timed samples per case per round. Each speedup is base median /
candidate median, then median across rows >=2 and shapes. For packed
SIMD the 65x97 shape is excluded from the paired-kernel comparison
because the qualified candidate deliberately retains the original
kernel there. The combined column uses both campaigns only for
configurations whose dispatch was unchanged between candidates.

| Projection | Qualified median speedup | Combined median | Combined range |
|---|---:|---:|---:|
| INT4 scalar | 1.65x | 1.62x | 1.31–2.60x |
| INT4 auto | 1.47x | 1.42x | 1.10–2.90x |
| INT8 code-only scalar | 1.73x | 1.71x | 1.25–2.38x |
| INT8 code-only auto | 1.24x | 1.49x | 1.12–2.13x |
| INT8 packed scalar | 1.45x | 1.59x | 1.05–2.64x |
| INT8 packed auto (>=256x256) | 0.97x | 1.14x | 0.97–1.32x |

The packed-auto result is **uncertain**, not evidence of universal gain:
the qualified-only campaign gave a 0.83–1.16x range; its combined
result benefits from faster pilot and second-round measurements of
the same large-shape kernel. A singleton (which never pairs) comparison
itself had median 0.94x in that qualified campaign, indicative of host
variation. For example, code-only INT8 auto 1024x4096 with 8 rows
gave 28.23 then 5.37 ms on the candidate and 8.10/8.08 on the base.
Raw samples are preserved; no performance CI thresholds or broad
universal acceleration claim. On this evidence packed SIMD is restricted
to larger shapes, where the combined measurements show a modest gain;
ARM64 timings remain unmeasured.

### Chunked prefill responsiveness

[Raw samples](benchmarks/chunked_prefill_20261219_x86.csv).
Same candidate code, same two-layer GQA RMS/SwiGLU synthetic LM width
256/vocab 2048, 24 decode tokens from a short eight-token prompt already
active, then a 128-token prompt with another eight decode tokens.
Both capacity reservations fit quota, page size 16, greedy, fixed seed.
Compare chunk size 0 (whole prompt), 16 or 32 (one slice of the long
prompt per tick). Five rotating trials each; exact emitted tokens match
the whole-prompt oracle in all trials. Median of total time, longest
tick, gap between delivered short-request tokens (including first gap),
and time until the long prompt is ready, all milliseconds.

| Precision | Chunk | Longest tick | Total | Long prompt ready |
|---|---:|---:|---:|---:|
| F32 | off | 18.29 | 58.54 | 18.29 |
| F32 | 16 | 5.57 | 67.64 | 41.84 |
| F32 | 32 | 7.93 | 62.54 | 28.90 |
| INT4 | off | 54.57 | 91.55 | 54.57 |
| INT4 | 16 | 12.29 | 115.11 | 86.31 |
| INT4 | 32 | 22.75 | 109.93 | 80.41 |
| INT8 | off | 15.15 | 32.70 | 15.15 |
| INT8 | 16 | 3.58 | 37.94 | 25.25 |
| INT8 | 32 | 5.46 | 34.69 | 19.47 |

The 16-token mode reduced the maximum tick by 3.28–4.44x,
but total work took 15.6–25.7% longer, and prompt readiness was
delayed; the maximum short-token delivery gap closely matched the tick
measurement. Observed peak KV payload 163,840 bytes off versus 180,224
bytes chunked, due to different lifetime overlap (not a smaller KV
reservation). Explicit QoS/throughput tradeoff, not a latency SLA:
work per tick is bounded in tokens and rows rather than wall time.
No auto-enable or change to the original scheduler's default.

### End-to-end multi-session quantized generation

[All raw samples](benchmarks/quant_generation_20261219_x86.csv).
Same `bench_generation_batching` executable source on both revisions,
width 256, vocab 2048, prompt 64, 8 decode tokens, paged KV, batches
1/2/4/8 with uniform and ragged prompts, four pinned CPUs, three rotated
samples in each of two ABBA rounds on the qualified code. The pilot
measurements are separately labelled in the CSV. Same seeded greedy
tokens as the serial oracle within each run; same KV payload across
revisions. Ratios are base median / qualified median of six samples,
then median across eight workload/batch cases per mode.

| Precision | Mode | Prefill | Decode |
|---|---|---:|---:|
| INT4 | sequential sessions | 1.58x | 0.94x |
| INT4 | explicit batch | 1.37x | 1.23x |
| INT8 | sequential sessions | 0.94x | 0.94x |
| INT8 | explicit batch | 0.97x | 0.97x |

In INT4, the prefill gain is clear and multi-session decode benefits
when B>=2 (1.15–1.68x); singleton decode cannot use the paired kernel.
The INT8 end-to-end numbers do **not** establish a speedup: batch
prefill 0.87–1.35x and decode 0.89–1.07x, while serial baselines also
varied. This is consistent with the mixed packed SIMD isolated data;
do not generalize to real weights or ARM64. The scheduler's chunk
option was off throughout this comparison.

## INT8 output tiling and cache-aware AVX-512 four-row kernel (lot 9)

Base `bf293d7cd5de2658eca52e1c93717c390dfdde6a` (merged lot 8).
Nim 2.4.0, GCC 14.2, release, AMD EPYC 9V74, CPUs 0 or 0–3.
`backendAvx2` deliberately selects AVX2/FMA on the same host; this is
an ISA-controlled comparison, **not** measurement of a different,
AVX2-only physical CPU. Auto selects AVX-512/FMA. Neither ARM64 timing
nor real pretrained-weight timing was available in this environment.

### Direct packed projections

Run the exact same source on the preceding revision and the candidate:

```sh
nimble benchQuantInt8Tiled
taskset -c 0 ./build/bench_quant_int8_tiled 3 1
taskset -c 0-3 ./build/bench_quant_int8_tiled 3 4
taskset -c 0-3 ./build/bench_quant_int8_tiled 7 4 backendAuto
```

[Raw samples (pilot, qualified, auto recheck)](benchmarks/int8_tiled_20261219_x86.csv).
Packed-only deterministic matrices, scales and bias, no weight construction
in the timed interval: 65x97, 128x512, 256x256, 768x128, 768x768,
768x3072, 3072x768, 1024x4096, 768x32000 (FFN/attention/head-scale
shapes, not real checkpoint weights). Rows 1/2/4/8/17/64, except
the vocabulary-scale head stops at 8. Two ABBA rounds of three
samples (7 in the auto recheck); the pilot omitted 128x512 and
768x128 and used a broader dispatch. Each case checks every output
against its singleton reference. Ratios: median of six base samples
divided by median of six candidate samples, then median/range across
cases belonging to each dispatch path.

| Effective kernel | Threads | Cases | Median speedup | Range |
|---|---:|---:|---:|---:|
| AVX2 tiled | 1 | 46 | 3.32x | 2.09–3.66x |
| AVX2 tiled | 4 | 46 | 3.03x | 1.10–5.32x |
| AVX2 small fallback | 1 | 6 | 1.02x | 1.01–1.07x |
| AVX2 small fallback | 4 | 6 | 1.00x | 0.90–1.06x |
| AVX-512 quad (eligible mono cases) | 1 | 14 | 1.12x | 1.06–1.30x |
| AVX-512 remaining mono cases, unchanged kernel | 1 | 38 | 1.00x | 0.95–1.29x |
| AVX-512 multi-thread, unchanged kernel | 4 | 52 | 0.96x | 0.54–1.59x |
| AVX-512 multi-thread recheck, unchanged kernel | 4 | 52 | 0.99x | 0.62–1.69x |

The small AVX2 pilot was slower (e.g. 65x97 singleton ~0.57x in
mono), so the final selector requires both dimensions >=128 and
>=65536 elements. The broad AVX-512 quad pilot on 3072x768, rows >=4,
was ~0.71–0.74x on one core; four activation rows alone occupy 48 KiB.
The final quad selector is only 768..1024 input width, >=768 output,
effective budget one and at least four rows. Eligible cases all
improved in the qualified mono campaign. The previous AVX-512
singleton and pair C function instruction bytes were identical in
the GCC base/candidate builds (345 and 401 bytes respectively);
the 4-thread range nevertheless shows substantial host/scheduling
noise, and the extra independently repeated ABBA campaign moved
its median from 0.96 to 0.99. No per-shape universal non-regression
claim, absolute service SLA, or timed CI gate.

### End-to-end generation

```sh
taskset -c 0-3 ./build/bench_generation_batching --backend=avx2 --bits=8 --cache=paged --width=768 --vocab=8192 --prompt=32 --decode=4 --threads=4 --reps=3 --max-batch=4 --include-tokens
# Same command with --backend=auto on both revisions.
```

[Raw generation samples and exact generated token receipts](benchmarks/int8_tiled_generation_20261219_x86.csv).
Synthetic 2-layer GQA RMS/SwiGLU fixed-seed model, width 768,
vocab 8192, 32-token uniform and ragged prompts, 4 decode tokens,
B=1/2/4, paged KV. Same source on each revision, two ABBA rounds
with three trials each, each trial checks serial oracle parity.
All 24 backend/workload/batch/mode cases had identical generated
tokens and KV payload across revisions and rounds. Ratio of base /
candidate medians across six samples, then median across six cases
per mode.

| Backend | Mode | Prefill | Decode |
|---|---|---:|---:|
| AVX2 | sequential sessions | 2.97x | 2.16x |
| AVX2 | explicit batch | 3.01x | 2.28x |
| AVX-512 auto | sequential sessions | 0.97x | 1.02x |
| AVX-512 auto | explicit batch | 0.96x | 1.03x |

AVX2 gains apply to the previously scalar **packed INT8** path,
not to all training, model architectures or precisions. The AVX-512
auto campaign ran with four threads and therefore does not use
the new quad kernel; throughput near baseline with residual timing
variance (AVX-512 batch prefill range 0.82–1.02x). The generation
benchmark backend selection and optional token receipt are additive;
default CSV and behavior are unchanged. ARM64 and real pretrained
weights require separate qualification on accessible hardware/data.

## General-purpose machine learning: classical models, CNN and optimizers (lot 10)

NimML is a general machine-learning library, not an LLM-only runtime.
This campaign covers independent query processing, learning with
k-means++, convolutional forward/backward and stateful gradient updates.
No application API or thread-budget default changes. The implementation
retains the original stable first-minimum and vote tie-break, ordered
centroid and bias accumulations, random draws, and alias-sensitive
optimizer order. Work below the scheduler threshold remains serial.
Optimizer state shape/contiguity and completeness are checked before
mutating weights or the timestep; malformed state now raises ValueError.

- K-means: reuse fixed row norms, cache the scalar initialization center
  norm, fuse Lloyd assignment with the distance computation, and reduce
  each disjoint cluster in original input order (stable row buckets).
  The GEMM shapes during k-means++ are unchanged intentionally.
- KNN: transform GEMM cross-products into distances in place, use a
  bounded max-heap for small k (k <= Ntrain/4), with a stable full-sort
  fallback for large k or NaNs. Classification ties choose the smaller
  class; regression uses the original sorted summation order.
- Reference convolution: parallelize independent im2col rows, col2im
  images or disjoint channel planes, layout conversions and output
  gradient channel tiles; remove the redundant NHWC copy. No shared
  scatter-add destination between workers. Shared weight/bias gradient
  storage falls back to one ordered tile. Direct/fused/Winograd
  convolution algorithms unchanged.
- Stateful optimizers (SGD momentum, RMSProp, Adam/AdamW): fuse clipping,
  moment updates and zeroing within independent worker ranges for large
  tensors (>=65536 elements). The serial/small and alias-sensitive paths
  retain whole-tensor ordering. Plain SGD retains its original algorithm.

### Reproducible local measurement

```sh
nim c --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_general_training tools/bench_general_training.nim
# Copy the identical benchmark source into the baseline checkout.
taskset -c 0-3 ./build/bench_general_training 7 1
taskset -c 0-3 ./build/bench_general_training 7 4
```

[Raw samples, allocations and checksum receipts](benchmarks/general_training_cpu_20261219_x86.csv).
Base `d2f8dff30838d2c27d8fdd6f98f7ffd226d25569` (merged #94);
AMD EPYC 9V74, runtime auto ISA, affinity CPUs 0–3; ABBA per
thread budget, 7 measured trials per run after two warm-ups. Median
of 14 raw samples per revision and case. The k=1/no-iteration and
shared-gradient-storage guards were added after timing; neither affects
these measured workloads. Time includes the benchmark's
result checksum (full tensor for the classical model and layout helpers,
sampled scalar for optimizer or training loss). Checksums agree for all
54 case/budget combinations in both rounds. Checksums are not a proof
of complete training equivalence: independent correctness tests compare
all outputs/gradients/moments for the selected cases, including exact
ties, NaN fallback, empty centers, state aliases and malformed states.

| Workload | 1 thread base → candidate (ms) | 4 threads base → candidate (ms) | 4-thread speedup |
|---|---:|---:|---:|
| KMeans N4096 D32 k16, 5 Lloyd iters max | 19.055 → 8.816 | 13.949 → 5.462 | 2.55x |
| KMeans N4096 D64 k32, 5 Lloyd iters max | 114.922 → 34.109 | 101.076 → 14.645 | 6.90x |
| KNN N8192 Q128 k3 D32 | 122.839 → 4.849 | 120.288 → 2.659 | 45.24x |
| KNN N8192 Q128 k16 D32 | 120.238 → 5.385 | 118.507 → 2.428 | 48.81x |
| KNN N1024 Q64 k512 D32 (full-sort fallback) | 5.836 → 5.437 | 5.816 → 1.636 | 3.55x |
| CNN train N1 C32 48x48 (32 output channels) | 8.847 → 8.112 | 7.916 → 5.812 | 1.36x |
| CNN train N8 C16 28x28 | 13.067 → 11.804 | 11.555 → 7.468 | 1.55x |
| Adam clip + zero 262144 params | 0.194 → 0.206 | 0.283 → 0.136 | 2.09x |
| RMSProp clip + zero 262144 params | 0.114 → 0.115 | 0.267 → 0.101 | 2.65x |
| Momentum SGD clip + zero 262144 params | 0.075 → 0.078 | 0.256 → 0.094 | 2.71x |
| Adam clip + zero 2097152 params | 1.659 → 1.805 | 1.090 → 0.825 | 1.32x |
| MLP train batch64 512/1024/1024/32 | 20.602 → 21.544 | 12.114 → 11.858 | 1.02x |

For small jobs the avoided pool dispatch is a major part of the
classical-model gains; the bounded heap also improves one-thread KNN
by 22–25x for the two small-k large-train cases. KMeans buffers went
from 100 to 69 allocations per run for N4096 D64 k32, KNN from 6 to 5,
and CNN training from 14 to 13. Allocations are actual NimML tensor
buffer counts, not process RSS or sequence allocation counts.
The large optimizer cases on **one thread** measured about 4–8% slower
despite retaining the unfused algorithm, and the large MLP case about
5% slower; four-thread optimizer gains were 1.32–2.71x, while MLP
throughput was essentially flat. Do not extrapolate these timings to
all hardware, real datasets, ARM64 or every model shape; no absolute
non-regression guarantee or timing-based CI gate. The multi-core
optimization is retained for its net benefit; the single-core
observations are explicitly recorded for follow-up profiling.

## Classical numerics and multicore trees (2026-12-19)

Same benchmark source (`tools/bench_classic_numerics.nim`) copied to
base commit `5c1c546093493330b0d840d57b90ae6a556c7e62` and candidate.
Nim 2.4.0, GCC, release -O3, atomic ARC, AMD EPYC 9V74 x86-64,
CPU affinity 0–3, runtime auto ISA. For each thread budget (1, 4),
ABBA (base/candidate/candidate/base) with one warmup and three measured
samples per binary invocation. Table uses median of all six samples per
revision/case; fit+predict and the checksum are inside timing. Forest-only
prediction constructs its model outside the measured interval. All 48
non-PCA case/budget combinations produce identical output checksums
between revisions (including the regressions); PCA factors can change
sign/basis and are verified by reconstruction, orthogonality and analytic
variance tests instead. Raw samples: [CSV](benchmarks/classic_numerics_20261219_x86.csv).

| Workload (4 threads) | Base ms | Candidate ms | Base / candidate |
| --- | ---: | ---: | ---: |
| tree classify N4096 D48 | 107.831 | 37.368 | 2.89x |
| tree regress N4096 D48 | 115.986 | 50.088 | 2.32x |
| forest classify N4096 D48 20 trees | 391.184 | 111.446 | 3.51x |
| forest regress N4096 D48 20 trees | 313.693 | 84.336 | 3.72x |
| forest classify predict N4096 D48 | 3.396 | 0.719 | 4.72x |
| forest regress predict N4096 D48 | 3.123 | 0.721 | 4.33x |
| logistic N2048 D32 20 epochs | 6.349 | 5.283 | 1.20x |
| linear ridge N4096 D64 | 3.425 | 4.409 | 0.78x |
| PCA N4096 D64 k8 | 5.166 | 5.814 | 0.89x |
| PCA N32 D128 k8 | 24.808 | 1.197 | 20.72x |

The small trees/forests range from 0.89–1.10x for fit+predict at four
threads, and large forest predictions from 1.31–1.66x at one thread.
The new guarded default linear solver costs about 20–35% on these ordinary
single-thread cases; the explicit legacy solver remains available.
Tall PCA is 22–56% slower at one thread (absolute cost ~6 microseconds
for the smallest case). Logistic regression is about 4–5% slower on the
two larger one-thread cases and faster with four threads here. The
numerical checks are intentional, not pure speed optimizations.

Independent same-data checks: for the exactly representable near-collinear
design used in the regression test (x2 = x1 +/- 1/4096, y = 3*x1 - 2*x2 +
0.125), the base default raises a singular-matrix error; the new default
returns weights [3,-2,0.125] with max absolute training prediction error 0.
On four rows with symmetric sign combinations of features 2*s and s,
base covariance PCA reports zero explained ratios/variance at s=1e-30
and 1e30; the candidate gives [0.8,0.2] and sample variances approximately
6.66667e-60 and 6.66667e60 respectively. This is the reason to accept the
measured overhead. Direct SVD is reference quality, not an accelerated
general-purpose LAPACK substitute.

These are synthetic local measurements, not guaranteed speedups, and not
hardware results on ARM64. Do not select a global thread count from this
table alone.

Follow-up LU correctness fix: the timing campaign above used commit
`0528afe48598e5c326a53d9b37e4d55260c48425`, before correcting the
application of successive pivot swaps in LU forward substitution. All 56
case/budget checksums were rechecked on the corrected code and match that
candidate exactly; the follow-up run overlapped test compilation and is
not used for speed claims. A dedicated later-pivot/multi-RHS and inverse
oracle was added, and the complete local suite rerun.

## Classical workflows and CSR (2026-12-19)

`tools/bench_classic_workflows.nim` compares existing dataset transform
fitting against direct matrix fitting; and existing dense GEMM against
the new opt-in CSR×dense kernel. AMD EPYC 9V45 x86-64, Nim 2.4.0, GCC,
release -O3, atomic ARC, affinity CPUs 0–3, runtime auto ISA. Budgets 1
and 4. One warmup, seven alternating-order timed pairs per shape/density
and budget; full output checksum included in each measurement. CSR
conversion is deliberately outside timing (preexisting reusable sparse
matrix). Integer/binary-fraction test values allow exact comparisons.
Raw samples (including the pilot before the sparse multi-RHS locality
optimization) [CSV](benchmarks/classic_workflows_20261219_x86.csv).
All 42 case/budget checksums match across paths, both campaigns, and every
repeat.

| Workload, 4 threads | Existing dense/dataset ms | CSR/matrix ms | Speedup |
| --- | ---: | ---: | ---: |
| Standardize fit N128 D8 | 0.042 | 0.002 | 18.81x |
| Standardize fit N2048 D32 | 0.795 | 0.129 | 6.16x |
| Standardize fit N8192 D128 | 4.775 | 1.935 | 2.47x |
| Min-max fit N8192 D128 | 5.631 | 1.949 | 2.89x |
| CSR 4096x512, 0.1%, K8 | 0.677 | 0.073 | 9.22x |
| CSR 4096x512, 2%, K32 | 1.241 | 0.480 | 2.58x |
| CSR 4096x512, 10%, K32 | 1.055 | 1.005 | 1.05x |
| CSR 4096x512, 50%, K32 | 1.169 | 4.194 | 0.28x |

At 1% or below, sparsity reduces work dramatically (K1 at 0.1%: ~128x
at four threads, ~419x single-thread; very short durations/older kernel
are sensitive to overhead and host noise). At 2%, K8 ~5.04x and K32
~2.58x four threads. At 50%, K8/K32 are slower than dense GEMM despite
the multi-RHS locality change improving the pilot's 50% K32 time
from 10.0 to 4.19 ms (not a formal isolated optimization benchmark).
At 10% K32 approximately break-even; no automatic density dispatch
or general sparse speed claim. In the 0.1% case N4096 D512 with 2073
nonzeros CSR payload 57,652 bytes vs 8,388,608 bytes dense (~145x less);
at 50% CSR payload exceeds dense. No conversion/total RSS measurement.
Choose the representation and thread budget based on repeated target
workloads. These are synthetic x86 results, not ARM64 hardware numbers.

For transform fits the gain is eliminating per-row Dataset copies, not
multicore acceleration. Both APIs retain exactly the same numerical
statistics; final benchmark speedups range 2.34–19.52x. Absolute times
for small shapes are very short, so compare real workloads. No change
to the existing fit or dense GEMM path. No dataset-scale NB quality or
training throughput benchmark is claimed; analytical and deterministic
tests cover the new model.

## Supervised estimators (lot 13, 2026-12-19)

`nimble benchSupervisedEnsembles` (or compile then run
`taskset -c 0-3 build/bench_supervised_ensembles 1 5` and repeat with 4).
Nim 2.4.0, release O3, AMD EPYC 9V45 x86, CPU affinity 0–3, auto backend
and deterministic execution contexts of 1/4 threads. Five measured
alternating pairs after a warmup, no concurrent local test campaign.
Fit time excludes data generation, conversion and predictions; prediction
time excludes checksum and quality computation. [Raw CSV](benchmarks/supervised_ensembles_20261219_x86.csv).

Synthetic SVM train 512×256 / query 4096×256, ~2% candidate nonzero
noise features and sign signal in column zero, fixed disjoint RNG seeds.
All 20 runs have the same predicted label checksum, 100% accuracy on
this easy holdout, 15 sweeps, projected KKT violation 0.00076069
(tolerance 0.001). Median fit/prediction time in ms:

| Budget | Dense | CSR | Dense/CSR fit ratio |
|---|---:|---:|---:|
| 1 | 15.23 / 3.28 | 1.10 / 0.154 | 13.82x |
| 4 | 15.40 / 3.03 | 1.04 / 0.173 | 14.86x |

Coordinate descent training remains serial. The gain is primarily
algorithmic sparse iteration, not parallel training; at this size sparse
inference is cheaper than thread overhead, and dense four-thread
prediction only slightly faster. Conversion and total RSS are not measured.

Synthetic additive regression train 1024×8 / independent test 2048×8,
four threshold features with additive weights 1–4. One depth-2 CART vs
30 depth-2 trees, rate 0.3. Test MSE 5.06221 vs 0.0144088; respective fit
medians 1.40 vs 39.62 ms at one thread and 0.883 vs 32.75 ms at four
threads. This compares different model capacities, not equal compute or
an implementation-only speedup. Prediction medians 0.023 vs 0.256 ms
(one thread) and 0.024 vs 0.188 ms (four threads). Checksums identical
across budgets within each model. These are small synthetic examples,
not evidence of universally better boosting or calibration, nor ARM64
hardware timings. No previous SVM/boosting implementation is being
replaced; existing estimator paths remain unchanged.

## Classic model persistence (lot 14, 2026-12-19)

`nimble benchClassicPersistence` compiles the codec benchmark; run the
binary with arguments `1 5` and `4 5` for explicit thread budgets and
five measured samples following one warmup. AMD EPYC 9V45 x86, Nim
2.4.0 O3, CPU affinity 0–3, auto backend/deterministic contexts. Same
benchmark source compiled on the previous merge d36d6a3 with
`-d:classicLegacyBench` (KNN only) and the candidate. Two process-order
campaigns ABBA and BAAB, 20 measured samples per case/budget/revision
after all local tests completed, no local concurrent compilation.
[Raw CSV](benchmarks/classic_persistence_20261219_x86.csv).

Synthetic 8192×32 train, 128×32 or one query, k=5. Legacy KNN prediction
medians in ms (all base/candidate checksums identical):

| Queries / budget | Base | Candidate | Relative time |
|---|---:|---:|---:|
| 1 / 1 | 1.618 | 1.678 | +3.7% |
| 1 / 4 | 1.724 | 1.684 | -2.3% |
| 128 / 1 | 4.608 | 4.617 | +0.2% |
| 128 / 4 | 3.116 | 3.275 | +5.1% |

Some timing instability was observed (e.g. first campaign candidate
four-thread Q128 batches 4.540 and 3.049 ms); preserve the raw values
rather than remove outliers. The added shape/stride/label checks are
retained for correctness and memory safety; modest possible overhead
is accepted for that benefit. No speedup claim or guarantee of zero
timing regression.

Codec medians at four-thread context (encoding/decoding themselves
are serial; checksums/byte re-encoding measured outside timer):

| Model | Exact artifact bytes | Encode ms | Decode ms | Prediction ms |
|---|---:|---:|---:|---:|
| Standardize + KNN 8192×32 (Q128) | 1,082,062 | 7.675 | 5.779 | 3.844 |
| Forest 30 trees depth 5 (Q1024) | 13,423 | 0.108 | 0.084 | 0.339 |
| RBF SVM 128×12 (Q512) | 9,451 | 0.062 | 0.045 | 0.391 |

Across 1/4 budgets and all repetitions, each model's prediction
checksum and re-encoded bytes matched the original in-memory model.
This measures in-memory encoding including SHA-256, not disk fsync,
network, peak RSS, full training cost, real datasets, or ARM64 hardware.
