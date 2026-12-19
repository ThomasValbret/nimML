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
