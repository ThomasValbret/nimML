# Generation session & KV cache policy

## Why

`PagedLanguageCache` can run attention on KV pages without materializing a dense
context, but the public `generate` path historically always allocated a
contiguous `LanguageCache`. `GenerationSession` selects the cache, keeps decode
state across calls, and reimplements `generate` on top.

## Quick use

```nim
# Drop-in (default = contiguous KV — same tokens as before for a given seed)
let out = generate(m, prompt, maxNew, temperature = 0, seed = 7)

# Explicit paged KV
let outPaged = generate(m, prompt, maxNew, temperature = 0, seed = 7,
                        policy = pagedCachePolicy(pageSize = 16))

# Stateful / progressive
let s = newGenerationSession(m, prompt, capacity = prompt.len + 64,
                             samplingConfig(temperature = 0.8, topP = 0.9),
                             policy = autoCachePolicy(pagedMinCapacity = 64),
                             seed = 1)
discard s.generateN(16)
discard s.step()           # one more token
stream(s, 8) do (tok, i): discard
truncate(s, prompt.len)    # keep prefix, re-prefill KV
let branched = fork(s)     # cloned RNG + re-prefill
reset(s, keepPrompt = true)
```

## Cache policy

| Kind | Behaviour |
|------|-----------|
| `gckContiguous` | Full KV allocation (default for `generate`) |
| `gckPaged` | Lazy pages; attention via `coreFromPages` (`materialize` stays oracle-only) |
| `gckAuto` | Paged if `capacity >= pagedMinCapacity` **or** estimated contiguous bytes `>` `memoryBudgetBytes` |

Contiguous vs paged greedy (`temperature = 0`) must yield the **same tokens**.
Logits match within ~`1e-5` abs (same bound as existing paged tests). Non-greedy
sampling can diverge across cache kinds because float reduction order differs;
use contiguous when bit-identical draws matter.

## RNG & ExecutionContext

The session owns a `Rng`, or accepts an injected `rng=` (no process singleton).
When `ExecutionContext` lands, pass `rng = ctx.rng` / `ctx.rngStream(id)` and
reuse `rngToJson` / `rngFromJson` for checkpoints — do not call
`getDefaultExecutionContext` from generation code.

## Reset / truncate / fork

- `reset(keepPrompt=true)`: clear KV, re-prefill the original prompt.
- `truncate(len)`: keep `tokens[0..<len]`, rebuild KV by re-prefill (simple prefix reuse).
- `fork`: new session on the same tokens + cloned PCG state.
- Paged **ring** caches: truncate/fork/reset are unsupported (open a new session).

## Phase-specific CPU profiles (opt-in)

The default remains unchanged. To calibrate the actual session path, supply a
factory that creates a **fresh private model** with the same architecture,
weight/quantization mode and target workload as production. The probe never
uses the live session or its RNG. Set the same prompt length, cache policy,
capacity, sampling config, ISA, memory limit and determinism as deployment.
For decode, leave at least one free slot after the measured tokens so every
timed step also computes the next logits.

```nim
import nimml

# makePrivateModel() builds a fresh model, e.g. loads the same weights and
# freezes it to INT4 if production uses compact INT4.
let factory = proc(): LanguageModelLayer = makePrivateModel()
let policy = pagedCachePolicy(pageSize = 16)
let sampling = samplingConfig(temperature = 0.8, topK = 40)
let cap = prompt.len + 128
let poolThreads = min(8, cpuProfileBudget())
let prefill = profileCpuThreads(
  generationCpuProbeFactory(factory, prompt, cap, sampling, policy),
  maxThreads = poolThreads, poolThreads = poolThreads)
let decode = profileCpuThreads(
  generationCpuProbeFactory(factory, prompt, cap, sampling, policy, decodeTokens = 8),
  maxThreads = poolThreads, poolThreads = poolThreads)
let profiles = generationThreadProfiles(prefill, decode)
let ctx = newExecutionContext(threads = poolThreads)
withContext(ctx):
  let session = newGenerationSession(productionModel, prompt, cap, sampling,
    policy = policy, profiles = profiles)
  echo session.generationThreadBudgets
  discard session.generateN(32)
  # Also works on existing sessions, without rebuilding KV:
  session.setGenerationThreadProfiles() # clear; restore caller's budget
shutdown(ctx)
```

- `generate(..., profiles = profiles)` also accepts the pair. Both profiles
  are validated before construction or replacement. A profile stores only
  the required adoption metadata in the session, not raw timing samples.
- Prefill (initial, reset, truncate, fork) and each cached decode compute
  run in their corresponding scoped cap. The calling context, RNG, ISA,
  memory limit and pool are not replaced; the streaming callback runs
  outside the scoped cap. Fork inherits the pair; reset/truncate keep it.
- A phase rejects an incompatible context (including an enclosing cap below
  the recommendation) **before** changing tokens, KV or RNG. Clearing the
  profiles does not need the previous context. Recalibrate when workload,
  cache/quantization, hardware or execution policy changes. Profiles are
  explicit runtime choices, not automatic model-specific tuning.
- The model/session is still mutable: concurrent operations on the same
  instance are not supported. Ring sessions retain their previous lifecycle
  restrictions.
- `generationCpuProbeFactory(..., decodeTokens = 0)` times allocation +
  prefill; a positive value times sampling + cached steps after an untimed
  prefill with no EOS stop. Model creation is outside the measurement.

See [CPU_PROFILING.md](CPU_PROFILING.md) and `nimble benchGenerationProfiles`
for calibration methodology. No timing threshold is enforced in CI.

## Multi-session generation (opt-in)

A batch is a set of independent sessions, not one shared history. Existing
`generate`, `step` and `newGenerationSession` calls remain available unchanged.

```nim
import nimml

let cfg = samplingConfig(temperature = 0.8, topK = 40)
let requests = @[
  generationRequest(@[1, 2, 3], 128, cfg,
    pagedCachePolicy(pageSize = 16), seed = 7),
  generationRequest(@[9, 8], 96, cfg,
    pagedCachePolicy(pageSize = 32), seed = 8)]
let ctx = newExecutionContext(threads = 4)
withContext(ctx):
  let sessions = newGenerationSessions(model, requests, maxBatchSize = 8)
  let first = stepBatch(sessions)           # one token per unfinished session
  let next = generateBatchN(sessions, 10)  # one unpadded seq per session
  streamBatch(sessions, 8, proc(sessionIndex, token, index: int) =
    echo sessionIndex, ": ", token)
  # An existing session can join the next round; completed ones can leave.
shutdown(ctx)
```

- Decode batches group by **model identity, resolved cache kind and scoped
  CPU budget**. Prompt construction additionally groups by equal prompt
  length: ragged prompts are not padded. Sessions in a decode group can
  have different positions, capacity, page sizes, ring policies, sampler
  parameters and seeds. Each session retains its own caches and RNG.
- One batched projection/FFN/head pass per compatible microbatch; dense
  attention and paged attention dispatch across rows and heads with
  independently addressed histories (no copying/materialization of KV).
  The online attention variant preserves its selected per-row kernel.
  Absolute position, RoPE, masking and local windows use each row's actual
  offset. Singletons use the existing cached path.
- `maxBatchSize` (default 8) caps rows per model execution, **not** total
  session memory. Each session's capacity and policy still apply; choose
  the microbatch size according to workspace memory and throughput needs.
  For bounded automatic admission and round-robin service, use the separate
  [generation scheduler](GENERATION_SCHEDULER.md). No background request
  thread or async server is supplied. Do not execute simultaneous calls on
  the same mutable model or sessions, including from the callback.
- Return values follow input order; `stepBatch` returns -1 for previously
  finished sessions. EOS or reaching capacity terminates only that row.
  `generateBatchN` and `streamBatch` emit no padding or inactive tokens.
  The streaming callback executes outside model and scoped-budget regions.
- Duplicated sessions and shared RNG objects within the batch are rejected.
  All active rows are preflighted and their draws staged on RNG copies
  before any cache write. If execution fails in a microbatch, its caches
  are invalidated and its token/RNG state is unchanged; earlier successful
  microbatches remain committed and later groups untouched. Terminal draws
  commit after successful model groups. Recovery: reset/truncate non-ring
  sessions or create new ones; never retry against an invalid cache.
  There is no all-batch rollback.
- Evaluation logits agree within floating-point tolerance; different batch
  shapes/ISA can change reduction order, so arbitrary sampled trajectories
  are not guaranteed bit-identical. The tests verify logits, exact token
  parity on seeded fixtures, independent RNGs and zero KV materializations.
- The model-level `cachedAppendBatch` / `cachedStepBatch` APIs take one
  independent single-sequence language cache per row (all contiguous or
  all paged), with a common append length and independent prior lengths.
  The model must be in evaluation mode. The same cache may not occur twice.

For profiling the **actual multi-session path** rather than a single session,
use `generationBatchCpuProbeFactory(privateModelFactory, requests,
maxBatchSize = 8, decodeTokens = 8)` with `profileCpuThreads`. Use seed-only
requests without EOS or adopted profiles, a private model factory and
sufficient free slots for every timed cached step. Use `decodeTokens = 0`
for prefill. As for single-session profiling, adoption is explicit; calibrate
the expected group size and workload and use compatible budgets on sessions
that should share a microbatch. See [CPU_PROFILING.md](CPU_PROFILING.md).


## Resumable prefill (optional)

Most callers should use the scheduler with `prefillChunkSize`, or the
existing whole-prompt constructors. For a custom controller:

```nim
let h = beginGenerationPrefill(model,
  generationRequest([1, 2, 3, 4, 5], 64, seed = 42))
advanceGenerationPrefillBatch([h], 2)
echo h.prefillProgress() # (consumed: 2, total: 5)
advanceGenerationPrefillBatch([h], 3)
let session = finishGenerationPrefill(h)
echo session.generateN(4)
```

- A handle owns independent, seed-only cache state and the prompt; no
  prompt execution at construction. Only the complete handle can transfer
  its ready session once; no RNG draw or KV copy during prefill.
- Each advance executes a common positive append length, with independent
  prior offsets, for handles of the same model, resolved cache kind and
  adopted prefill thread budget. Duplicate, stale or completed handles,
  oversized counts and incompatible groups fail preflight. The controller
  chooses grouping and row/token limits; the low-level API does not impose
  a scheduler quota.
- Only final prompt logits are retained. A catchable computation error
  invalidates every cache in the executing microbatch. Never retry a
  poisoned handle; discard it. Abandoning a handle releases its cache
  when the last reference is dropped. Use `kvStorageBytes(h)` to observe
  the currently allocated payload. Same model ownership rules as sessions.
- Results agree within the existing evaluation tolerance, with exact
  seeded token parity checked on fixtures; arbitrary batch-size/ISA
  trajectories are not promised bit-identical.
