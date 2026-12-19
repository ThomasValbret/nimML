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
