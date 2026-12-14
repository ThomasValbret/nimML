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
