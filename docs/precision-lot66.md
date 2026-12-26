# Lot 66 — verified ISA dispatch and normalization boundaries

## Scope

The lot-65 API discontinuity at nine rows came from coupling verification caching and serial pool bypass to the eight-row SIMD admission. The optimized precise normalization path now caches verification at every row count and bypasses the pool wrapper for serial work (one row or estimated work < 65536), using the existing scalar-work threshold. The SIMD admission remains at eight rows: this isolates dispatch changes from a larger kernel-policy change. Above the work threshold keep existing pool semantics. Legacy opt-out still uses uncached normalization dispatch and the original row loop wrapper. No precision, reduction-order, fallback, memory-budget or dependency changes.

A bounded per-thread cache in backend/precision/ordered_contract.nim stores verified capabilities indexed by requested CpuIsa, shared with ordered_attention.nim. General dispatch is unchanged to avoid widening CI scope. Ordered contractions and attention reuse it as well. Never cache or trust unverified TLS overrides; unsupported ISA resolves exactly as before. Same assumption as process-wide dispatch: CPU/OS feature support remains stable across the execution domain. Cache has no heap allocation, no lock, and no per-call probing after first verification of each request. Public resolveForcedIsa remains an uncached reference. No new assembly kernels or claims about cold-start cost.

The experimental `preferAvx2Norm32=true` flag is available on typedLayerNormForward and typedTransformerConfig. It narrows only eligible contiguous small FP32 precise LayerNorm on an automatic AVX512-capable backend. It never changes FP64, scalar/ARM, explicit backends, forced-ISA builds, or standard normalization. Default false. Legacy opt-out takes precedence. Checkpoint v1 stores the boolean; absent means false, malformed types are rejected. This is a conservative opt-in candidate, not an autotuner and not a universal CPU ranking.

## Qualification

Existing tests extended for bitwise outputs and cache VJP around n=7/8/9/10/16/32/64 and widths 3/16/17/65/1023/1024/1025/1026, auto/explicit hardware backends, overrides including unsupported ISA, and full Transformer model gradients and checkpoint compatibility. Existing attention/contraction tests qualify shared dispatch. No local Nim compiler available in the agent environment; compilation and native qualification remain pending CI/VPS. Do not treat proposed results as measured.

## Campaign 1560

- Reuse the lot64 Decimal85 raw and Transformer trace, stress (FMA, scalar, bounds, ASan/UBSan), and attention/contraction regression commands.
- lot66-norm seeds 17/43: 8 row counts × 10 widths × 3 thread counts × capture 0/1 × 2 dtypes. A/A and B/B replicas, 12 balanced repetitions. API arms legacy precise uncached vs new precise; n>8 is the exact lot65 normalization path, n<=8 legacy is pre65 (do not mislabel as lot65-vs66). Dispatch phase directly compares repeated uncached hardware verification to warm verified lookup. On dual-capable x86, native ISA phase times pre-resolved AVX512 and AVX2 kernels directly in paired runs for 17 widths ≥16, both dtypes and capture modes; no context switches/dispatch in timing. On other hardware skip that comparison, never synthesize unsupported timings.
- lot66-decode seeds 17/43: two-block d64/128/256/512, 1/4/8 threads, prefixes 8/32 plus 128 for d64/128. Decode only, four arms comparing current precise default vs opt-in narrow FP32 with FP64 no-op control. Not a complete-model comparison to a separately compiled lot65 binary. No prefill timing or PyTorch speed claim. Compare per-geometry paired medians and A/A dispersion, no arbitrary speed gate.
- No new dependencies, reuse compiler cache and existing proof publication. CI planner determines affected shards; the general dispatch file remains byte-identical to the merged base. Avoid modifying workflow or reducing correctness gates.

Deferred: GEMV/QKV/FFN kernel redesign and cross-entropy/logsoftmax arithmetic until measured profile evidence or a separate lot. The candidate ISA preference should not become universal by default from a single host. For decode attribution, compare an exact previous binary and profile dispatch/affines/allocations before altering contraction math.
