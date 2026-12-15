# CPU multicore — phase 1

Reuse the existing persistent ThreadPool and ExecutionContext; no OpenMP or extra dependency. Small and nested work remains serial. The worker inherits the submitting thread's selected ISA for the duration of a job. New parallel loops own distinct output slices, with no change in accumulation order within each output. No guarantee of concurrent mutation of the same model.

- GEMM: for narrow M (up to MC) and sufficiently large work, share packed A/B and distribute NR-aligned column groups. The large-M row scheduler is unchanged. K panels retain their original ordering.
- QuantLinear: divide rows and output channels; the INT8 packed SIMD kernel works on channel ranges; INT4 and codes-only INT8 keep the scalar oracle. Respect the selected ISA.
- Dense/online attention: independent batch/query/head tasks; only head zero writes the shared active mask (masking is head-independent). Backward groups query heads by KV head, so GQA accumulation does not race.
- SSM: distribute independent batch/channel recurrences in both forward variants, not time steps. Alias cases remain serial; the associative scan uses private scratch per chunk, and serial fallback for large scratch. Incremental step and time-axis parallel prefix scheduling are not changed.
- Paged attention: the cache is read-only during parallel batch/query/head execution; retain direct page access, ring handling and the existing serial cache writes.
- Optimizers: SGD with momentum, RMSProp, Adam/AdamW moment kernels split independent element ranges of one tensor; preserve parameter iteration order, use vector-aligned boundaries, fall back on aliasing.
- SSM backward: independent (batch, channel) adjoint tasks; shared gC and gD accumulations are separated into ownership-preserving passes with original per-element order. Preserve the old serial interleaving on aliased storage.
- Remaining: full 2D GEMM tiling, MoE expert scheduling, SSM incremental step and time-axis prefix scheduling, graph scheduling, worker memory/RNG context propagation, workspace lifecycle and tuning.

Usage: `newExecutionContext(threads = 8, backend = backendAuto)` and `withContext(ctx): ...`. `threads=1` is the reference path. Run `nimble test`, `nimble testSimd`, `nimble testBounds`, `nimble testSanitize`. Run `nimble benchMulticore` to print median decode latencies for 1, 2, 4, 8 and 16 threads; use a fixed CPU allocation. No measured gain claimed until benchmark execution.

Thresholds are provisional: 65,536 estimated scalar operations, 32 output channels for narrow-M GEMM / quantization. Memory budget does not account for Nim seq scratch or existing TLS packing buffers. This phase is subject to CI and target-hardware benchmark qualification.
