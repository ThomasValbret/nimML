# CPU multicore

## Phase 1 (merged baseline)

Reuse the existing persistent ThreadPool and ExecutionContext; no OpenMP or extra dependency. Small and nested work remains serial. The worker inherits the submitting thread's selected ISA for the duration of a job. New parallel loops own distinct output slices, with no change in accumulation order within each output. No guarantee of concurrent mutation of the same model.

- GEMM: for narrow M (up to MC) and sufficiently large work, share packed A/B and distribute NR-aligned column groups. The large-M row scheduler is unchanged. K panels retain their original ordering.
- QuantLinear: divide rows and output channels; the INT8 packed SIMD kernel works on channel ranges; INT4 and codes-only INT8 keep the scalar oracle. Respect the selected ISA.
- Dense/online attention: independent batch/query/head tasks; only head zero writes the shared active mask (masking is head-independent). Backward groups query heads by KV head, so GQA accumulation does not race.
- SSM: distribute independent batch/channel recurrences in both forward variants, not time steps. Alias cases remain serial; the associative scan uses private scratch per chunk, and serial fallback for large scratch. Incremental step and time-axis parallel prefix scheduling are not changed.
- Paged attention: the cache is read-only during parallel batch/query/head execution; retain direct page access, ring handling and the existing serial cache writes.
- Optimizers: SGD with momentum, RMSProp, Adam/AdamW moment kernels split independent element ranges of one tensor; preserve parameter iteration order, use vector-aligned boundaries, fall back on aliasing.
- SSM backward: independent (batch, channel) adjoint tasks; shared gC and gD accumulations are separated into ownership-preserving passes with original per-element order. Preserve the old serial interleaving on aliased storage.
- Phase 2 addresses the remaining CPU scheduling items below.

Usage: `newExecutionContext(threads = 8, backend = backendAuto)` and `withContext(ctx): ...`. `threads=1` is the reference path. Run `nimble test`, `nimble testSimd`, `nimble testBounds`, `nimble testSanitize`. Run `nimble benchMulticore` to print median decode latencies for 1, 2, 4, 8 and 16 threads; use a fixed CPU allocation. No measured gain claimed until benchmark execution.

Phase 1 thresholds were provisional; the current implementation uses the phase 2 policies below.


## Phase 2 — adaptive CPU scheduling

The public Float32 tensor and layer APIs remain unchanged. `threads` is a total
budget including the caller, with a maximum of 64 participants in the pool.
`threads=0` detects available CPUs; use `threads=1` for the serial reference.
The same persistent pool schedules work at one level at a time: nested work is
serial, so expert and graph scheduling cannot create nested thread teams.

- **GEMM:** large narrow matrices (M <= 4) use vector AXPY column slices with
  full K ownership and no weight repacking. Medium/wide shapes use 2D tiles
  when row blocks alone cannot fill the team. Large row-blocked shapes keep
  shared B packing. Transposition for `matmulBA` uses disjoint destination rows.
  The order of K accumulation is preserved, but SIMD/FMA can change rounding.
- **SSM:** long thin or large-scratch sequences use fixed 128-token affine
  summaries, an ordered prefix of block states, then parallel replay; scratch
  scales with number of blocks rather than every time step. The prefix order
  is independent of thread count. It is numerically equivalent (within floating
  point tolerance) rather than bit-identical to the sequential recurrence.
  Causal convolution, ZOH discretization, input packing, step/state update and
  independent gradient passes are split by output ownership. Aliased paths
  keep their serial implementations.
- **MoE:** row-wise routing selection and independent expert forward, cache
  reconstruction and backward work use the pool. Contributions are combined in
  the original expert order. Shared experts, tied/overlaid parameters, aliasing
  and bounded-memory expert scheduling retain serial execution. Router noise
  and capacity admission remain ordered.
- **Manual graph:** independent, consecutive ready nodes can run concurrently;
  gradient contributions are reduced in the original reverse-topological order.
  Only layers explicitly implementing `parallelGraphSafe` take this route
  (Dense, DenseFused, SeqLinear); the default is false. Shared layers, aliased
  parameters, memory-constrained contexts and autograd graphs are conservative
  serial fallbacks. Custom opt-in layers must own their mutable state, must not
  mutate their input or share writable storage, must be thread-safe, and must
  not consume a shared mutable RNG. The scheduler does not promise concurrent
  mutation of one model by independent callers.
- **Runtime:** workers inherit selected ISA, logical execution context,
  deterministic policy, no-grad depth and the shared memory account for each
  synchronous job. Only participating workers are signaled. Scoped GEMM and scan
  scratch is released and charged against the context limit. Tensor storage
  retains its owning account even after context shutdown. Memory accounting is
  for tracked storage allocations, not a process-wide RSS ceiling or all Nim
  sequences. Historical tensor allocation counters exclude kernel scratch.
- **RNG:** `rngForTask(ctx, streamId, taskId, epoch)` creates a separate stream
  indexed by logical task, independent of worker assignment. Persistent
  `ctx.rng` and `rngStream` results remain mutable caller-owned streams; do not
  share them across worker callbacks. Stochastic layers without an independent
  stream contract are not scheduled in parallel at graph/expert level.

```nim
import nimml
let ctx = newExecutionContext(threads = 8, backend = backendAuto,
                              deterministic = true, seed = 42)
withContext(ctx):
  # Existing model.forward / training / inference calls are unchanged.
  discard
shutdown(ctx)
```

Small jobs, intrinsically sequential dependencies and unsafe sharing are kept
serial intentionally. These CPU changes do not implement GPU, distributed
training, arbitrary graph-level autograd concurrency or NUMA affinity.

### Qualification

`nimble test`, `nimble testSimd`, `nimble testBounds`, `nimble testSanitize`
include `test_multicore_phase2`: numerical forward/backward comparisons with
serial execution, variable-width pool jobs, graph dispatch probes, memory
limits/lifetimes, context propagation and task RNG. No timing assertion gates CI.

`nimble benchMulticorePhase2` runs median wall-clock measurements at 1, 2, 4 and
8 threads for narrow/medium/square GEMM, long thin SSM, four-expert MoE and a
branching graph. Compile the same workload on both revisions, limit the CPU
allocation, and compare on an otherwise idle machine. Results depend on CPU,
ISA, cache, memory bandwidth and workload; more threads do not necessarily
improve latency.

Local comparison (2026-12-15, AMD EPYC 9V74, CPUs 0–7, Nim 2.4.0, release,
atomicArc, O3, automatic ISA). Baseline: merged PR #86 (`52c6bf7`). Same
benchmark source on both revisions, three alternating runs with each entry the
median of three nine-iteration medians; lower is better (milliseconds).

| Workload | 1 thread old → new | 4 threads old → new | 8 threads old → new |
| --- | ---: | ---: | ---: |
| GEMM 1×2048×2048 | 7.643 → 0.340 | 9.870 → 0.207 | 10.109 → 0.247 |
| GEMM 32×512×1024 | 0.822 → 0.793 | 0.972 → 0.264 | 1.093 → 0.295 |
| GEMM 257×512×769 | 3.834 → 3.678 | 2.782 → 1.888 | 2.491 → 1.411 |
| GEMM 512×512×512 | 4.382 → 4.147 | 1.589 → 1.576 | 3.063 → 1.350 |
| Long thin SSM | 6.934 → 1.454 | 6.292 → 0.471 | 5.573 → 1.077 |
| Four experts | 1.098 → 1.103 | 1.288 → 0.424 | 2.053 → 0.684 |
| Two graph branches | 0.588 → 0.566 | 0.408 → 0.363 | 0.827 → 0.443 |

These are microbenchmarks, not end-to-end model speedups. The narrow GEMM and
SSM gains include algorithmic changes even at one thread. In this environment
4 threads were faster than 8 for several workloads; two graph branches were
fastest at 2 threads (0.325 ms). ARM64 performance has not been measured here.

## Phase 3 — define-by-run Autograd DAG

`Tensor.backward(loss, seed)` keeps the same API. Phase 2's manual DAG
scheduler is now also available for safe Autograd-traced forward nodes in
compiled graphs (`Dense`, `DenseFused`, `SeqLinear`, `Activation`). Stochastic
forward, tied layers, aliases and unmarked custom layers remain serial.

The dynamic backward graph is traversed in the same reverse DFS order as
before. The scheduler counts all downstream consumers (including duplicate
edges) and only computes an adjoint when every consumer has committed. A
bounded lookahead (64 nodes minimum, up to 4 × the configured CPU budget)
finds independent ready operations even if they are nonadjacent in DFS.
A parallel task computes a private contribution; the caller commits these
contributions in the original order, including multiple contributions from
one callback. Nested kernels reuse the existing scheduler's serial-in-worker
policy. A lone operation can still use the full pool internally. Very large estimated
operations (32 million work units and above) are also left to kernel-level
parallelism, avoiding lost cores from serial nested GEMMs on narrow frontiers.

- Pure tensor arithmetic, differentiable views, reductions, `mm`, losses,
  graph concat and VAE latent/KL rules use `makeParallelOp`.
- The layer bridge computes into private temporary `Layer.grads`, then
  commits the original `addGrad`/raw buffer logic on the caller. Canonical
  `Parameter.grad` aliases are checked at commit time, so one contribution
  cannot be counted twice. Distinct layer objects may share parameters;
  the same mutable layer is never prepared by two workers concurrently.
- `Dense`, `DenseFused`, `SeqLinear`, `Activation` and dropout backward are
  explicitly opted in. Dropout's saved mask is private to the forward;
  its RNG-consuming forward is **not** opted in.
- Preflight compares storage identities of durable gradient writes with
  all graph values and declared extra reads; any write/read alias forces
  the old serial path. Write/write ties are handled by ordered commits.
- A graph containing any historical `makeOp` / unmarked layer backward,
  a bounded-memory context, a small graph, or a pure chain retains the
  serial scheduler. This conservative policy deliberately avoids speculative
  reordering across arbitrary user callbacks. The bounded lookahead and
  maximum of one staged contribution group per CPU participant limit extra
  workspace, not a byte-precise peak RSS bound.

### Custom differentiation rules

`makeOp` remains unchanged and is always supported. To opt in explicitly:

```nim
makeParallelOp(y, @[x], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
  # Produce a new immutable contribution; emit only declared parents.
  let dx = empty(x.shape)
  dx.scaleInto(g, 2.0'f32)
  emit(x, dx))
```

Rules must never call `addGrad` directly, mutate parents or their gradient
buffers, read mutable global/RNG state, or depend on execution interleaving.
Declare every additional captured tensor read via `extraReads`; the scheduler
already knows graph values. For a custom layer, `parallelAutogradSafe` is a
stronger opt-in than manual graph safety: private per-forward context,
independent returned gradient, no RNG in backward, only temporary
`Layer.grads` writes, no direct writes to canonical gradient storage. A
subclass overriding a safe built-in implementation must explicitly disable
this opt-in unless it satisfies the same contract. Do not concurrently mutate
or backpropagate through the same graph/model from independent callers.

`nimble test`, `nimble testSimd`, `nimble testBounds`, `nimble testSanitize`
include `test_autograd_parallel`: real worker probes, exact order for scalar
rules, numerical parity for GEMM, repeated backward, duplicate edges,
legacy and memory fallbacks, external gradient/read aliasing, tied canonical
weights, tracing and backward of independent layers, and saved dropout masks.

`nimble benchAutogradParallel` measures backward-only latency on branched
GEMM and elementwise graphs. This is a conservative ready-node scheduler,
not a general asynchronous runtime; dense chains, imbalanced branch shapes,
small operations and graphs wider/deeper than the lookahead may see little
or no improvement. No performance threshold is asserted in CI.

Example local comparison against main 57ed3d1 (Nim 2.4.0, portable release,
Intel Xeon Platinum 8573C, affinity CPUs 0–7, four alternating benchmark
runs; median of per-run medians, milliseconds):

| Backward workload | 4 threads before → after | 8 threads before → after |
|---|---:|---:|
| 2 independent 64×256 GEMMs | 1.323 → 0.765 | 1.457 → 0.742 |
| 4 independent 64×256 GEMMs | 2.971 → 1.906 | 3.321 → 2.097 |
| 8 independent 64×256 GEMMs | 6.837 → 4.425 | 6.741 → 4.419 |
| 4 independent 256×512 GEMMs | 20.354 → 19.200 | 15.834 → 15.373 |
| 4 elementwise branches | 0.866 → 0.877 | 1.065 → 0.741 |

The large-GEMM threshold avoids the substantial four/eight-thread slowdown
observed with unrestricted branch scheduling. At two threads the large
four-GEMM and single-GEMM cases measured 0.87× and 0.80× respectively;
the single-GEMM chain does not use the branch scheduler, so these short
measurements are noisy and do not establish a universal speedup. The
threshold is heuristic; performance on ARM64 has not been measured.

## Whole-workload CPU calibration

See [CPU_PROFILING.md](CPU_PROFILING.md) for the opt-in profile API, full model
benchmark, and phase-dependent thread caps on a single context.

Phase-specific generation profiles are described in [GENERATION_SESSION.md](GENERATION_SESSION.md).
They preserve a single provisioned execution context and apply separate scoped
caps to actual cached prefill and decode, including Float32, INT4/INT8 and
contiguous/paged caches.

## Multi-session generation batching

[Generation session batching](GENERATION_SESSION.md#multi-session-generation-opt-in)
groups compatible independent sessions for a shared model forward pass.
It targets aggregate tokens/second, not necessarily single-request latency.
The separate [generation scheduler](GENERATION_SCHEDULER.md) provides
FIFO KV admission and bounded round-robin service; callers own the event
loop. It is not an asynchronous request handler or process memory manager.
