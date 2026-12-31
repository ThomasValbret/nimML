# Scoped OpenCL profiling — lot 99

`newProfiledOpenClContext` explicitly creates an OpenCL 1.2 queue with
`CL_QUEUE_PROFILING_ENABLE`. The ordinary `newOpenClContext` remains
unprofiled, does not request events and does not resolve profiling symbols.
The CPU facade, kernels, losses, optimizers and checkpoints are unchanged.
A physical GPU is required by default; CPU testing needs `oclCpuTest`.

```nim
import nimml
import nimml/gpu

let ctx = newProfiledOpenClContext()
let x = toDevice(ctx, ones([64, 128]))
let w = toDevice(ctx, full([128, 64], 0.5'f32))
resetProfile(ctx)                 # keep resident buffers, clear counters
let y = matmul(x, w)
let p = profileSnapshot(ctx)      # no GPU operation or readback
if not p.timingsComplete:
  raise newException(ValueError, "Incomplete OpenCL timing evidence")
echo p.kernels.deviceNanoseconds
# The output read is deliberately outside this observed scope.
let host = toCpu(y)
close(y)
close(w)
close(x)
close(ctx)
```

The profiled factory supports the same deviceIndex, deviceKind, memoryLimit
and libraryPath arguments as the ordinary factory. It fails instead of
silently dropping profiling when queue creation, required event symbols or
timer resolution are unavailable. It never falls back from GPU to CPU.

## What the counters mean

`OpenClProfile` is an immutable-by-copy snapshot of one context. All counters
and reset operations share the existing queue mutex. Concurrent observation
is serialized; concurrent close or model training remains outside existing
handle/model ownership contracts. Profile snapshots are not model state and
are never serialized by an inference/training checkpoint.

| Field | Scope |
|---|---|
| `kernels`, `uploads`, `downloads` | Three `OpenClCommandProfile` aggregates |
| `commands` | Actual nonempty enqueue attempts (including failed attempts) |
| `completed` | Successful blocking transfer or successful enqueue plus finish |
| `timed` | Completed commands with valid start/end timestamps |
| `timingErrors` | Completed commands missing a usable event/timestamp |
| `deviceNanoseconds` | Sum of valid END minus START durations, in ns |
| `bytes` | Successfully completed transfer payload; zero for kernels |
| `allocations`, `frees` | Successful nonempty buffer allocations and releases |
| `allocatedBytes` | Sum of new buffer payload bytes, NOT peak memory |
| `allocationFailures` | Failed requests entering the checked native allocator |
| `liveBuffers`, `liveBytes` | Current nonempty buffers and their payload bytes |
| `peakBytes` | Highest live payload since reset, including pre-existing buffers |
| `timerResolutionNs` | Device-reported profiling timer resolution |
| `eventReleaseErrors`, `countersSaturated` | Diagnostics invalidating complete timing evidence |

Empty tensors enqueue no transfer or kernel and have no device allocation;
their host handles are not counted. Invalid arguments rejected before an
enqueue are not failed commands. Failed enqueue/finish operations do not
contribute durations or completed bytes. Freed buffers may predate reset,
so frees can exceed allocations. Reset preserves current live memory and
sets the new peak baseline to it. Counter overflow saturates at UINT64_MAX
and sets a flag rather than wrapping. Snapshot/reset on an ordinary or
closed context raises an error.

## Timing versus correctness

Each requested event is queried only after command completion and released
once, including failure paths. Missing, invalid-sized or reversed timestamps
are explicitly recorded; zero duration can be valid at timer resolution.
A query/release error does NOT change the compute return status or pretend
to roll back an operation which already completed. Callers must inspect
`timingsComplete` before drawing performance conclusions; the benchmark
rejects incomplete timestamps or allocation failures. A failing driver's
release error is reported, not a guarantee of reclaiming its internal object.

The OpenCL event clock and host monotonic clock are different clocks. Event
durations exclude host preparation, allocations, dispatch, synchronization
and readback processing. Kernel totals include finite checks, reductions,
reshape copies and optimizer kernels, not just GEMM/convolution. They are
NOT individual kernel-name traces, GPU occupancy, utilization or FLOP counts.
Live/peak payload excludes driver/program/event allocations and host RSS.
No host/device timestamp subtraction or fabricated queue latency is used.

Every event query and release adds overhead to a profiled call. Use ordinary
contexts for throughput measurements and the opt-in profile to attribute
work. The synchronous command model is unchanged; this is not asynchronous
queue scheduling, an allocator cache, or a numerical optimization.

## Qualification and diagnostic benchmark

`tests/test_opencl_profiling.nim` checks exact counts, bytes, baseline resets,
empty tensors, noncontiguous upload, isolated contexts, memory failure and
an independent scalar FP64 matmul. Twelve Dense/CNN x MSE/classification x
SGD/Adam/AdamW cases compare four profiled/unprofiled updates bitwise,
including every parameter and moment. Resident steps require zero uploads
and only four-byte scalar internal downloads. Tests run in release and with
bounds/overflow checks. Existing real-data and OpenCL suites remain enabled.

The native test uses a NON-COMPUTING mock under ASan/UBSan with leak detection.
It checks optional symbols, queue flags, deterministic synthetic timestamps,
missing events, bad timestamp sizes/order, failing queries/releases,
enqueue/finish failures, saturation, memory budgets and cleanup. Synthetic
mock durations are unit-test data, never measured GPU performance.

```sh
bash tools/ci/test_opencl_profile_bridge.sh
nim c --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_opencl_profile tools/bench_opencl_profile.nim
build/bench_opencl_profile build/profile.json --cpu-test
```

Omit `--cpu-test` for a physical GPU. Three scopes (resident GEMM, resident
CNN trainStep and CPU-streamed CNN trainStep) run both profiled and ordinary
contexts in alternating pair order, two warmups and seven timed calls each.
The same initial weights/data/steps are used, and every loss plus final
parameters/moments must match bitwise within each pair. The CNN is
Conv/ReLU/MaxPool -> Conv/ReLU/AvgPool -> Flatten/Dense with AdamW and sparse
CE. The fixed batch is synthetic, not a quality evaluation.

Raw host samples, medians, p90, per-call profiles, device metadata and source
commit are recorded. Construction/build, warmups and diagnostic readbacks
are excluded. Resident inputs are uploaded before timing; the streaming
scope includes input/label uploads and releases. Output allocations and
releases, kernel finite checks and scalar readbacks remain included. There
is no timing-based CI gate and no speedup claim. A single shared PoCL CPU
runner is not a GPU benchmark; all receipts label `is_gpu` explicitly.

References: [Khronos event profiling](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/clGetEventProfilingInfo.html)
and [OpenCL API specification](https://registry.khronos.org/OpenCL/specs/unified/html/OpenCL_API.html).
No actual pass or performance result is asserted by this guide before CI.

## Lot 100 — grouped finite validation

The public single-tensor `allFinite` remains unchanged. New
`allFiniteGroup([a,b,c])` checks 1–3 live same-context FP32 tensors of
arbitrary shapes, with a single scalar result. For 2–3 tensors the device
checks matching blocks of up to 256 coefficients across each operand,
ORs their nonfinite flags, and reduces the flags with the existing ordered
reduction. Its partial buffer has the size of the **largest** operand's
old check, not the sum; empty operands have no reads and an all-empty group
requires no device command. The new kernel is lazily cached per context
under the queue lock and released with the context.

Training groups input/target, each layer's three gradients, SGD candidates
and each Adam/AdamW candidate triple. Parameter and moment finitude is
still checked before the existing network-wide commit. Pooling's public
primitives keep strict input/output validation. Only the private training
engine reuses an immediately preceding finite proof for unchanged
convolution outputs and validated upstream gradients (including exact
reshape copies); the pooling result is always checked. No numerical
kernel equations, optimization semantics, checkpoint formats, or CPU
facade changes. Numerical errors still abort the current step, with all
staged parameters and moments discarded. Commands remain synchronous;
there is no CPU fallback or relaxed finite-check mode.

The same 8-image CNN diagnostic from lot 99 supplies a deterministic
resource-count regression guard (not a wall-clock performance threshold).
Historical counts and new ceilings per measured step:

| Counter | Lot 99 | Lot 100 ceiling |
|---|---:|---:|
| Kernel enqueues | 124 | 74 |
| Scalar downloads | 46 | 21 |
| Resident allocations/releases | 135 | 85 allocations |
| Streamed allocations | 137 | 87 |

All existing numerical and transaction tests still apply. The new suite
checks mismatched contexts, empty and closed tensors, each operand's
NaN/Inf/tail, exact grouped profile counts, scratch size, failure of
the second allocation and retry. A native non-computing mock checks
allocation, lazy kernel construction, argument/dispatch failures and
cache lifetime under ASan/UBSan. Wall timings are observational and may
vary by device; lower command counts do not establish physical GPU speed.

## Lot 101 — physical allocations and optional buffer reuse

The logical allocation counters above are unchanged even when a context
explicitly enables the [bounded buffer cache](GPU_BUFFER_CACHE.md). Use
`bufferCacheSnapshot` to distinguish physical `clCreateBuffer` calls,
exact-size reuse, and live plus idle reserved payload. The ordinary context
still does not cache by default. The separate `--cache` diagnostic compares
two profiled contexts with and without reuse, with identical data and
numerical signatures; it never equates retained memory with freed memory.
