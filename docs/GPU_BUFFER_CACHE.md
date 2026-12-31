# Optional OpenCL buffer cache — lot 101

The ordinary context and profiling APIs are unchanged; **reuse is disabled
by default**. Enable it explicitly on any live context:

```nim
import nimml
import nimml/gpu

let ctx = newOpenClContext(memoryLimit=64*1024*1024)
setBufferCacheLimit(ctx, 1024*1024)
let x = toDevice(ctx, ones([64,128]))
let w = toDevice(ctx, ones([128,64]))
for i in 0..<10:
  let y = matmul(x,w)
  close(y)
echo bufferCacheSnapshot(ctx)
close(w)
close(x)
trimBufferCache(ctx)
doAssert bufferCacheSnapshot(ctx).reservedBytes == 0
close(ctx)
```

Physical GPU required by default; CPU qualification explicitly selects
oclCpuTest. No new OpenCL symbols or dependency are required.

## Ownership and memory

A cache entry retains only a native cl_mem and its exact byte size after
the previous logical buffer has been released. No logical handle survives
inside the cache, no shared ownership is introduced, and no buffer is
reused while any live logical handle owns it. A new logical handle gets
the same storage only on an exact-size match; the upload or kernel fully
overwrites it before publishing the result. Zero-length buffers do not
allocate or enter the cache. Contents are not scrubbed: this is reuse
within one context, not a secure-memory erasure feature. Every new
producer must preserve the complete-overwrite contract.

The context queue mutex serializes all cache transitions. No new
concurrent-close guarantees are provided. The byte limit bounds idle
cache payload, and a fixed maximum of 128 idle entries bounds metadata.
Newest exact-size matches are preferred, oldest entries evicted first
on capacity or budget pressure. The existing context memoryLimit always
bounds live plus idle payload. Live storage is never evicted. If native
allocation reports a memory error despite an admissible explicit budget,
idle buffers are released and creation retried at most once. No retry
for other driver errors. Host buffer descriptors are still allocated.

trimBufferCache releases idle storage without disabling future reuse;
setBufferCacheLimit(ctx,0) disables and releases it. Close flushes idle
storage immediately and prevents outstanding buffers from being cached
on later release. The cache has no independent reference to the context.
Driver memory, event allocations and internal runtime overhead are not
included in payload accounting.

## Counters and failures

bufferCacheSnapshot is independent of profiling, requires a live context,
and exposes lifetime counters and current/peak tracked payload:

| Field | Meaning |
|---|---|
| nativeCreates | Successful clCreateBuffer calls |
| createCalls | Actual clCreateBuffer attempts, including retries |
| reuses | Successful exact-size checkouts |
| releaseCalls | Actual clReleaseMemObject calls |
| evictions | Idle buffers removed from the cache |
| cachedBytes, cachedBuffers | Idle retained payload/count |
| liveBytes | Live logical payload (same as deviceBytes) |
| reservedBytes | Live plus idle tracked payload |
| peakReservedBytes | Lifetime maximum of reserved payload |
| releaseErrors, countersSaturated, reuseBlocked | Diagnostics |

profileSnapshot still counts logical checkouts/releases; resetProfile
does not reset cache stats. A logical allocation is NOT necessarily a
native allocation. Failed commands (enqueue/finish/transfer) flush idle
storage and permanently block reuse in that context, because completion
cannot be established. Driver release errors are counted, block reuse and
invalidate reliable physical reclamation claims; a failing release is
never retried on the same handle. No claim is made about a broken driver
actually freeing its objects. In both cases no new idle storage is kept.
The original operation failure remains observable. Recoverable validation
or memory failures keep the existing parameter transaction semantics.
A failed step may leave idle cached payload, but not additional live
buffers or committed parameter/moment updates.

## Qualification

The existing non-computing mock plus ASan/UBSan checks exact-size checkout,
simultaneous live isolation, FIFO eviction, the 128-entry limit, budget
pressure, retry, fault paths, driver release errors and close with live
handles. Actual OpenCL tests check full overwrites after NaN/Inf storage,
group reductions, budget and trim, numerical rollback and retry, and
cached/uncached model/session state. Twelve combinations of Dense/CNN,
MSE/classification and SGD/Adam/AdamW run four steps with the cache both
off and on, versus an uncached ordinary context; losses, weights, moments
and predictions must match bitwise. A pooled CNN session also resumes
from a checkpoint with variable/partial minibatches and compares the
entire continuation to an uncached reference. The cache itself is not
serialized. Prior test suites remain enabled.

The diagnostic reuses the lot 99/100 workloads and the existing paired
benchmark. Both contexts are profiled in cache comparison mode; one has
reuse disabled, one has a 1 MiB cap. Two warmups, seven timed samples,
alternating pair order. All numeric signatures must match; each cached
sample must eliminate at least half the native allocation calls compared
with logical checkouts. Raw wall timings and event durations are reported
separately, without a speed gate. Counters do not include driver memory.
The benchmark verifies zero live bytes and zero reserved bytes after trim.

```sh
bash tools/ci/test_opencl_cache_bridge.sh
nim c --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/bench_opencl_profile tools/bench_opencl_profile.nim
build/bench_opencl_profile build/opencl-profile-cache-measurements.json --cpu-test --cache
```

Omit --cpu-test for an actual GPU. PoCL CPU validates correctness and
resource counts, not physical GPU compatibility or acceleration.
