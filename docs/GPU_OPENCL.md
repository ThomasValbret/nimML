# Optional GPU execution — lots 88–89

Status: explicit OpenCL FP32 backend, Linux. This is a working execution
path in source, not a declaration that all NimML models support GPU training.
Check the exact-commit CI receipt and the physical-device qualification
separately. A PoCL CPU pass does not qualify a physical GPU or vendor driver.

Lot 89 adds [resident Dense/ReLU training with MSE and plain SGD](GPU_TRAINING.md).
Its manual training API is separate from the CPU Model/autograd interfaces.

## Scope and compatibility

`import nimml` remains CPU-only and acquires no OpenCL dependency. Explicitly
import `nimml/gpu` or `nimml/gpu/opencl` to use the new backend. It dynamically
loads the installed OpenCL ICD loader; no OpenCL SDK headers, mandatory CUDA
toolkit, Python runtime or compile-time OpenCL linkage are introduced.
The current native bridge targets Linux and is qualified by Linux x86 CI.
Other operating systems are not claimed by this implementation.

The API supports owned contiguous FP32 device tensors; explicit upload and
download; matching-shape addition and multiplication; ReLU; rank-2 matrix
multiplication; and Dense forward (`x @ W + b`, optional ReLU). The GEMM
uses an 8x8 local-memory kernel where supported, with a plain OpenCL kernel
otherwise. Both execute on the selected device. Scalar, zero-sized and
noncontiguous CPU inputs are handled during explicit transfer.

This backend does **not** implement general GPU autograd, `fit`, Adam,
transparent `Model.to(device)`, convolution, attention, broadcasting, reduced
precision, asynchronous streams, multiple-device scheduling or zero-copy
interop. CPU `Tensor` still denotes CPU storage. Device buffers are a separate
opaque type; putting an OpenCL memory object behind a CPU pointer would be
unsafe. A tracked CPU tensor must be explicitly detached before upload.
The opt-in `OpenClMlp` uses a separate manual backward and transactional SGD;
see its [training contract](GPU_TRAINING.md).

## Minimal resident inference

```nim
import nimml/core/tensor
import nimml/gpu

proc main() =
  let ctx = newOpenClContext(memoryLimit=64*1024*1024)
  defer: close(ctx)
  let x = toDevice(ctx,ones([2,3]))
  let w = toDevice(ctx,full([3,4],0.5'f32))
  let b = toDevice(ctx,full([4],0.1'f32))
  let y = dense(x,w,b,useRelu=true)
  let host = toCpu(y)
  echo ctx.deviceInfo.name, ": ", host[0,0]
main()
```

Compile with Nim 2.4+, the existing memory-management flags, and a C compiler:

```sh
nim c -r --path:src --threads:on --mm:atomicArc -d:release --passL:-lm examples/gpu_dense.nim
```

The complete example contains two Dense stages. Weights and intermediate
results remain on the device until `toCpu`. The backend expects a vendor
OpenCL driver and ICD loader, not merely the presence of a GPU. It selects
`CL_DEVICE_TYPE_GPU` by default; absence produces `OpenClUnavailableError`.
There is no silent CPU fallback. `openClDevices()` reports name, vendor,
platform, version and memory limits. `openClAvailable()` is discovery only;
program compilation or allocations can still fail.

## Ownership, errors and memory

Buffers retain their creating context. `close` is idempotent and invalidates
further use. Closing a context while tensors survive does not unload their
native resources prematurely; the last owner releases them. ARC/atomicArc
resource destructors also work for scope exit and exceptions. Underlying
resource-owning objects cannot be copied; references can be shared.

All commands are blocking in this first version. A native context lock
serializes queue and kernel-argument use, but callers must not concurrently
close or mutate shared Nim handles. Operations reject tensors from different
contexts and incompatible shapes before submission. Geometry multiplication
is checked before allocation. Zero-inner-dimension GEMM explicitly writes
zeros, rather than exposing uninitialized device memory.

`memoryLimit` and `deviceBytes` concern live tensor device payloads, not
programs, driver allocations or total VRAM availability. Each allocation also
respects the device's maximum allocation size. Allocation/build/submission
errors clean up partial outputs and expose the underlying OpenCL error.
Kernel build failures include a bounded build log. No relaxed-math compiler
flags are used. FMA ordering and rounding may differ from CPU implementations;
qualification uses explicit FP64 reference tolerances, not bitwise GPU claims.

## Three distinct qualification levels

1. `tools/ci/test_opencl_bridge.sh`: native ownership, failure cleanup, missing
   runtime and budget tests against a deliberately non-computing mock ICD,
   under ASan/UBSan with leak detection. Not numerical or GPU qualification.
2. `tests/test_opencl.nim` with `NIMML_OPENCL_TEST_DEVICE=cpu`: executes the
   actual OpenCL C kernels using the explicit CPU test device, e.g. PoCL.
   Covers transfers/views, elementwise results, GEMM tails and empty dimensions,
   Dense, budget failures, foreign contexts, use-after-close and owner lifetime.
   `tests/test_opencl_training.nim` adds gradients, training and rollback tests
   in both release and bounds/overflow-check builds.
3. The same tests with `NIMML_OPENCL_TEST_DEVICE=gpu` require a GPU device and
   fail when absent. JSON receipts explicitly record `is_gpu`, device identity,
   compiler and commit. No skipped test is reported as a hardware pass.

The dedicated workflow runs levels 1 and 2 on hosted Linux. The physical-GPU
job is opt-in via `workflow_dispatch` with `hardware=true` on a configured
self-hosted runner labelled `linux,gpu,opencl`. No such runner is provisioned
or presumed here; pull requests never automatically execute on it.

Example CPU contract run (after installing PoCL and an ICD loader):

```sh
NIMML_OPENCL_TEST_DEVICE=cpu NIMML_OPENCL_REPORT=build/opencl-cpu.json nim c -r --path:src --threads:on --mm:atomicArc -d:release --passL:-lm -o:build/test_opencl tests/test_opencl.nim
```

## Next implementation boundaries

Qualify actual hardware and transfer/compute costs, then connect a shared
backend dispatch contract to higher-level models and optimizer state.
The independent gradient checks in lot 89 do not establish general model
compatibility. Integration must preserve the existing CPU reference path.
Native CUDA/HIP/Metal, BLAS libraries and DLPack are separate integrations.

Protocol references: [OpenCL device types](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/clGetDeviceIDs.html),
[OpenCL execution](https://registry.khronos.org/OpenCL/specs/unified/refpages/man/html/clEnqueueNDRangeKernel.html),
[PoCL CPU drivers](https://portablecl.org/docs/html/cpu.html),
[Nim resource lifetime](https://nim-lang.org/docs/destructors.html).
