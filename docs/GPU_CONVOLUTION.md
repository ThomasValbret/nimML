# Resident OpenCL convolution primitives — lot 95

`import nimml/gpu` adds explicit FP32 `conv2d` and `conv2dBackward` primitives.
Ordinary `import nimml` stays CPU-only. This is a new compute primitive, NOT
automatic conversion of CNN Models, `fit`, GPU autograd or CNN checkpoints.
The existing Dense training/session formats and optimizer arithmetic are unchanged.

## Layout and semantics

Input `[N,Cin,H,W]`, weights `[Cout,Cin/groups,Kh,Kw]`, optional bias `[Cout]`.
The operation is cross-correlation (no kernel reversal), with symmetric zero
padding, independent height/width stride and dilation. Both channel counts
must be divisible by `groups`. Depthwise and channel-multiplier cases follow
from this definition. Output spatial size in each dimension is
`floor((size + 2*padding - dilation*(kernel-1) - 1)/stride) + 1`.
This matches the [standard Conv2d convention](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html).
Only zero padding is supported; no padding strings, asymmetric padding,
transposed convolution, quantization or alternate memory layouts.

All positive geometry components and computed output axes must fit int32;
byte-size products and signed spatial arithmetic are checked before allocation.
Empty batch N=0 is supported: empty forward/input-gradient and zero parameter
gradients. Empty channels/spatial/kernel axes or a kernel larger than the padded
input are rejected. `conv2dOutputShape` can validate a shape without a device.
A zero-initialized `OpenClConv2dConfig` is invalid: use its constructor.

```nim
import nimml/core/tensor
import nimml/gpu

let ctx = newOpenClContext() # Requires a physical GPU by default.
let x = toDevice(ctx, ones([2, 4, 8, 8]))
let w = toDevice(ctx, full([6, 2, 3, 3], 0.1'f32))
let b = toDevice(ctx, zeros([6]))
let config = openClConv2dConfig(groups = 2, paddingH = 1, paddingW = 1)
let y = conv2d(x, w, b, config, useRelu = true)
let upstream = toDevice(ctx, ones(y.shape))
let gradients = conv2dBackward(x, w, upstream, config, activation = y)
# gradients.input, .weight, .bias are independent device allocations.
# Full readback is explicit and is not required by the backward operation.
let hostGradient = toCpu(gradients.weight)
close(gradients)
for tensor in [upstream, y, b, w, x]: close(tensor)
close(ctx)
```

Pass `activation` ONLY when the forward used ReLU, and supply that exact
post-ReLU output. The derivative at zero is zero. There is no hidden forward
cache or revision tracking: callers must retain unchanged matching inputs and
weights until the VJP. Bias gradients are returned even for a bias-free forward;
callers may discard them. Results do not accumulate into existing gradients.

## Ownership, errors and numerical contract

Native geometry/count/context validation duplicates the Nim boundary checks.
Forward and backward outputs are fresh; inputs and upstream gradients are never
modified. All three native backward buffers are staged before launching kernels,
and all are freed on allocation, kernel-creation, argument or execution failure,
including after the input/weight gradient kernels have already completed.
The optional ReLU temporary is also released on failures. Close is idempotent;
tensors retain their context, but closing a shared context invalidates operations.
Use exclusive access when closing handles, as for the existing backend.

Like matmul, these are pure IEEE FP32 primitives: nonfinite values can propagate.
There is no silent clamping, host tensor fallback or automatic parameter update.
Use `allFinite` and validate ALL candidates before committing manual optimizer
steps. The example `examples/gpu_convolution.nim` demonstrates this with resident
SGD for a single trainable convolution. It is not a general CNN training engine.

The initial kernels directly traverse the receptive fields and compute one
output coefficient per work-item. Input gradients gather their contributions;
weight/bias gradients use ordered reductions. No floating point atomics or
im2col allocation is needed. This is a correctness-first implementation, not an
optimized vendor-library alternative. No speed claim is made; large CNN shapes
and physical GPU behavior require distinct measurement. Reproducibility within
one implementation does not guarantee bitwise equality across drivers/devices.

## Qualification

The dedicated `opencl-convolution.yml` workflow runs a non-computing fault
injector under ASan/UBSan with leak detection, then real OpenCL kernels under
PoCL CPU in release and checked Nim builds. The mock is NOT numerical evidence.
The numerical suite compares every forward and input/weight/bias gradient to
independent FP64 loops; central finite differences check the reference VJP.
Shapes include non-square/grouped/dilated/depthwise convolutions, optional bias,
zero batch, padding-only positions, 255/256/257 output sizes, strided host uploads,
ReLU zero derivative, bad geometry, context mismatch, partial allocation failure,
nonfinite propagation, and a 12-step two-output-channel SGD trajectory with ReLU.

A separate executable performs 60 resident convolution SGD steps on a synthetic
same-batch identity/affine target. This demonstrates execution/convergence only,
not held-out generalization or image-recognition quality. JSON reports record
source commit, compiler and device, explicitly separating `is_gpu=false` CPU
qualification from actual GPU hardware. `workflow_dispatch(hardware=true)`
requires an existing self-hosted OpenCL GPU runner; no such hardware is assumed.

Local run on an explicitly selected PoCL CPU, not a GPU:

```sh
bash tools/ci/test_opencl_conv_bridge.sh
NIMML_OPENCL_TEST_DEVICE=cpu POCL_MAX_PTHREAD_COUNT=2 nim c -r --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm tests/test_opencl_convolution.nim
```

No numerical result or hardware compatibility is claimed solely by this guide;
use the exact-commit CI receipts. Existing OpenCL inference, optimizer, checkpoint,
session and classification workflows remain required non-regression evidence.
