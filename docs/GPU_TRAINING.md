# Resident OpenCL training — lot 89

This opt-in Linux FP32 path extends [OpenCL inference](GPU_OPENCL.md) with
manual Dense/ReLU differentiation, mean MSE and plain SGD. It is not a GPU
implementation of the existing dynamic autograd, Model or fit interfaces.
The ordinary CPU facade and numerical kernels are unchanged.

## Public API

`import nimml/gpu` adds the following operations on `OpenClTensor`:

| API | Contract |
|---|---|
| `transpose(x)` | Fresh rank-2 device tensor, no host copy |
| `sumRows(x)` | Sum leading sample axis, ordered FP32 per column |
| `reluBackward(activation, upstream)` | Matching shapes; derivative zero at zero |
| `mseGradient(prediction, target)` | `2*(prediction-target)/numel`, exact shapes, nonempty |
| `mseLoss(prediction, target)` | Mean over all coefficients; device scalar shape `[1]` |
| `allFinite(x)` | Device reduction; returns a single downloaded validity flag |
| `sgdCandidate(value, gradient, rate)` | Fresh `value-rate*gradient`; no parameter mutation |
| `denseBackward(x, weight, upstream, activation=nil)` | Fresh input/weight/bias gradients; optional ReLU output |
| `newOpenClMlp(ctx, weights, biases)` | Owned initialization copies; hidden Dense+ReLU, final linear |
| `predict(model, x)` | Owned prediction on the same device |
| `trainStep(model, x, target, learningRate=0.01'f32)` | Manual VJP + transactional plain SGD; returns pre-update mean MSE |
| `parametersToCpu(model)` | Explicit detached CPU snapshots, not writable device aliases |
| `trainingSteps(model)` | Number of successfully committed updates |

The raw mathematical operators may propagate NaN/Inf. `trainStep` validates
inputs, activations, gradients and candidate parameters before accepting an
update. `sgdCandidate` alone deliberately does not commit or validate its
output; low-level callers must perform their own finite checks.

## Complete example

[examples/gpu_train.nim](../examples/gpu_train.nim) defines a small regression
dataset, uploads it once, runs 60 resident training steps, and downloads the
final prediction. One layer learns `y=2*x+1`; additional weight/bias pairs
produce a hidden-ReLU MLP. A two-layer trajectory is independently checked
in the test suite. Parameter initialization is explicit rather than using a
second GPU random-number implementation.

```sh
nim c --path:src --threads:on --mm:atomicArc -d:release --passL:-lm -o:build/gpu_train examples/gpu_train.nim
build/gpu_train
```

The default requires a real GPU device and vendor OpenCL driver. For the
explicit CPU OpenCL test path only:

```sh
build/gpu_train --cpu-test
```

Inside an initialized program the training call is:

```nim
let model = newOpenClMlp(ctx, weights, biases)
for step in 0..<steps:
  let loss = trainStep(model, deviceX, deviceY, learningRate=0.01'f32)
let prediction = predict(model, deviceX)
let hostPrediction = toCpu(prediction)
```

Use the complete example for data creation and cleanup. The input batch can
change between steps; it must be nonempty and match the model's dimensions
and context. There is no implicit shuffle, mini-batching, momentum, decay,
checkpoint restore or callback execution in this API.

## Equations and residency

For `Y = X*W + b`, the manual backward computes `dX = dY*W^T`,
`dW = X^T*dY`, and `db = sumRows(dY)` using the existing OpenCL matrix
multiplication and owned device transposes. Hidden ReLU masks are derived
from each call's saved output, never a shared CPU cache.

Inputs, parameters, activations and gradients stay on the selected OpenCL
device throughout a step. Only the pre-update loss scalar and one scalar
per finite check are read back. Mean MSE and finite checks use device-side
partial reductions of at most 256 elements, followed by a device row sum.
There is no floating-point atomic reduction or relaxed-math build flag.
This synchronous correctness-first design introduces queue synchronization
and temporary allocations; it makes no throughput or GPU speedup claim.

## Transaction and resource lifetime

All parameters are private model-owned copies. A step computes and checks
all new weight/bias buffers before publishing any parameter change. On a
recoverable shape, context, numerical, budget or OpenCL execution error, the
previous parameters and step counter remain unchanged and temporary buffers
are released. SGD does not mutate user inputs or existing device tensors.
This requires temporary room for activations, gradients, transposes and a
complete candidate parameter set; `memoryLimit` is a live-payload budget,
not a total driver/VRAM cap. Tests verify stable `deviceBytes` across steps
and unchanged bit patterns after failed updates.

The guarantee assumes exclusive use of a model and its context handles:
concurrent training, mutation or close is not supported. Process failure,
driver/device loss and host out-of-memory defects are not checkpointing
transactions. Explicit `close(model)` releases only model-owned parameters,
not the caller's context or dataset. `close` is idempotent. High-level
parameters cannot be tied or externally mutated in this first API.

## Qualification

- Native bridge tests inject allocation, argument and execution failures for
  every new operation under ASan/UBSan and leak detection. The mock ICD does
  not execute kernels and is not numerical evidence.
- `tests/test_opencl_training.nim` executes actual OpenCL kernels and compares
  Dense/ReLU gradients and a 12-step two-layer trajectory with independent
  scalar FP64 loops (no production GEMM, autograd or optimizer in the oracle).
  It covers reduction block boundaries, empty cases, NaN/Inf, invalid rates,
  convergence, memory-budget rollback, overflow of an SGD candidate,
  incompatible contexts and closed handles.
- Hosted CI runs release and bounds/overflow-check builds with PoCL CPU and
  executes the complete example. A pass records `is_gpu=false`; it is not
  qualification of a physical GPU or vendor driver.
- The manual hardware workflow runs both inference and training suites on a
  configured GPU runner, fails if no GPU is present, and records the actual
  device and commit. No physical GPU is provisioned or assumed by this lot.

Read exact-commit CI receipts for results. Existing inference and unavailable
runtime tests remain enabled. No GPU benchmark, real-dataset performance or
support for CNNs, Transformers, Adam, CUDA/HIP/Metal, DLPack or transparent
`Model.to(device)` is asserted here. The next integration boundary is a
shared parameter/backend contract and higher-level model execution, with
explicit hardware qualification retained.
