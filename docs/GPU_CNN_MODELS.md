# High-level CNN models on OpenCL — lot 96

The existing `OpenClModel` now accepts a bounded built-in Sequential CNN:

```
(Conv2D ReLU)+ Flatten Dense (ReLU Dense)*
```

This is not a second training framework: `fit`, `trainStep`, `evaluate`,
`predict`, probability prediction, optimizers and resumable sessions use the
same model type and one shared parameter transaction as Dense-only models.
The ordinary CPU facade remains independent of OpenCL.

## Explicit image geometry

CNN conversion requires a fixed `inputShape=[channels,height,width]`, WITHOUT
the batch axis. Images are FP32 NCHW; batch size may vary, including an empty
batch for prediction. A source CPU model, its parameters and its training
state are not moved or modified. A configured source still requires the
explicit `discardTrainingState=true` weights-only permission.

```nim
import nimml
import nimml/gpu

let ctx = newOpenClContext() # physical GPU required by default
let cpu = sequential(
  conv2d(1, 4, 3, 3, pH=1, pW=1), activationLayer("relu"),
  flatten(), dense(4*8*8, 3)
)
let model = toOpenCl(cpu, ctx, inputShape=[1,8,8],
  optimizer=openClAdamW(), lossKind=oclSparseCrossEntropy)
# x/testX: [N,1,8,8], labels/testLabels: [N,1] exact integer class IDs.
# discard fit(model, x, labels, epochs=20, batchSize=32, learningRate=0.001'f32)
# let score = evaluate(model, testX, testLabels)
close(model)
close(ctx)
```

The executable [gpu_cnn.nim](../examples/gpu_cnn.nim) defines a complete
synthetic dataset and performs training, cross-process resume and CPU export.
A regression CNN instead selects the default `oclMse` with `[N,outputs]`
targets. Host `fit` transfers one minibatch at a time; weights, activations,
gradients and optimizer moments remain on the device. Resident full-batch
training accepts uploaded `OpenClTensor` data as before. Evaluation is
sample-weighted across the partial final batch.

## Supported and rejected architectures

The model bridge accepts the existing built-in CPU `ConvLayer` (Conv2D,
OIHW weights, bias, positive per-axis stride, symmetric zero padding), an
explicit ReLU after EVERY Conv, exactly one built-in Flatten, then a
Dense/ReLU tail ending linearly. There are at most 128 convolution stages.
The complete spatial chain and flattened width are validated before device
parameter allocation. Input CHW must match for every later prediction/fit.

The low-level grouped/dilated convolution primitives remain available, but
the CPU ConvLayer cannot represent those settings, so this model adapter
requires groups=1 and unit dilation. It rejects Conv1D, pooling, residual
or functional graphs, other activations, custom subclasses, shared/frozen
parameters and mixed precision. A missing or inconsistent Flatten or image
shape is an error, not an implicit reshape or host fallback.

## Common resident engine and failure semantics

The historical `OpenClMlp` implementation is factored into the shared network
engine with an optional value-only `OpenClCnnSpec`. Its default remains an
empty prefix. Conv and Dense backward produce gradients, then the EXISTING
SGD/Adam/AdamW candidate equations and finite checks prepare all parameters
and moments. No layer commits before every other layer succeeds. A failure
in the first convolution after Dense candidates were prepared leaves the
whole model and counter unchanged. An epoch is not a transaction: earlier
successful minibatches are retained.

`reshapeCopy` is an explicit ordered DEVICE COPY with independent lifetime,
not a zero-copy view and not CPU staging. Flatten and its adjoint use this
operation. The implementation therefore incurs device allocation and copy
cost; no speed or memory-reduction claim is made. Extra convolution
activations, gradients and candidate moments can be large. Context budgets
continue to count buffer bytes, not driver allocations or total host RAM.

## Save, restore and resume

`saveModel`/`toCpuModel` reconstruct the ordinary CPU Conv/ReLU/Flatten/Dense
architecture with detached parameters, zero gradients and evaluation mode,
without drawing new random weights. `loadModel` supports CPU inference;
`loadOpenClModel` requires the CNN inputShape again because an inference-only
CPU artifact does not carry a fixed image input shape or training objective.

`saveTrainingCheckpoint` writes CNN format `nimml-opencl-training/v3`, with
required image geometry, convolution kernels/strides/padding, Dense widths,
names, loss, optimizer, step, parameters and moments. Existing Dense MSE/CE
files retain exactly their v1/v2 metadata conventions. Older readers reject
v3 instead of silently constructing a Dense-only network. Restoring into an
existing model requires identical spatial topology, even when parameter
sizes and flattened widths happen to agree.

`OpenClTrainingSession` accepts rank-4 image inputs, keeps its private host
data and records the existing exact-value/order fingerprint. Its outer
format remains v1 and contains the v3 CNN checkpoint; all existing atomic
publication, no-overwrite, RNG/cursor and staged-restore guarantees apply.
Same-device bitwise continuation is not a cross-driver/compiler guarantee.
Checksums are integrity checks on trusted immutable local files, not
cryptographic authentication; atomic rename is not power-loss durability.

## Qualification

The new workflow compiles and executes the suite in release and with
bounds/overflow checks. Its independent FP64 scalar interpreter handles
Conv, ReLU, Flatten and Dense one layer at a time; it does not call NimML
forward/backward, matrix kernels or the OpenCL plan. Finite differences check
the analytic adjoint. Six 12-step MSE/CE × SGD/Adam/AdamW trajectories check
all losses, weights, biases and moments, with a rate change and checkpoint
reload. It also checks host/loader parity, partial batches, six shuffled
session trajectories, invalid input/topology, corrupted v3 metadata, memory
rollback and a late first-Conv overflow after finite Dense candidates.

The standalone example runs in TWO processes: save at update 5, continue to
60, then resume 55 updates in a new context and compare parameter/moment and
session metadata files. Its three synthetic held-out points are not a claim
of real-data quality. Native reshape failure/ownership checks run under
ASan/UBSan with leak detection using a NON-COMPUTING mock ICD. Numerical
proof comes only from executing actual OpenCL kernels.

```sh
nim c --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/gpu_cnn examples/gpu_cnn.nim
build/gpu_cnn save build/cnn-restart --cpu-test
build/gpu_cnn resume build/cnn-restart --cpu-test
```

Omit `--cpu-test` for a physical GPU. PoCL CPU qualification is not physical
GPU compatibility or performance evidence; reports distinguish `is_gpu` and
`hardware_qualified`. The manual hardware workflow needs an existing runner.
No test result is asserted by this guide until its exact revision is run.
