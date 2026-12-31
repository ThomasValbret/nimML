# High-level CNN models on OpenCL — lots 96–97

The existing `OpenClModel` accepts a bounded built-in Sequential CNN:

```
(Conv2D ReLU [MaxPool2D | AvgPool2D])+ Flatten Dense (ReLU Dense)*
```

The pool after each convolution/ReLU pair is optional. See the
[pooling contract](GPU_POOLING.md) for floor geometry, deterministic tie
selection, input gradients and the additional v4 checkpoint metadata.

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
  maxPool2d(2, 2), flatten(), dense(4*4*4, 3)
)
let model = toOpenCl(cpu, ctx, inputShape=[1,8,8],
  optimizer=openClAdamW(), lossKind=oclSparseCrossEntropy)
# x/testX: [N,1,8,8], labels/testLabels: [N,1] exact integer class IDs.
# discard fit(model, x, labels, epochs=20, batchSize=32, learningRate=0.001'f32)
# let score = evaluate(model, testX, testLabels)
close(model)
close(ctx)
```

The executables [gpu_cnn.nim](../examples/gpu_cnn.nim) and
[gpu_pooling.nim](../examples/gpu_pooling.nim) define synthetic datasets and
perform training, cross-process resume and CPU export. A regression CNN
instead selects the default `oclMse` with `[N,outputs]` targets. Host `fit`
transfers one minibatch at a time; weights, activations, gradients and
optimizer moments remain on the device. Resident full-batch training accepts
uploaded `OpenClTensor` data. Evaluation is sample-weighted across the partial
final batch.

## Supported and rejected architectures

The model bridge accepts the existing built-in CPU `ConvLayer` (Conv2D,
OIHW weights, bias, positive per-axis stride, symmetric zero padding), an
explicit ReLU after EVERY Conv, optionally one built-in MaxPool or AvgPool,
exactly one built-in Flatten, then a Dense/ReLU tail ending linearly.
There are at most 128 convolution stages. The complete spatial chain and
flattened width are validated before device parameter allocation.
Input CHW must match for every later prediction/fit.

The low-level grouped/dilated convolution primitives remain available, but
the CPU ConvLayer cannot represent those settings, so this model adapter
requires groups=1 and unit dilation. It rejects Conv1D, residual/functional
graphs, other activations, custom subclasses, shared/frozen parameters and
mixed precision. Pooling is unpadded and uses floor output geometry; padding,
ceil/adaptive modes and other placements are not accepted. A missing or
inconsistent Flatten or image shape is an error, not an implicit reshape or
host fallback.

## Common resident engine and failure semantics

The historical `OpenClMlp` implementation is factored into the shared network
engine with an optional value-only `OpenClCnnSpec`. Its default remains an
empty prefix. Conv and Dense backward produce gradients, then the EXISTING
SGD/Adam/AdamW candidate equations and finite checks prepare all parameters
and moments. No layer commits before every other layer succeeds. A failure
in a convolution or pooling adjoint after Dense candidates were prepared
leaves the whole model and counter unchanged. An epoch is not a transaction:
earlier successful minibatches are retained.

`reshapeCopy` is an explicit ordered DEVICE COPY with independent lifetime,
not a zero-copy view and not CPU staging. Flatten and its adjoint use this
operation. The implementation therefore incurs device allocation and copy
cost; no speed or memory-reduction claim is made. Extra convolution/pooling
activations, gradients and candidate moments can be large. Context budgets
continue to count buffer bytes, not driver allocations or total host RAM.

## Save, restore and resume

`saveModel`/`toCpuModel` reconstruct the ordinary CPU Conv/ReLU/Pool/Flatten/Dense
architecture with detached parameters, zero gradients and evaluation mode,
without drawing new random weights. `loadModel` supports CPU inference;
`loadOpenClModel` requires the CNN inputShape again because an inference-only
CPU artifact does not carry a fixed image input shape or training objective.

Unpooled CNNs retain `nimml-opencl-training/v3`; pooled CNNs use v4 with
required per-stage pool kind/window/stride or null. Both preserve image
geometry, convolution settings, Dense widths, names, loss, optimizer, step,
parameters and moments. Dense MSE/CE files retain their v1/v2 metadata
conventions. Older readers reject new schemas instead of dropping operations.
Restoring into an existing model requires identical spatial topology, even
when parameter sizes and flattened widths happen to agree.

`OpenClTrainingSession` accepts rank-4 image inputs, keeps its private host
data and records the existing exact-value/order fingerprint. Its outer
format remains v1 and contains the v3/v4 CNN checkpoint; all existing atomic
publication, no-overwrite, RNG/cursor and staged-restore guarantees apply.
Same-device bitwise continuation is not a cross-driver/compiler guarantee.
Checksums are integrity checks on trusted immutable local files, not
cryptographic authentication; atomic rename is not power-loss durability.

## Qualification

The lot 96 CNN suite remains enabled with its independent FP64 Conv/ReLU/
Flatten/Dense trajectories and corruption/rollback cases. Lot 97 extends the
scalar interpreter with independent pooling forward and scatter adjoints;
the new [pooling suite](GPU_POOLING.md#qualification) checks primitive finite
differences, whole-network trajectories and max/average/mixed prefixes.
Both suites run release and bounds/overflow builds. Native allocation and
failure tests use a NON-COMPUTING mock ICD under ASan/UBSan with leak detection;
numerical evidence comes from actual OpenCL execution.

The examples run in TWO processes: save at update 5, continue to 60, then
resume 55 updates in a new context and compare parameter/moment and session
metadata files. Their three synthetic held-out points are not a claim of
real-data quality or generalization.

```sh
nim c --path:src --threads:on --mm:atomicArc -d:release --passC:-O3 --passL:-lm -o:build/gpu_pooling examples/gpu_pooling.nim
build/gpu_pooling save build/pooling-restart --cpu-test
build/gpu_pooling resume build/pooling-restart --cpu-test
```

Omit `--cpu-test` for a physical GPU. PoCL CPU qualification is not physical
GPU compatibility or performance evidence; reports distinguish `is_gpu` and
`hardware_qualified`. The manual hardware workflow needs an existing runner.
No test result is asserted by this guide until its exact revision is run.
