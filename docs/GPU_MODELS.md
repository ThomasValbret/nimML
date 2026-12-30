# High-level Model integration with OpenCL — lots 90–96

The optional `nimml/gpu` facade accepts an ordinary CPU `Model`, trains its
independent device snapshot, and writes the existing CPU inference checkpoint
format. It reuses the common resident engine, `History`, `EvalResult`,
`Dataset` and `DataLoader`. `import nimml` alone remains CPU-only.

## Supported contract

The original Dense contract is a nonempty Sequential `Dense (ReLU Dense)*`
chain with FP32 built-in layers, trainable independent weights and a linear
output. Lot 96 additionally accepts `(Conv2D ReLU)+ Flatten` before that
Dense tail, with an explicit `inputShape=[C,H,W]`; see
[high-level CNN models](GPU_CNN_MODELS.md) for spatial constraints and v3
training checkpoints. Pooling, residual graphs and arbitrary custom layers
are not accepted.

Shared/frozen parameters, functional graphs, custom subclasses, mixed
precision and incompatible shapes are rejected before device parameter
allocation. Private activation factory identity prevents renamed `tanh`
objects from being mistaken for ReLU.

`toOpenCl(source, context)` snapshots structure, names and parameter values.
It neither moves nor binds CPU storage. Later modifications/training on
either side do not affect the other. CPU optimizer, pending gradients,
autograd graphs and activation-checkpoint policy are not transferred.
Configured/bound/checkpointed models require `discardTrainingState=true`,
explicitly requesting a weights-only snapshot without erasing CPU state.

The context requires a GPU by default, with no silent fallback. Only explicit
`oclCpuTest` chooses a CPU OpenCL implementation. Linux, FP32 and synchronous
exclusive use remain the supported boundaries.

## Train and save

The complete Dense example is [gpu_model.nim](../examples/gpu_model.nim).
With rank-2 `x` and `y` defined, the core flow is:

```nim
import nimml
import nimml/gpu

let ctx = newOpenClContext()
let cpu = sequential(dense(2, 8), activationLayer("relu"), dense(8, 1))
let model = toOpenCl(cpu, ctx)
let history = fit(model, x, y, epochs = 20, batchSize = 32,
                  learningRate = 0.01'f32, seed = 42'u64)
let score = evaluate(model, testX, testY)
let predictions = predict(model, testX)
saveModel(model, "model.safetensors")
close(model)
close(ctx)
let restored = loadModel("model.safetensors")
```

Mean MSE and plain SGD remain defaults. Select `optimizer=openClAdam()` or
`openClAdamW()` explicitly; see [GPU optimizers](GPU_OPTIMIZERS.md). Select
`lossKind=oclSparseCrossEntropy` for sparse multiclasse classification with
linear logits and exact integer labels; see [classification](GPU_CLASSIFICATION.md).
The CPU `configure` state is not transferred. Arbitrary losses/metrics,
schedulers, callbacks, AMSGrad and early stopping remain unsupported.

Host tensor mode uploads one mini-batch at a time using the existing
synchronous DataLoader, retaining the incomplete last batch and a local
seeded PCG stream. Each `fit` call starts a fresh loader. All host data/target
shapes, finite values and labels are checked before the first update.
Tracked host tensors require explicit detachment. `valX` and `valY` must be
supplied together. CNN host input uses NCHW rather than rank 2.

Resident mode accepts previously uploaded `OpenClTensor` inputs and targets:
`fit(model, deviceX, deviceY, epochs=20)` performs one full-batch step per
epoch. Resident `predict` returns a device tensor; CPU-input `predict`
performs upload and output readback. Prediction stays linear;
`predictProbabilities` explicitly applies softmax for a classifier.

`History.trainLoss` is sample-weighted PRE-update loss over committed batches,
not loss recomputed after the epoch. Validation uses the post-epoch model.
`evaluate` returns global mean MSE/RMSE or mean cross-entropy/accuracy,
correctly weighted across incomplete batches. It performs no update.

## Ownership, failure and checkpoints

All model parameters and moments update transactionally per step. A later
batch error does not undo preceding successful batches. Caller tensors and
the source CPU model are not mutated. Do not use a model concurrently with
training, close or snapshots. Device temporaries clean up on success/failure;
closing a model leaves its context and CPU source alive.

`toCpuModel` returns a fresh unconfigured Model in evaluation mode, with
independent FP32 storage and zero gradients, without drawing random weights.
`saveModel`/`loadOpenClModel` are inference/weights snapshots: optimizer moments
and steps restart at zero, and objective is selected explicitly. CNN imports
also require inputShape again. Complete model/optimizer continuation uses
[training checkpoints](GPU_CHECKPOINTS.md); data order, rate, cursor and RNG
continuation uses [training sessions](GPU_SESSIONS.md). CNN spatial topology
and objective are included in those training formats.

## Qualification

The existing Dense suite retains prediction/mini-batch parity, partial-batch
metrics, deterministic shuffling, resident vs host mode, ordinary save/load,
independent snapshots, reset permissions, invalid architectures/aliases and
resource cleanup. It runs in release and bounds/overflow builds. Separate
CNN, optimizer, classification, checkpoint and session suites extend it.

```sh
nim c --path:src --threads:on --mm:atomicArc -d:release --passL:-lm -o:build/gpu_model examples/gpu_model.nim
build/gpu_model             # physical GPU required
build/gpu_model --cpu-test  # explicit PoCL CPU qualification only
```

Receipts record the exact revision and device. PoCL results establish actual
OpenCL computation on CPU, not vendor GPU compatibility or speed. The
physical-GPU job remains manual-only.
