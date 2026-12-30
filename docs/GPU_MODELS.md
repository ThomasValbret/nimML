# High-level Model integration with OpenCL — lots 90–91

The optional `nimml/gpu` facade accepts an ordinary CPU `Model`, trains its
independent device snapshot, and writes the existing CPU inference checkpoint
format. It reuses `OpenClMlp`, `History`, `EvalResult`, `Dataset` and `DataLoader`.
`import nimml` alone remains CPU-only, with no OpenCL loader dependency.

## Supported contract

The model must be a nonempty Sequential chain `Dense (ReLU Dense)*`, with
FP32 built-in Dense layers, trainable independent weights and a linear
output. Shared/frozen parameters, functional graphs, custom subclasses,
mixed precision, incompatible shapes and other activations are rejected
before allocating device parameters. A private activation factory identity
prevents a renamed `tanh` object from being mistaken for a ReLU.

`toOpenCl(source, context)` snapshots structure, names and parameter values.
It neither moves nor binds CPU storage. Later modifications/training on
either side do not affect the other. CPU optimizer, pending gradients,
autograd graphs and activation-checkpoint policy are not transferred.
Configured/bound/checkpointed models are rejected unless the caller sets
`discardTrainingState=true`, explicitly requesting a weights-only snapshot.
This permission does not modify or erase the source model's state.

The accelerator context still requires a GPU by default, with no fallback.
Only explicit `oclCpuTest` chooses a CPU OpenCL implementation for testing.
Linux, FP32 and synchronous exclusive use remain the supported boundaries.

## Train and save

The complete executable is [gpu_model.nim](../examples/gpu_model.nim). With
rank-2 `x` and `y` defined, the core flow is:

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

let restored = loadModel("model.safetensors") # ordinary CPU inference
```

Training uses mean MSE and defaults to plain SGD. Lot 91 adds explicit
`optimizer=openClAdam()` or `optimizer=openClAdamW()` to `toOpenCl`,
`newOpenClMlp` and `loadOpenClModel`; see [GPU optimizers](GPU_OPTIMIZERS.md)
for equations, memory costs and transactional moments. The CPU `configure`
state is not transferred. Arbitrary losses/metrics, schedulers, callbacks,
AMSGrad and early stopping remain unsupported; options are not silently ignored.

Host tensor mode uploads one mini-batch at a time using the existing
synchronous DataLoader. Weights, gradients and optimizer moments remain
on the device. It retains the partial last batch, uses a local seeded PCG
stream, and starts a fresh loader on each call. `valX` and `valY` must be
supplied together. All host input/target shapes and finite values are checked
before the first update. Tracked host tensors must be explicitly detached.

Resident mode accepts previously uploaded `OpenClTensor` inputs and targets:
`fit(model, deviceX, deviceY, epochs=20, learningRate=0.01'f32)` performs one
full-batch step per epoch. Resident `predict` returns a device tensor;
`predict` with a CPU tensor performs explicit upload and output readback.

`History.trainLoss` is sample-weighted PRE-update MSE over the epoch's
batches, not loss recomputed after the epoch. Validation uses the current
post-epoch model. `evaluate` returns global mean MSE and RMSE, correctly
weighted for partial batches and multiple output columns. Accuracy fields
remain zero/empty, since this is regression. No update occurs in evaluation.

## Ownership, failure and checkpoints

The engine retains transactional per-step updates. An error in a later batch
does not undo preceding successful batches or whole epochs. No host tensor,
original CPU model, or caller-owned device batch is mutated. The model must
not be used concurrently with training, close or snapshot. Device temporaries
are closed on success and exception paths. Closing the adapter leaves its
context and CPU source alive.

`toCpuModel` returns a fresh unconfigured Model in evaluation mode, with
independent FP32 storage and zero gradients. Construction does not draw
random weights. `saveModel` delegates to existing checkpoint serialization;
`loadOpenClModel(ctx,path)` imports such a supported model back to OpenCL.
These are **inference/weights snapshots**, not complete GPU training state:
optimizer moments and steps restart at zero, DataLoader RNG/position is not
restored, and the optimizer must be chosen anew (default SGD). With plain
stateless SGD and an explicitly identical learning rate/batch, continuation
can be checked. Adam/AdamW stateful continuation is NOT provided by saveModel.

## Qualification

`tests/test_opencl_models.nim` covers CPU/OpenCL prediction and mini-batch
training parity, partial-batch metrics, deterministic shuffling, resident
vs host mode, ordinary save/load and next-SGD-step parity, independent snapshots,
explicit training-state reset, rejected architectures/aliases/subclasses,
invalid/nonfinite inputs, budget failures, foreign contexts and cleanup.
It runs in release and with bounds/overflow checks. The workflow retains
all previous inference and independent FP64 training checks and adds the
[Adam/AdamW qualification](GPU_OPTIMIZERS.md).

```sh
nim c --path:src --threads:on --mm:atomicArc -d:release --passL:-lm -o:build/gpu_model examples/gpu_model.nim
build/gpu_model             # physical GPU required
build/gpu_model --cpu-test  # explicit PoCL CPU qualification only
```

The JSON receipt records device, commit and whether a physical GPU was used.
PoCL results establish actual OpenCL execution on CPU, not vendor GPU
compatibility or speed. The physical-GPU job remains manual-only.

Related: [backend](GPU_OPENCL.md), [resident training](GPU_TRAINING.md),
[GPU optimizers](GPU_OPTIMIZERS.md), [public workflows](PUBLIC_WORKFLOWS.md).
