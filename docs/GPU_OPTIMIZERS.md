# Resident OpenCL Adam and AdamW — lot 91

The optional FP32 backend supports plain SGD (unchanged default), Adam with
coupled L2 regularization, and AdamW with decoupled weight decay. This extends
the existing resident Dense/ReLU engine, not CPU autograd or CPU Optimizer.

## Use the existing model API

```nim
import nimml
import nimml/gpu

proc trainWithAdamW(x,y: Tensor) =
  let ctx = newOpenClContext() # actual GPU required, no fallback
  defer: close(ctx)
  let source = sequential(dense(x.shape[1],16), activationLayer("relu"),
                           dense(16,y.shape[1]))
  let model = toOpenCl(source,ctx,
                       optimizer=openClAdamW(weightDecay=0.01'f32))
  defer: close(model)
  discard fit(model,x,y,epochs=20,batchSize=32,learningRate=0.001'f32)
  saveModel(model,"model.safetensors")
```

The same `optimizer` argument is accepted by `newOpenClMlp` and
`loadOpenClModel`. `openClAdam()` defaults to beta1=0.9, beta2=0.999,
epsilon=1e-8, weightDecay=0; `openClAdamW()` defaults to decay=0.01.
`openClSgd()` preserves the previous zero-state, no-decay behavior.
Always choose a learning rate explicitly for Adam; the historical
`fit`/`trainStep` default remains 0.01 for backward compatibility.
Configuration is copied at construction. Changing the caller's config
object does not alter a live model, and there is no mid-training optimizer
switch API. Changing `learningRate` between calls retains the moments
and bias-correction step. Restoring a training checkpoint requires the same
optimizer configuration for an existing model (see below).

## Equations and residency

Adam first adds decay*parameter to the gradient. AdamW does not modify
the gradient for decay, instead multiplying the old parameter by
1-learningRate*decay before the adaptive update. Both update the first
and second exponential moments, correct them by 1-beta^step, and use
sqrt(corrected_second_moment)+epsilon in the denominator. Decay applies
uniformly to weights AND biases; parameter groups, bias exclusions,
AMSGrad, maximize, gradient accumulation and loss scaling are not supported.

Parameters, gradients and both moments remain on the selected device.
Only loss and finite flags return to the host during a step. Bias corrections
are scalar metadata computed in float64 on the CPU and rounded to FP32;
the OpenCL kernel itself requires no FP64 device feature. Epsilon/betas/decay
must be finite, epsilon>0, 0<=beta<1 and decay>=0. FP32 overflow in moment
formation is rejected, even when a wider-precision calculation might fit.

A fused kernel produces three fresh arrays (parameter, first moment, second
moment). The compiled program is reused; a kernel object is created and
released per candidate call. This first implementation prioritizes ownership
and failure isolation; it makes no latency or optimization claim.

## Atomicity and memory

Moments are logically zero and unallocated before the first successful step.
All layers' candidate weights, biases AND moments must pass finite checks
before the model-visible commit. Allocation, argument, execution or numerical
failure leaves the previous complete state and step counter unchanged.
Previously successful batches are not rolled back. Concurrent train/close,
external device loss and host-process termination are not transactional.

With total FP32 parameter payload P, committed Adam storage is 3P. During
candidate staging, old and new parameter/moment payloads can total 6P,
plus inputs, activations, gradients, transposes, reductions and driver
resources. `memoryLimit` covers live device tensors including moments and
candidates; it does not bound total driver/program memory. Temporary and old
moment buffers are released on error, successful commit and model close.

`optimizerConfig(model)` returns a value copy; `optimizerStateToCpu(model)`
returns explicit detached diagnostic snapshots and the committed step.
It is not a restore API and should not be called in a timed training loop.

## Inference snapshots and training checkpoints

`saveModel` retains the ordinary CPU inference format: optimizer kind,
moments, training steps, learning-rate policy and DataLoader RNG/position
are NOT saved. `loadOpenClModel(ctx,path,optimizer=openClAdamW())` loads
those weights with a NEW optimizer at step zero. It does not resume the
previous Adam trajectory. CPU configured models still require the existing
explicit `discardTrainingState=true` weights-only transfer permission.

Lot 92 adds the separate [training checkpoint API](GPU_CHECKPOINTS.md):
`saveTrainingCheckpoint`, `loadOpenClTrainingCheckpoint` and
`restoreTrainingCheckpoint`. These preserve weights, moments, configuration
and committed step. They do not persist data order, loader position or the
per-call learning rate. Existing `saveModel` semantics do not change.

## Qualification

`tests/test_opencl_optimizers.nim` compares four 12-step two-layer trajectories,
every parameter, both moments and losses against independent scalar FP64
loops (including a learning-rate change). It checks coupled vs decoupled
decay on zero-loss gradients, zero betas, snapshot independence, invalid
configuration, state-before/state-after overflow failures, partial candidate
rollback across layers, next-success parity, memory budgets, mini-batches
and the documented weights-only checkpoint reset.

`tests/test_opencl_adam_bridge.c` uses the non-computing mock ICD under
ASan/UBSan and leak detection to inject failures at each output allocation,
argument binding and execution, and reject foreign contexts. These tests
are ownership checks, NOT numerical/device qualification. The new actual
kernel suite runs in release and bounds/overflow-check modes under PoCL.
All earlier inference, SGD, model-bridge and missing-runtime suites remain.

PoCL CPU success must not be reported as a physical-GPU or performance pass.
The manual hardware job requires a configured self-hosted OpenCL GPU and
fails if absent. JSON receipts record device, compiler, commit and
`is_gpu`/`hardware_qualified`. No vendor compatibility claim is made without
an actual receipt. Linux/FP32/Dense/ReLU/MSE and synchronous use remain the
supported subset; CNN, attention and general GPU autograd are separate work.

Algorithm references: [Adam paper](https://arxiv.org/abs/1412.6980),
[PyTorch Adam equations](https://docs.pytorch.org/docs/main/generated/torch.optim.Adam.html),
[PyTorch AdamW equations](https://docs.pytorch.org/docs/main/generated/torch.optim.AdamW.html).
