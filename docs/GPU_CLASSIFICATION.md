# Resident OpenCL multiclass classification — lot 94

Optional Linux/FP32 Dense (ReLU Dense)* models now support mean sparse
cross entropy in addition to the unchanged default MSE. All output layers
are linear. Training consumes logits, never a pre-applied softmax.

```nim
import nimml
import nimml/gpu

proc classify(x,labels,testX,testLabels: Tensor) =
  let ctx = newOpenClContext() # actual GPU required, no fallback
  defer: close(ctx)
  let cpu = sequential(dense(x.shape[1],16),activationLayer("relu"),dense(16,3))
  let model = toOpenCl(cpu,ctx,optimizer=openClAdamW(),
                       lossKind=oclSparseCrossEntropy)
  defer: close(model)
  discard fit(model,x,labels,epochs=20,batchSize=32,learningRate=0.001'f32)
  echo evaluate(model,testX,testLabels).metrics # accuracy, not RMSE
  let probabilities = predictProbabilities(model,testX)
  let logits = predict(model,testX)
```

The executable [gpu_classifier.nim](../examples/gpu_classifier.nim) defines
all data, trains on synthetic three-class points, evaluates separate points,
and qualifies inference export plus an optimizer-state restart. It is not
a real-dataset/generalization claim.

## Target and numerical contract

Logits are [N,C], 2 <= C <= 2^24. Labels are detached FP32 [N,1]
containing exact integers 0 <= label < C; they are not distributions or
one-hot arrays. This uses the existing FP32 device storage; it is not a new
integer device dtype. Noninteger, out-of-range and nonfinite targets fail.
Host fit/session creation validates the entire supplied target tensor before
any step. Device targets are checked in the kernel before integer conversion
or target indexing; invalid rows produce a rejected numerical result.

For row maximum m and sum s = sum(exp(logit-m)), the row loss is
(m-logit[label])+log(s). The mean divides by N, not N*C. Its gradient is
(softmax-onehot)/N. The shifted expression preserves log(C) even with a huge
common offset; it never computes log(softmax), clips probabilities, or uses
an epsilon to hide underflow. Finite logits whose true FP32 loss overflows
still fail rather than silently saturating. OpenCL exp/log are ordinary
OpenCL C 1.2 built-ins, no relaxed math and no FP64 device extension.

Low-level primitives are softmax, sparseCrossEntropyLoss,
sparseCrossEntropyGradient and sparseAccuracy. They return new resident
buffers. Accuracy chooses the first class at a logit tie. Empty-row softmax
is allowed; mean loss/accuracy and training require a nonempty batch.
The row kernel uses ordered serial class reductions per work item. This is
a correctness baseline, not a large-vocabulary or GPU-throughput claim.

The low-level OpenClMlp trainStep accepts lossKind per call, as it accepts a
learning rate. OpenClModel instead owns an immutable objective selected at
construction; fit, trainStep, evaluate and sessions use that objective.
Only scalar losses, accuracy and validity flags are read back during these
operations. Weights, gradients, activations and moments remain resident.
Explicit predict/download/snapshot APIs still transfer their requested data.

## High-level compatibility and persistence

MSE remains the default. Existing fit signatures and output semantics remain:
predict always returns raw linear output; predictProbabilities is explicit
and rejects an MSE model. Evaluation reports mean cross entropy and accuracy,
weighted by the number of observations including a short final mini-batch.
SGD, Adam and AdamW share the existing all-parameters-and-moments transaction.
Invalid labels or recoverable allocation/numerical errors commit no step.

Training checkpoints for MSE keep v1 unchanged. Classification checkpoints
use nimml-opencl-training/v2 with a mandatory sparse_cross_entropy loss tag.
Both are read by this release; older code rejects v2 instead of resuming it
as MSE. Restore requires matching topology, optimizer AND objective. Sessions
embed that versioned model and retain their existing progress/data format,
including exact label/data fingerprints and shuffle/PCG state.

saveModel/toCpuModel still export a standard unconfigured inference model
with linear logits; they do not save an objective or optimizer. For a fresh
classifier from such a weights-only file, use
loadOpenClModel(ctx,path,lossKind=oclSparseCrossEntropy,optimizer=openClAdamW()).
To resume optimizer history and objective, use loadOpenClTrainingCheckpoint
or loadOpenClTrainingSession. CPU configured models still require explicit
discardTrainingState=true before a weights-only transfer.

## Qualification

The new independent suite covers row sizes and class counts around 256,
large common offsets, shift invariance, full FP64 probability/gradient/loss
checks, finite differences and a 12-step two-layer SGD trajectory. It also
checks bad labels/logits, shapes, contexts, limited memory, preflight rejection,
all three optimizers, partial-batch metrics, objective mismatch and corrupt
schema rejection, plus classification session continuation after reload.
The native mock tests allocation, argument, execution, close and ownership
errors under ASan/UBSan. A mock does not execute math. The separate workflow
runs actual kernels under PoCL CPU in release and checked builds, then the
standalone example. The preexisting full OpenCL workflow remains required
qualification for regression behavior and checkpoint/session compatibility.

Physical GPU qualification is a separate manual job on an already configured
self-hosted runner; PoCL reports is_gpu=false and hardware_qualified=false.
There is no GPU vendor, speed or cross-driver bitwise claim without an actual
hardware receipt. No class weights, ignored labels, label smoothing, soft
labels, multilabel BCE, CNN or GPU autograd are added by this lot.

Reference definition: [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html).
