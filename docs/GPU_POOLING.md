# Max/average pooling and pooled CNN models — lot 97

The optional `nimml/gpu` facade adds resident FP32 NCHW max and average
pooling, their input adjoints, and high-level CNN conversion/training/resume.
Ordinary `import nimml` remains independent of OpenCL. Linux, synchronous
exclusive use and explicit GPU selection remain the backend contract.

## Primitive contract

`openClPool2dConfig(kernelH, kernelW, strideH=-1, strideW=-1, kind=oclMaxPool)`
uses each window extent for its default stride. Other nonpositive strides
are rejected. `kind=oclAvgPool` selects the arithmetic mean.

`pool2dOutputShape(shape, config)` checks NCHW geometry without device storage;
`pool2d(x, config)` returns a fresh device output and
`pool2dBackward(x, upstream, config)` returns a fresh device input gradient.
All operands must share a live context. Shape, int32 dimensions and byte-size
overflow are checked independently at the Nim and native boundaries.

There is no padding, dilation, ceil mode or adaptive pooling. Output sizes
are floor((H-kH)/sH)+1 and floor((W-kW)/sW)+1; incomplete trailing windows
are omitted. Channels and spatial dimensions must be positive, the window
must fit, and the sample dimension N may be zero. Strides may exceed the
window; uncovered input positions have zero gradient.

Max ties select the **first row-major position**, including equal signed
zeros. Backward recomputes this selection from the unchanged forward input;
there is no lossy FP32 index tensor or hidden mutable context. Average
pooling divides by the full window area. Overlapping backward contributions
are added in output row-major order by one writer per input coefficient,
without floating-point atomics. Inputs and upstream gradients must be finite;
nonfinite values or a nonfinite computed output/gradient raise
`OpenClNumericalError`. No user tensor is modified. Only scalar validity flags
are read back to the host; tensors remain on the device.

These are correctness-first direct kernels. Recomputing maxima can be
expensive for large overlapping windows; finite checks also add synchronization.
No GPU latency, throughput or memory-bandwidth advantage is claimed.

## Existing Model API

The supported CNN prefix becomes `(Conv2D ReLU [MaxPool2D | AvgPool2D])+`,
followed by Flatten and `Dense (ReLU Dense)*`. Pooling is optional after
each convolution/ReLU pair; at most one built-in pool per pair. Consecutive
pools, pools before ReLU or in the Dense tail, subclasses and stateful pool
objects are rejected, not silently approximated.

```nim
import nimml
import nimml/gpu

let ctx = newOpenClContext() # Actual GPU required; no silent CPU fallback.
let source = sequential(
  conv2d(1, 4, 3, 3, pH=1, pW=1), activationLayer("relu"),
  maxPool2d(2, 2), flatten(), dense(4*4*4, 3))
let model = toOpenCl(source, ctx, inputShape=[1,8,8],
                    optimizer=openClAdamW(), lossKind=oclSparseCrossEntropy)
# x: detached [N,1,8,8]; labels: detached FP32 [N,1] exact class IDs 0..2.
# discard fit(model, x, labels, epochs=20, batchSize=32, learningRate=0.001'f32)
close(model)
close(ctx)
```

The `OpenClModel` type, resident engine, `fit`, `evaluate`, `predict`,
`predictProbabilities` and SGD/Adam/AdamW transactions are shared with the
existing implementation. Pooling introduces no optimizer slots. Forward
keeps the correct pre-pooling ReLU outputs for backward. Any recoverable
failure before commit, including a pool-adjoint overflow after Dense
candidates were created, preserves ALL old parameters, moments and steps.
No previous committed minibatch is rolled back.

`toCpuModel` and ordinary `saveModel` reconstruct the same built-in pool
layers and names; a native CPU inference file still requires CHW inputShape
and an explicit training objective when reimported into OpenCL. The shared
CPU architecture descriptor now serializes/rebuilds MaxPool and AvgPool;
it previously could only save a non-rebuildable fallback for these layers.
This addition is covered by the ordinary CPU architecture regression suite.

## Topology-safe checkpoints

Only models containing pooling use `nimml-opencl-training/v4`. Each Conv
stage records a `pool` object (kind, window, stride) or null. Version 4
requires at least one pool. Old Dense v1/v2 and unpooled CNN v3 writers and
readers retain their contracts. Older readers fail on v4, rather than
silently dropping pooling. Restoration requires equality of the complete
topology, including max versus average and the window/stride, even when
parameter shapes and Flatten width coincide. No extra learned tensors are
introduced. Resumable sessions compose the v4 model using their unchanged
outer format, dataset fingerprint, cursor, PCG state and current rate.

Memory ownership, no-overwrite publication, candidate restore and trust
limits are unchanged: trusted immutable local files; checksums are not
authentication; atomic publication is not power-loss durability; bitwise
resume is not a cross-driver or cross-hardware guarantee. Live old and new
states plus forward intermediates require extra memory.

## Qualification

`tests/test_opencl_pooling.nim` checks primitive forward and VJP against
independent FP64 loops (scatter oracle versus device gather), central finite
differences, first-maximum ties, signed zero, overlapping/gapped windows,
input widths 255/256/257, empty batches and noncontiguous host input.
The extended scalar CNN oracle checks 18 twelve-step trajectories across
max/average/mixed prefixes, MSE/CE and SGD/Adam/AdamW, every loss/weight/bias/
moment, a rate change and nonzero-history checkpoint reload. Further checks
cover host mini-lot parity, partial batches, CPU export, nine shuffled
sessions, semantic checkpoint corruptions, context/shape/nonfinite errors,
source ownership, memory failure and late update rollback.

`examples/gpu_pooling.nim` uses both pool kinds and an intervening stage
without pooling. CI runs save at step 5 and continuation to step 60, then
starts a second process to resume the 55 remaining steps and compare the
state files. Its three held-out samples are synthetic, not a generalization
claim or a benchmark. Run with an actual GPU by default, or explicitly
choose `--cpu-test` for PoCL:

```sh
nim c --path:src --threads:on --mm:atomicArc -d:release --passL:-lm -o:build/gpu_pooling examples/gpu_pooling.nim
build/gpu_pooling save build/pooling-session --cpu-test
build/gpu_pooling resume build/pooling-session --cpu-test
```

The dedicated workflow runs the numerical suite in release and with bounds/
overflow checks. A NON-COMPUTING ICD mock checks native allocation, creation,
argument/execution failures and lifetime under ASan/UBSan with leak detection.
Reports distinguish actual PoCL CPU execution from physical-GPU qualification;
the hardware job is manual-only and requires an existing configured runner.
All previous OpenCL suites remain enabled. Passing criteria here are not
execution results until the corresponding exact-head CI receipts exist.

Remaining boundaries: unit-dilation/group-1 high-level convolutions,
no residual graphs, GPU autograd, pooling padding/ceil/adaptive modes,
shared/frozen parameters or mixed precision. See also
[models](GPU_MODELS.md), [CNNs](GPU_CNN_MODELS.md),
[sessions](GPU_SESSIONS.md) and [convolution primitives](GPU_CONVOLUTION.md).
