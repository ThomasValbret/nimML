# Resident last-axis normalization — lot 102

Optional Linux OpenCL FP32 LayerNorm and RMSNorm on contiguous device
tensors shaped [N,D] or [B,T,D]. Leading dimensions can be empty, D is
positive, and the flattened row count fits int32. All operands must share
the same context. Scale and LayerNorm bias are shape [D]; RMSNorm has no
bias. Epsilon is positive finite FP32 (default 1e-5), added inside the
square root. LayerNorm uses population variance; RMSNorm uses mean
square. No implicit averaging of parameter gradients.

```nim
import nimml
import nimml/gpu

let ctx = newOpenClContext()
let x = toDevice(ctx, ones([2, 8, 32]))
let gamma = toDevice(ctx, ones([32]))
let beta = toDevice(ctx, zeros([32]))
let y = layerNorm(x, gamma, beta)
let upstream = toDevice(ctx, ones([2, 8, 32]))
let grad = layerNormBackward(x, gamma, upstream)
# grad.input, grad.scale, grad.bias are independent device tensors.
close(grad)
close(upstream)
close(y)
close(beta)
close(gamma)
close(x)
close(ctx)
```

For RMSNorm use `rmsNorm(x,gamma)` and
`rmsNormBackward(x,gamma,upstream)`; `grad.bias` is nil. Backward
recomputes row statistics and normalized values from the same unchanged
input, scale and epsilon as forward. LayerNorm backward does not need
bias. Empty leading rows produce empty input/output and zero parameter
gradients. No autograd graph or new high-level Model layer is introduced.
The primitive can be composed manually with existing SGD candidates;
the caller owns and commits candidates and closes temporary tensors.

## Numerical and ownership contract

A power-of-two input scale is chosen per row from max absolute input
and sqrt(epsilon). LayerNorm subtracts a scaled anchor before the mean
to retain small differences on top of a large offset. A second scale
bounds centered squared terms; ordered compensated FP32 sums, with
FP contraction disabled, avoid FP32 sum-of-squares overflow at large
input amplitudes. Constant centered rows use inverse sqrt(epsilon).
There is no required device FP64 extension. A nonrepresentable or
nonfinite inverse, intermediate, output or gradient is rejected.
Extreme cancellation and subnormal handling remain device-dependent;
no universal FP64 equivalence or fully overflow-proof gradient claim.

All result buffers are freshly logically owned and fully overwritten
before publication, including empty-batch parameter gradients when the
optional buffer cache is enabled. No operand is mutated. Native
preparation/backward allocate complete independent candidate outputs
and clean them on any failure. The Nim wrapper validates all input
and output values, including recomputed normalized values and inverse
scales, using existing device finite checks; only scalar flags cross
the host boundary. Temporary allocations and outputs are closed on
error. Optional cached idle payload may remain, within the context
budget. No changes to existing network engines, checkpoint formats
or optimizers.

## Qualification

The native ABI mock is non-computing and injects allocation, kernel
creation, argument and dispatch failures (including the second
backward kernel), invalid geometry, ownership and close. ASan/UBSan
and leak detection are enabled. Actual OpenCL suites compare every
forward and gradient coefficient with independent FP64 scalar
references, rank-2 and rank-3, empty rows, widths 1/255/256/257/513,
noncontiguous host views, constant rows, large offset, large and tiny
amplitudes, and both cache settings. Independent central finite
differences check the reference VJP; a manual 12-step SGD trajectory
per normalization checks loss and scale/bias updates. Additional
tests cover invalid epsilon/shape/context/nonfinite values, numerical
overflow, memory rollback and retry, scalar-only readbacks, and zero
outstanding live payload. Release and checked builds run on PoCL CPU.
The GPU job is manual-only on a preconfigured physical runner.

The implementation is correctness-first (ordered row and feature
reductions), not a tuned parallel reduction. No timing gate or speedup
claim. Full Transformer layers, attention, rotary embeddings and
integration with fit/checkpoints are separate work.
