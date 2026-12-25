# Typed normalization and logits classification (lot 51B)

This is the additive FP32/FP64 vertical. The legacy FP32 Layer, loss, fit,
and checkpoint formats are unchanged. Import `nimml` (facade) or the
explicit `nimml/ops/typed_normalization`, `nimml/ops/typed_logits`,
and `nimml/nn/typed_mlp` modules. All inputs in one operation must use
the same Float32 or Float64 type; there is no silent FP32 transit, cast,
automatic demotion, or mixed-precision normalization yet.

## Raw operations and autograd

- `typedLayerNormForward(x,gamma,beta,epsilon,capture=true)` handles
  nonempty rank-2 [batch,feature] views, with feature-vector affine
  parameters. Population variance over features. For rank-1 input, or
  other leading dimensions, explicitly reshape before calling.
- `newTypedBatchNorm1d(features,float64,epsilon,momentum)` owns running
  state in the selected precision. `typedBatchNormForward(state,x,gamma,
  beta,training=true,capture=true)` normalizes each feature over the
  batch. Training requires at least two rows. The normalization uses
  population variance; the running variance uses the unbiased sample
  variance and momentum is the weight of the new observation.
  Evaluation uses fixed running statistics (initial mean zero/variance
  one) and does not mutate them. `runningStats(state)` returns copies
  and a successful training-forward counter.
- `typedNormBackward(cache,upstream)` returns input, gamma and beta
  adjoints. Eval backward differentiates the fixed statistics expression;
  no gradient is computed for running statistics. Cache ownership is
  independent of later public tensor mutations and state updates.
- `typedLayerNorm` and `typedBatchNorm` are autograd-aware variants,
  capturing the VJP only when gradient recording is enabled and at least
  one operand is tracked. Raw functions reject tracked inputs; use
  explicit detach when requesting only raw values.
- `softmaxLogitsRaw` produces row-wise probabilities; `typedSoftmax`
  attaches its VJP. `crossEntropyLogitsRaw(x,labels)` consumes class
  indices (one integer per row, 0-based), returns summed cross-entropy,
  the unscaled logits gradient, and the number of examples.
  `typedCrossEntropy(x,labels,mean=true)` returns a tracked one-element
  tensor and divides by examples when mean=true.

Numerical contract: finite inputs, positive finite epsilon, valid shapes
and labels; non-representable required values raise TypedNumericalError
(a ValueError). Normalization works in coordinates shifted by a sample
and scaled by the maximum deviation; it falls back to scaled raw input
if the shift itself overflows. A compensated centered second pass and
hypot with sqrt(epsilon) avoid materializing variance when only a
standard deviation is needed. BatchNorm training does require a
representable running variance; failure in any channel leaves *all*
state and the counter unchanged. State is exclusive to a caller, not
concurrent mutable or integrated into the optimizer/checkpoint
transaction; a successfully completed BN forward updates state even if
the caller later discards the batch. No BatchNorm2d or fused Dense+BN in
this lot.

Cross-entropy shifts by the maximum, evaluates log1p on the sum excluding
one maximum, and computes the target adjoint from the sum of *other*
classes to preserve tiny confident losses/gradients. There is no one-hot
target tensor and no separate probability tensor for the fused loss.
Numerical comparisons use explicit FP32/64 tolerances, not a new
bit-identical transcendental contract across compilers/libm. No relaxed
tolerance in the strict optimizer.

## Typed MLP with a normalized stage

`typedDenseNorm(w,b,gamma,beta,taTanh,epsilon=1e-5)` expresses
Dense → LayerNorm (trainable affine parameters) → activation. All four
owners are registered by stable identity, including tied/frozen owners.
Use the same strict precision policy as a regular typed Dense. No second
model class. The existing `typedDense` remains unchanged, with no
normalization cache allocated on an all-Dense model.

```nim
import nimml/core/[tensor, dtype]
import nimml/nn/typed_mlp
import nimml/optim/typed_optimizer

let d = dtFloat64
let p = parameterPrecision(d,d,d,d,d)
let w1 = newTypedParameter("w1", onesOf[float64]([3,4]), p)
let b1 = newTypedParameter("b1", zerosOf[float64]([4]), p)
let g1 = newTypedParameter("g1", onesOf[float64]([4]), p)
let n1 = newTypedParameter("n1", zerosOf[float64]([4]), p)
let w2 = newTypedParameter("w2", onesOf[float64]([4,3]), p)
let b2 = newTypedParameter("b2", zerosOf[float64]([3]), p)
let net = newTypedMlp([typedDenseNorm(w1,b1,g1,n1,taTanh),
                       typedDense(w2,b2)], float64)
let opt = newTypedOptimizer(typedAdamWConfig(), net.parameters)
let x = onesOf[float64]([2,3])
let step = net.trainCrossEntropyStep(opt,x,[0,2],tdmAutograd)
doAssert step.batch.status == tbAccepted
doAssert step.update.status == typedApplied
```

The example is intentionally not an initialization recipe (use suitable
non-symmetric learned or random weights in practice). The final stage
must have identity activation; softmax is fused into the loss, never
applied twice. `predict` returns logits. To get probabilities use
`softmaxLogitsRaw(net.predict(x))`.

For unequal microbatches call `accumulateCrossEntropy` (with the same
positive lossScale), then `opt.step(lossScale=...,divisor=totalExamples)`.
Manual and autograd paths use the same normalized VJP and retain the
existing owner-wide staged gradient commit. Nonfinite batch/combined
adjoints leave pending gradients unchanged; malformed labels are errors,
not skipped batches. MSE still divides by total target elements rather
than examples; `typedDenseNorm` can also be used with MSE. BatchNorm1d
is a standalone raw/autograd primitive, not a stateful TypedMlp stage.

## CPU and memory

The loops use checked geometry once, then typed pointers and strides,
without a full contiguous copy. Only a fresh output is allocated for
inference LayerNorm or BatchNorm evaluation without capture. Fused
cross-entropy allocates one gradient tensor, not a one-hot tensor and a
softmax tensor. VJP caches retain normalized values, group inverse
standard deviations, and a feature-sized gamma snapshot. BN running
statistics are staged in feature-sized tensors. Normalized MLP stages
do make feature-sized owner snapshots while the original owners are
pinned; weights still use the existing scoped GEMM without full copies.
No claim of a native SIMD norm/softmax kernel yet: these reference
implementations use the C math library and typed pointer loops.
Architecture-specific contraction/optimizer dispatch from lot 51-CPU
remains active on the surrounding Dense stages. Further layout blocking
and native vector kernels should be chosen using measured profiles
rather than replacing this numerical reference prematurely.

## Qualification

`python3 tools/typed_norm_logits_oracle.py` reproduces the frozen
Decimal85 fixture using only the standard library. The test compares
normalization forward/VJP, BN train/eval statistics and VJP, logits
loss/probability/VJP, and real two-layer normalized SGD/AdamW
classification trajectories (including input/owner gradients, weights,
moments and step counters). It also covers strided views, cancellation at
large offsets, overflowing variance with representable normalized output,
tiny losses, state/cache independence, invalid labels and shape/epsilon,
ties, frozen owners, uneven microbatches, gradient rollback, and
accounted memory. Use `bash tools/run_typed_norm_logits.sh release`,
`bounds`, `sanitize`, `scalar` or `fma`. FMA mode explicitly reports
whether the host supports targeted instructions. The existing reference
workflow pairs the actual NimML SGD/AdamW observations with actual
PyTorch CPU trajectories and the same Decimal oracle; no claim that
either library universally dominates the other.

The previous VPS CPU qualification is recorded in
[TYPED_CPU_OPTIMIZATION.md](TYPED_CPU_OPTIMIZATION.md).
