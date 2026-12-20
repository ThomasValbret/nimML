# Regularized logistic classification

This is an additive classical ML estimator; the existing
`fitLogisticRegression` API and its wire format remain unchanged.

```nim
import nimml

proc classify(x,y,query:Tensor):Tensor =
  let m=fitRegularizedLogistic(x,y,alpha=0.1,l1Ratio=0.7)
  if not m.regularizedLogisticConverged:
    raise newException(ValueError,"classifier did not converge")
  saveClassicModel(m,"classifier.nml")
  let restored=loadClassicModel("classifier.nml",RegularizedLogistic)
  restored.predictRegularizedLogisticProba(query)
```

The objective is **mean** negative log-likelihood plus
`alpha * l1Ratio * sum(abs(W)) + alpha * (1-l1Ratio) * sum(W²)/2`.
Alpha is positive; ratio 0 is ridge, ratio 1 is L1, intermediate
ratios are Elastic Net. `fitL1Logistic` is the pure L1 shortcut.
Intercepts are optional and unpenalized. There is no implicit variance
scaling; penalty strength is tied to the original feature units. Fit
uses anchored FP64 centering when an intercept is requested, avoiding
cancellation at large Float32 offsets. Use an explicit train-only
standardization step when features differ greatly in scale.

Binary classification uses a single positive-class logit (second
sorted ID). Multiclass classification uses joint multinomial softmax
with one logit per class; this is **not** one-vs-rest. At least two
observed classes are required. Labels can be any finite integral
Float32-representable class IDs, sorted in increasing order. The
probability tensor is `[N,K]` in that order; labels are `[N,1]`.
Exact ties use the first sorted class. Empty queries are supported.
Loss and probabilities use stable sigmoid/softmax arithmetic.

The proximal solver uses FP64 parameters, joint smooth-loss gradients,
soft thresholding, accelerated extrapolation, monotone restart and
backtracking. It exposes `regularizedLogisticIterations`,
`regularizedLogisticObjective`, `regularizedLogisticKkt` and
`regularizedLogisticConverged` (absolute infinity norm KKT violation
at most tolerance, including unpenalized bias). The maximum iteration
limit returns an explicitly nonconverged standalone state; budget
exhaustion or nonfinite arithmetic raises instead. Convergence is
required by factories and selectors. In ill-conditioned or very
large-unit problems an absolute tolerance may be difficult to reach;
standardize or adjust explicit limits/tolerance. Different from
sklearn's inverse regularization parameter: for the mean loss objective,
`C = 1/(N*alpha)` for the unweighted sklearn reference.

The coefficients accessor returns a new FP64 tensor of shape
`[1,D]` (binary) or `[K,D]` (multiclass), intercept accessor returns
biases in original feature coordinates. Prediction uses the centered
FP64 state, not the potentially cancellation-prone reconstructed
intercepts. Pure L1 can have nonunique solutions (especially multinomial
softmax); compare objective and probabilities, not arbitrary equivalent
coefficient vectors. Direct predictions/serialization of an explicitly
nonconverged standalone model are permitted; callers should check flag.

## Integration

```nim
let spec = persistentPipeline(
  [standardizeStep(), regularizedLogisticSelectorStep(alpha=0.05)],
  persistentRegularizedLogisticEstimator(alpha=0.1, probabilities=true))
```

The ordinary `regularizedLogisticEstimator` returns the same inference
contract. The embedded `fitRegularizedLogisticSelector` and pipeline
step require a positive L1 ratio. Importance is the max absolute
coefficient over the fitted heads. Retain all features above
`minAbsCoefficient`, optionally cap at `maxFeatures` (0 means no
cap, ties use original index, output preserves original column order).
No padding with zeros; reject an empty support. The selector adds a
wire enum value without changing existing values. Persistence uses
classic tag 35 and pipeline output-mode flag; older readers will not
understand the additive tag/enum.

## Work and limits

Scores and residuals parallelize over rows, gradient over independent
coefficients, and probability conversion over rows through the
existing execution context. Reduction order per coefficient and total
loss are stable across thread counts. Backtracking and optimization
iterations remain sequential. Each objective/gradient evaluation is
O(N*D*K), workspace O(N*D+N*K+D*K), charged before use against
`maxWork` and `maxBytes` (default 500M work units / 128 MiB model
working allocation estimate, not total process RSS). At most 4096
classes and 1 million parameters including bias. For binary, K=1 in
the optimizer. Float32 tensors are preserved at the public boundary.
No sparse input, sample/class weights, warm start, incremental training,
automatic regularization path or missing-value imputation in this lot.
