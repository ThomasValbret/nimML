# Lasso, Elastic Net and embedded feature selection

Dense Float32 input tensors use a private FP64 solver. The fitted model
does not retain the training rows. No existing regression or Tensor API
is changed.

```nim
import nimml

# X is [N,D], y is [N] or [N,1]; learning and test features share width.
let model = fitElasticNet(X, y, alpha=0.1, l1Ratio=0.7)
if model.regularizedConverged:
  let selected = model.regularizedSelectedFeatures
  let coefficients = model.regularizedCoefficients
  let predictions = model.regularizedPredict(Xtest) # [N,1]
  saveClassicModel(model, "elastic-net.nimmlclassic")

let restored = loadClassicModel("elastic-net.nimmlclassic", RegularizedRegression)
let predictions = regularizedPredict(restored, Xtest)
```

The exact objective for N training rows is

```
||y - X*w - b||² / (2*N)
+ alpha*l1Ratio*||w||_1
+ alpha*(1-l1Ratio)*||w||² / 2
```

`alpha > 0`, `0 <= l1Ratio <= 1`. The unpenalized intercept is fitted
by default; use `fitIntercept=false` for regression through the origin.
`fitLasso` is the pure L1 endpoint (ratio 1). Ratio 0 gives the
ridge endpoint; its penalty normalization differs from
`fitLinearRegression(ridge=...)`, which uses the unnormalized squared
error and a penalty of ridge, so match ridge to N*alpha for comparison.

Columns and targets are centered relative to their first observation,
then the relative FP64 means are removed; the fitted model retains both
anchors and offsets for prediction at large offsets. The solver uses
deterministic cyclic coordinate descent with the exact scalar soft
threshold, zero-initialized weights, and refreshes residuals after each
sweep. Diagnostics:

- `regularizedConverged` reports whether the relative KKT bound is met.
- `regularizedSweeps`, `regularizedObjective`,
  `regularizedKktViolation` (absolute max), `regularizedRelativeKkt`
  (max coordinate-wise normalized violation).
- `regularizedAlpha` and `regularizedL1Ratio` expose the fitted
  regularization parameters, and `regularizedIntercept` returns the
  intercept in the original coordinates.

For an included coefficient, the residual checks the gradient plus
lambda1 times its sign; at zero it checks the excess above lambda1.
The relative scale is max(lambda1, sqrt(column mean square) times
sqrt(target mean square), abs(lambda2*coefficient), 1e-300).
Default tolerance is 1e-7, and maxSweeps is 1000. Reaching maxSweeps
returns a model with an explicit false convergence flag, not a guarantee
of an optimum. Fit budgets raise ValueError on exhaustion; selectors
and pipeline factories reject nonconverged models. For rank-deficient
pure Lasso problems the minimizer's coefficients/support may not be
unique; cyclic feature order resolves the solver's trajectory, not
mathematical nonuniqueness. A positive L2 term improves this conditioning.

## Embedded selection and pipelines

```nim
let selector = fitLassoSelector(X, y, alpha=0.05, maxFeatures=20)
let reducedTrain = selector.selectFeatures(X)
let reducedTest = selector.selectFeatures(Xtest)
let ids = selector.selectedFeatures
let scores = selector.featureScores  # absolute FP64 coefficients

let spec = persistentPipeline(
  [standardizeStep(), elasticNetSelectorStep(alpha=0.05, l1Ratio=0.7,
                                              maxFeatures=20)],
  persistentElasticNetEstimator(alpha=0.01, l1Ratio=0.5))
let fitted = fitPipeline(spec, X, y)
let pred = fitted.predict(Xtest)
```

The selector keeps coefficients strictly above minAbsCoefficient
(default zero); maxFeatures=0 means all selected features. A positive
bound keeps at most that many, ordered by largest absolute coefficient
with lower original index breaking exact ties, then in original column
order. It never pads with zero coefficients, and explicitly rejects
an empty selected feature set. Standalone models can still predict
with an all-zero solution and an intercept. Elastic Net selectors require
a nonzero L1 ratio. Their scores are coefficient magnitudes, not
p-values, probabilities or causal importance. Fit transforms only on
training data; the existing cross-validation/model-selection API can
tune alpha/ratio through the factories. Use `lassoEstimator`,
`elasticNetEstimator` or their persistent counterparts.

No automatic variance scaling or normalization is performed; the penalty
and coefficient ranking depend on input units. To select on a comparable
scale, explicitly use train-only standardization before selection.
Highly correlated variables can be exchanged under Lasso; selection
stability across folds is not guaranteed. The current estimator is for
scalar regression, not a penalized logistic/classification solver.

## Cost, reproducibility and persistence

For N rows and D features, preparation and each sweep take O(ND) work.
The temporary feature-major FP64 matrix is O(ND), with O(N+D) extra
solver state and a possible contiguous Float32 input copy. Only O(D)
state survives. Independent column preparation, per-row residual
refresh, per-column KKT checks and prediction use the existing multicore
pool; sequential coordinate updates are deliberately not parallelized
because they depend on the previous residual. A small problem stays
serial. Ordered reductions make states reproducible across thread
counts within a build; no speedup is promised for small workloads.

Default budgets: 500 million estimated loop-work units and 128 MiB
estimated temporary bytes (not process RSS). Work is charged at setup
and per sweep, so large problems that converge early are not rejected
solely because maxSweeps is large. Feature width is capped at one million;
nonfinite input/state and Float32 prediction overflow raise ValueError.
The codec uses new tag 31 and the selector appends fsElasticNetRegression
to the existing selector enum (tag 24). Older readers reject new artifacts;
existing payload encodings are preserved. Models are inference artifacts
with diagnostics; no training matrix, warm start or solver continuation
state is stored.

Current scope: scalar regression, fixed regularization chosen by caller.
Multi-output targets, warm-start paths and automatic feature stability
selection are not included. For classification see [regularized logistic](REGULARIZED_LOGISTIC.md).

## Weighted and native sparse regression

The standalone fit functions also accept `sampleWeight` (Float32 tensor
of shape [N] or [N,1]) for both dense and canonical CSR inputs:

```nim
let dense = fitElasticNet(X, y, sampleWeight=weights, alpha=0.1)
let sparse = fitLasso(toCSR(X), y, sampleWeight=weights, alpha=0.1)
let prediction = sparse.regularizedPredict(toCSR(Xtest))
# Either fitted model can predict dense tensors or CSR matrices.
```

Weights must be finite, nonnegative, and have positive total mass. They
are normalized in FP64: the loss becomes
`sum(weight[i] * residual[i]^2) / (2 * sum(weight))`, while the
regularizer is unchanged. Scaling all weights by a positive constant
therefore leaves the mathematical optimum unchanged. Zero weight
contributes no loss; features and labels must still be valid. The
intercept and centering use weighted means. With no weights, the
original dense path and normalization remain unchanged.

The sparse path uses CSR and its transpose, performing centered cyclic
coordinate updates with a shared residual shift for implicit zeros.
Preparation uses a range-sum tree to measure implicit-zero mass
without subtracting nearly equal cumulative weights. After each sweep
the residual is refreshed directly from the CSR rows. Work per sweep
is O(N + D + nnz); setup includes range sums in O((D + nnz) log N).
Workspace is O(N + D + nnz), not O(ND); coefficients remain dense.
Sparse prediction also accounts for nonzero training anchors missing
in query rows, costing O(D + nnz(query) + N * numberOfNonzeroAnchors).
The budget checks include these costs. For heavily dense inputs
prefer the existing dense overload. Sparse FP64 reductions differ in
order from dense ones, so compare with a numerical tolerance, not
byte-identical parameters across formats. Within each format the
multicore reductions use stable order.

Weights and CSR input do not change the stored model format or require
the training weights at inference. The original Tensor-based pipeline and selector signatures remain
unweighted. Use the additive weighted selectors and
[weighted pipeline APIs](WEIGHTED_EVALUATION.md) for weighted dense
workflows, and [sparse workflows](SPARSE_WORKFLOWS.md) or the standalone methods for CSR fitting and prediction.
