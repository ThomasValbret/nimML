# Supervised learning: SVM, gradient boosting, calibration

All three modules are public via `import nimml`. They work on ordinary
Float32 tensors and independently of neural networks. Classifier outputs
are scalar original class IDs [N,1]; probability/margin columns follow
the sorted `classes(model)` IDs. Classification targets must be exact
finite integer IDs in [N] or [N,1]; at least two classes are required.
Nonfinite features are rejected. Strided dense features are supported.
Training and inference do not mutate inputs; do not mutate an input
concurrently with an operation.

## SVM

```nim
import nimml
let x = zeros([4, 2])
x.basePtr[0] = -2; x.basePtr[2] = -1
x.basePtr[4] = 1; x.basePtr[6] = 2
let y = zeros([4, 1])
y.basePtr[2] = 1; y.basePtr[3] = 1

let linear = fitLinearSVM(x, y, cost=1.0, tol=1e-4)
echo predictLinearSVM(linear, x)
echo decisionLinearSVM(linear, x) # margins, NOT probabilities
echo svmDiagnostics(linear)

let sparse = toCSR(x)
let sl = fitLinearSVM(sparse, y)
echo predictLinearSVM(sl, sparse)

let radial = fitKernelSVM(x, y, gamma=0.5,
                          maxKernelBytes=32*1024*1024)
echo supportCount(radial)
echo predictKernelSVM(radial, x)
```

- The squared-hinge objective is L2-regularized: 1/2 ||w||² +
  cost * sum(max(0,1-y*f)^2). A regularized intercept is represented as an
  extra constant feature of magnitude `biasScale` (default 1; 0 disables
  it). This is not the standard unregularized-intercept C-SVC. Features
  should usually be scaled. The RBF uses exp(-gamma*||x-z||²), plus the
  intercept kernel; gamma=0 selects 1/featureCount.
- Dual coordinate descent maintains FP64 coefficients and tests the
  projected KKT gradient after each sweep. `svmDiagnostics` returns the
  number of sweeps, maximum absolute violation of the bound-constrained
  dual conditions and a convergence flag for each binary model. A model
  is returned at the iteration cap even if not converged; inspect the
  flags before accepting results. `rng=nil` uses input order; an explicit
  seeded RNG shuffles the coordinates. Binary uses one model (second
  sorted class positive); multiclass uses one-vs-rest. Equal Float32
  margins resolve to the first sorted class.
- Linear dense and canonical CSR inputs share the solver; the CSR path
  visits only stored values (plus row work). The learned weights remain
  dense. Linear training is sequential coordinate descent, not independent
  asynchronous updates; large inference jobs distribute independent
  output rows under the existing execution context.
- RBF training is exact, dense, and materializes an N×N FP64 Gram. Its
  payload is capped by `maxKernelBytes` (default 128 MiB), without an
  implicit fallback to another kernel. The allocation also participates
  in the execution context's tensor memory budget. The cap is not a bound
  on total RSS; other model/workspace memory and ordinary Nim sequences
  still exist. The fitted model owns only the union of active support
  vectors and coefficients, not the Gram. RBF work scales quadratically
  in samples during training; for large sparse data use the linear path.
- Margins are not calibrated probability estimates. Finite representable
  Float32 margins are required. No epsilon-SVR or approximate kernel is
  implemented here.

## Gradient boosting

```nim
let reg = fitGradientBoostRegressor(x, y, nEstimators=30,
                                    maxDepth=2, learningRate=0.2)
echo predictGradientBoostRegressor(reg, x)
echo lossHistory(reg)

let cls = fitGradientBoostClassifier(x, y, nEstimators=30,
                                     maxDepth=2, learningRate=0.2)
echo predictGradientBoostClassifier(cls, x)
echo predictGradientBoostProba(cls, x)
echo decisionGradientBoostClassifier(cls, x)
```

- Squared-error regression starts from the target mean and fits CART
  regression trees to residuals; multinomial classification starts from
  log empirical priors, then fits one residual tree per class per stage
  (including two for binary classification). Every tree of a classification
  stage sees the same pre-stage probabilities. Stable softmax produces
  probabilities. These are model estimates, not a calibration guarantee.
- FP64 additive scores and losses; the existing CART stores Float32
  residual leaf predictions. `learningRate` is in (0,1], depth is bounded
  by `MaxTreeDepth`, `nEstimators=0` yields the constant baseline.
  `lossHistory` is training MSE or cross entropy including the initial
  baseline, not a validation score. A deterministic seed is used by
  default; an explicit RNG can be supplied for feature sampling.
- Stages are sequential by dependency. CART split search and large
  inference row loops use the scoped CPU pool. This is first-order
  gradient boosting, not XGBoost/LightGBM: no Hessian leaf optimization,
  histogram binning, missing-value directions, sparse tree construction,
  automatic early stopping, GPU or distributed training.

## Held-out temperature scaling

```nim
# heldOutX / heldOutColumnIds must be from a separate calibration split.
# Column numbers, not external IDs: map via classes(cls).
proc calibrate(cls:GradientBoostClassifier; heldOutX,heldOutColumnIds:Tensor):TemperatureCalibration =
  fitTemperatureScaling(decisionGradientBoostClassifier(cls, heldOutX),
                        heldOutColumnIds)

# On independent test data:
# let calibrated = calibrate(cls, heldOutX, heldOutColumnIds)
# let probabilities = applyTemperatureScaling(calibrated,
#                         decisionGradientBoostClassifier(cls, testX))
```

The inverse temperature is selected by bisection on the convex
cross-entropy derivative in a positive bounded interval (default
temperature [0.05,20], contains identity). Float64 shifted exponentials
avoid overflowing even for large Float32 logits. The fit will not increase
NLL on the calibration split (identity fallback). It does not certify
better test-set calibration; use an independent test split and report
metrics such as NLL. For SVMs, temperature scaling of margins is only a
restricted post-hoc mapping; no automatic Platt or isotonic calibration.

## Pipelines and tests

`linearSVMEstimator`, `kernelSVMEstimator`,
`gradientBoostRegressorEstimator`, `gradientBoostClassifierEstimator` work
with the train-only preprocessing and cross-validation API. These
adapters return predictions, not probability columns, so label-based
scores work with arbitrary labels; use direct fitted models for margins,
probabilities, diagnostics and calibration. The weighted dense and native CSR linear SVM pipelines are described in [weighted NB and SVM](WEIGHTED_NB_SVM.md).

The new analytical test is in portable, SIMD, strict bounds and ASan/UBSan
tasks. `nimble benchSupervisedEnsembles` runs the deterministic synthetic
benchmark. Fitted estimator and built-in pipeline persistence is now documented in
[classic persistence](CLASSIC_PERSISTENCE.md); arbitrary closures are not serialized.
