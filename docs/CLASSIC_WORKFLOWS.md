# Classical machine learning workflows

The previous standalone estimators and tensor operations remain available.
This layer adds a common fit/predict contract, train-only preprocessing,
validation, metrics and opt-in sparse data structures. No Python or BLAS
dependency is introduced.

## Composable estimators and train-only preprocessing

```nim
import nimml

let x = full([12, 4], 0.1)
let y = full([12, 1], 0.2)
let spec = pipeline([standardizeStep(), pcaStep(2)], linearEstimator(0.01'f32))
let fitted = fitPipeline(spec, x, y)
let prediction = fitted.predict(x)

let report = crossValidatePipeline(spec, x, y, 3, meanSquaredError, seed=42)
echo report.foldScores, " mean=", report.mean, " std=", report.stddev
```

- Specifications contain configuration, not fitted state. A fitted pipeline
  owns its training data, including the samples retained by KNN; modifying
  the original training input after fitting does not alter it.
- `standardizeStep`, `minMaxStep` and `pcaStep(k, solver)` execute in the
  declared order. Each fit computes the transform parameters from **only
  the training examples**, and tests/predictions apply those frozen
  parameters. No test-set fit occurs during cross-validation.
- `fitStandardizeMatrix` and `fitMinMaxMatrix` avoid dataset per-row
  allocations on dense matrices while preserving the original statistics
  and rounding order. Existing Dataset transform APIs are unchanged.
- Adapters: linear/ridge, logistic (labels or positive-class probability),
  KNN (regression/classification), decision tree, random forest, Gaussian
  and multinomial Naive Bayes. The latter is designed for nonnegative
  inputs; do not center count vectors before applying it.
- Custom `EstimatorFactory` receives its own training tensors and RNG
  and returns a `PredictFn` closure. It must create **fresh** fitted state
  each invocation and not capture shared mutable model state. The predictor
  must read, not mutate, its input. Callback execution is not sandboxed.
  `ScoreFn` takes predictions and targets and returns a finite Float64 score.
- X is [N,D], scalar y is [N] or [N,1]; the pipeline passes [N,1] targets
  to estimators and scoring callbacks. Custom predictors may return
  [N] or [N,C]. Preprocessing may change feature width. `transformFeatures`
  is also exposed; with no transform a contiguous input may be returned
  as a view. No new serialization or generic partial-fit API is claimed.
- Fold evaluation is sequential, with independent deterministic RNGs
  derived from the supplied seed. Individual estimators use the existing
  execution context (including its thread budget). `mean` and population
  `stddev` are unweighted across fold scores, not pooled out-of-fold metrics.

## Cross-validation

```nim
let classifier = pipeline([standardizeStep()], treeEstimator(tkClassify))
let labels = zeros([12, 1])
for i in 6..<12: labels.basePtr[i] = 1
let classification = crossValidatePipeline(classifier, x, labels, 3,
  labelAccuracy, mode=cvStratified, seed=21)

# Or use an explicit partition with one integer group ID per observation:
let ids = zeros([12])
for i in 0..<12: ids.basePtr[i] = Scalar(i div 2)
let grouped = groupedFoldIndices(ids, 3, newRng(21))
let groupReport = crossValidatePipeline(spec, x, y, grouped, meanSquaredError)
```

Use integral scalar class/group IDs (including signed and non-contiguous
IDs). `stratifiedFoldIndices`
balances each class and total fold counts to within one; a class with fewer
than k samples cannot occur in every test fold. The grouped splitter greedily
places largest groups into the smallest fold, keeping each group wholly
held out in one fold. Grouped fold sizes need not be equal, and group
splitting does not guarantee class stratification. These functions require
2 <= k <= N (and at least k distinct groups for grouped splits).

Both also have Dataset view iterators: `stratifiedKFoldSplits` and
`groupedKFoldSplits`. Index lists use O(k*N) space; the original samples
are not copied by these views. The tensor pipeline materializes the
current train/test fold only. Custom full-partition folds are accepted
only when every row is held out once and each training set is the exact
complement. This is not a time-series splitter or nested/hyperparameter CV
driver. Use the independent test set for final evaluation.

## New metrics

- `meanAbsoluteError`, `meanSquaredError`, `rootMeanSquaredError`: equal
  nonempty tensor shape, FP64 reductions; nonfinite inputs rejected.
- `metricMAE`, `metricMSE`, `metricRMSE` integrate with existing
  training metrics. Merge per-element error sums and counts across batches;
  RMSE takes the square root only at the end. Generic batch weight is
  intentionally ignored (each element counts once).
- `labelAccuracy`, `balancedAccuracy` compare scalar integer class IDs
  (not logits/probabilities). Balanced accuracy averages recall over
  classes present in truth, including signed/non-contiguous IDs.
- `rocAuc`, `averagePrecision`: binary truth 0/1 and finite real scores.
  AUC uses half credit for equal score pairs; AP uses grouped thresholds
  and step-wise precision-recall area (not trapezoidal area). AUC requires
  both classes; AP requires at least one positive. Undefined scores raise
  ValueError, rather than silently reporting zero.
- `binaryLogLoss`: binary truth and probabilities [0,1], clipped to a
  positive epsilon. Ranking metrics are exact global metrics, not averages
  of mini-batch AUC/AP. No multiclass or sample-weighted extensions here.

## Sparse CSR and Multinomial Naive Bayes

```nim
let counts = zeros([4, 1000])
counts.basePtr[1] = 3
counts.basePtr[1002] = 2
counts.basePtr[2003] = 4
counts.basePtr[3004] = 5
let targets = zeros([4, 1])
targets.basePtr[2] = 1
targets.basePtr[3] = 1
let sparse = toCSR(counts)
let model = fitMultinomialNB(sparse, targets, alpha=1.0)
let probabilities = predictMultinomialProba(model, sparse)
echo model.classes     # column order
echo sparse.storageBytes
let z = csrMatmul(sparse, ones([1000, 3]))  # [4,3]
```

- `csrMatrix(rows,cols,rowOffsets,colIndices,values)` validates, copies
  and owns canonical CSR: zero-based offsets, strictly increasing column
  indices in each row, no duplicates, zero or nonfinite values. Shape,
  row bounds, individual entries and payload storage bytes are read-only
  accessors; raw internal buffers are private. Empty rows/axes are supported.
- `csrFromCOO` sorts row/column and sums duplicates in original order
  in Float64, removing zeros; output beyond Float32 range is rejected.
  COO sorting uses temporary ordinary Nim sequences. `toCSR` scans a
  dense tensor (supports strided views), optional finite nonnegative zero
  tolerance, and never modifies it. `toDense` is explicit. `transposeCSR`
  does not densify.
- CSR payload bytes = 8*(rows+1) + 12*nnz (64-bit offsets and indices,
  Float32 values). Actual footprint includes alignment and object metadata;
  the tensor buffers participate in the existing memory budget. Temporary
  ordinary sequences (e.g. COO construction) do not. No claim of a bound
  on total RSS. Avoid concurrent mutation of dense input during conversion.
- `csrMatmul` takes a dense matrix or vector on the right, accumulates
  in ordered FP64, and partitions output rows with the existing thread
  pool. Multiple RHS columns reuse each sparse entry with a per-worker FP64
  row workspace. Implicit zeros do not evaluate products; for numerical
  equivalence with dense multiplication use finite RHS values. Large
  Float32 results can overflow like existing dense operations. No sparse
  gradient or sparse-sparse multiplication is implemented.
- `fitMultinomialNB` works directly on CSR nonnegative features and
  scalar class labels. Uses sorted arbitrary integer class IDs, empirical
  priors, strictly positive symmetric additive smoothing alpha and FP64
  log probabilities. Predict class ID or probabilities with numerically
  stable normalization, parallel independent rows for large workloads.
  Empty documents use the class prior. The learned [C,D] model is dense even
  with sparse training data. Dense fit/predict overloads explicitly convert
  to CSR. Gaussian NB remains a distinct existing estimator.
- Keep sparse data sparse when calling the native CSR interface; the
  current pipeline takes dense input. No silent auto sparse conversion of
  general estimators. SVM and gradient boosting are documented separately in
  [supervised learning](SUPERVISED_ENSEMBLES.md).

Run `nimble benchClassicWorkflows` for the CPU benchmark; see
[method and limitations](CPU_PROFILING.md). The workflow test is registered
in portable, SIMD, bounds and sanitizer tasks.

For versioned fitted models and opt-in persistent pipelines, see
[classic persistence](CLASSIC_PERSISTENCE.md). Existing custom callback
pipelines remain closure-only.
