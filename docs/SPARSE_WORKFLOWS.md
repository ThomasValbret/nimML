# Sparse classical workflows (CSR)

NimML's canonical CSR type stores sorted unique nonzero finite Float32
entries, Int64 row offsets and column indices. This lot extends the existing
CSR linear estimators into **end-to-end sparse preprocessing, training,
inference, evaluation and model selection**. It does not change the
existing dense pipeline, its tags or import/API signatures.

## Example

```nim
import nimml

# X is CsrMatrix, e.g. csrFromCOO(rows, cols, entries).
# y and weights are scalar Tensor rows; query is CsrMatrix.
let spec = sparsePipeline(
  [sparseStandardizeStep(), sparseLassoSelectorStep(alpha=0.01)],
  sparseElasticNetEstimator(alpha=0.05, l1Ratio=0.5))

let cv = crossValidateSparsePipeline(spec, X, y, 5,
  weightedMeanAbsoluteError, sampleWeight=weights, seed=42)
echo cv.foldScores, cv.foldWeights, cv.massWeightedMean
let fitted = fitSparsePipeline(spec, X, y, weights)
let prediction = fitted.predict(query)
let restored = decodeClassicModel(encodeClassicModel(fitted), FittedSparsePipeline)
```

For unweighted training omit `sampleWeight`. The same weighted score
callbacks can be used: held-out scores get unit mass. The explicit split API
also accepts an ordinary `ScoreFn` callback. For weighted fitting use
Elastic Net/Lasso, regularized logistic, batch multinomial NB or linear SVM; a custom factory explicitly
receives a possibly nil weight tensor. Incremental multinomial NB accepts explicit weights via the separate resumable weighted state.
See [weighted NB and SVM](WEIGHTED_NB_SVM.md) for raw weight and cost semantics.

## CSR operations and preprocessing

| API | Semantics |
| --- | --- |
| `gatherCsrRows` | Row copies in requested order, repetitions allowed; O(rows selected + selected nnz), no feature-width array |
| `selectCsrColumns` | Sorted unique source column IDs, compact ascending reindexing; O(nnz log selected width), no feature-width lookup |
| `divideCsrColumns` | Positive finite Float64 divisor per feature, canonical Float32 output; overflow raises, underflow zeros omitted |
| `normalizeCsrRows` / `sparseNormalizeStep` | L1, L2, or max norm per row; empty rows unchanged; FP64 reduction |
| `fitSparseStandardize` / `sparseStandardizeStep` | **No centering**: divide by population standard deviation, including implicit zero entries; scales below minScale become 1 |
| `fitSparseMaxAbs` / `sparseMaxAbsStep` | Divide by maximum absolute positive-mass observation per feature; all-zero scale becomes 1 |
| `fitSparseVarianceSelector` / `sparseVarianceStep` | Strict variance threshold, optional cap, ties by lower original column |
| `fitSparseElasticNetSelector`, `fitSparseLogisticSelector` / corresponding steps | Select coefficients strictly above absolute threshold, cap by score then original column; no features remaining raises |

For standardization and variance, two-pass anchored Float64 moments and
a tree of nonnegative weight ranges avoid cancellation of tiny implicit
zero mass. The column-statistics implementations transpose CSR and use
O(N + D + nnz) scratch, with explicit estimated work/byte caps (not process
RSS). MaxAbs ignores rows whose weight is zero. Row normalization is
distribution independent, and its per-row reductions use the existing
execution-context thread budget. Column statistics parallelize independent
columns; training and inference reuse the CSR-native estimator kernels.

Mean centering, additive min-max offsets, PCA/kernel PCA and other transforms
that would change implicit zeros are **not silently provided**. Sparse
standardization is specifically the equivalent of `with_mean=false`, not
the dense centered transformation. Explicit nonzero scale values can
underflow to zero on output; those are dropped to preserve canonical CSR.
No intermediate training or prediction feature matrix is converted to dense.
Coefficients, statistics, targets, weights and predictions may be dense;
the algorithm is not O(nnz) memory when the model itself is wide.

## Estimators and persistence

- `sparseElasticNetEstimator` / `sparseLassoEstimator`: weighted or unweighted.
- `sparseRegularizedLogisticEstimator`: weighted or unweighted, binary or
  multinomial. Probability output requires explicit sorted `classOrder`;
  actual fitted labels must match that order in each fold.
- `sparseMultinomialNBEstimator`, `sparseIncrementalMultinomialNBEstimator`:
  nonnegative features; both batch and incremental support weighted/unweighted fitting; explicit sorted class order for
  probabilities. Both weighted and unweighted incremental NB support explicitly
  declared unseen classes as in the standalone API (weighted since lot 36).
  Positive-mass classes outside the declared vocabulary are still rejected.
  The non-incremental batch NB contract is unchanged.
- `sparseLinearSVMEstimator`: weighted or unweighted labels, same standalone solver; weighted fit rejects nonconvergence.
- `sparseCustomEstimator`: closure accepts immutable CSR, owned target and
  weight tensors, RNG; returns a CSR inference closure. Custom closures
  cannot be serialized.

Built-ins persist their fitted parameters, transform state and mode using
additive wire IDs 36 (scale), 37 (selector), 38 (sparse pipeline).
No CSR training matrix or sample weights are persisted. New readers accept
old models; old readers reject new wire types. Exhaustive external
`ClassicModelTag` cases may need new branches.

## Validation and search

`evaluateSparsePipelineSplits` accepts explicit disjoint held-out folds,
including partial coverage; `crossValidateSparsePipeline` generates k-fold,
stratified or grouped partitions; `crossValidateSparseTimeSeriesPipeline`
uses ordered folds with a gap and optional rolling train window.
`sparseOutOfFoldPredict` returns original row indices, fold IDs, aligned
predictions, truth and weight (unit weight for unweighted fit).

`gridSparsePipelineCandidates` and `randomSparsePipelineCandidates` reuse
existing parameter axes. `gridSearchSparsePipelines` and
`randomSearchSparsePipelines` evaluate candidates on shared folds,
same seed and independent model state. `nestedSearchSparsePipelines`
uses copies of the outer training truth/weights and local indices for
the inner split callback, then refits on outer training rows only.
All explicit weights must be finite, nonnegative, with positive
train/test mass in every fold. Callers must compute data-dependent
weights without leakage. Scores are aggregated as the dense weighted
workflow: by fold, row count or held-out mass. For nonlinear scores,
mass-weighted fold averaging is not generally a pooled OOF score.

CSR input matrices are immutable through their public API. Fitted stages
receive only training CSR row gathers and transform held-out data only
after fitting. Callback code is not sandboxed and must not consult
external held-out rows or mutate global model state. Dense output
predictions are intentional. Multi-output regression is not implemented.

## Tests

`tests/test_sparse_workflows.nim` runs in portable, AVX2, bounds and
ASan/UBSan suites. The offline scientific oracle category
`sparse_workflows` checks weighted CSR statistics, sklearn
with-mean=false scaling, normalization, selection, weighted regression/CV,
binary and multiclass logistic, and both Multinomial NB factories.
Independent fixtures record exact library versions. The direct suite tests
extreme mass, zero-row/column semantics, overflow/underflow, giant logical
CSR shapes with tiny nnz, codec hostile input, train-only nested selection,
and bitwise multicore normalization and scale state.
