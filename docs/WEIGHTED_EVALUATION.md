# Weighted classical evaluation and model selection

The standalone penalized estimators support row weights on dense and CSR
matrices. The weighted workflow APIs carry those same weights through
training, preprocessing, held-out scoring and model selection. Existing
unweighted APIs, class IDs, model tags and persistence formats are unchanged.

## Usage

```nim
import nimml

# X: [N,D] dense Tensor; y: [N] or [N,1]; weights: [N] or [N,1].
let spec = persistentWeightedPipeline(
  [standardizeStep(), lassoSelectorStep(alpha=0.01)],
  persistentWeightedElasticNetEstimator(alpha=0.05, l1Ratio=0.5))
let cv = crossValidateWeightedPipeline(spec, X, y, weights, k=5,
  score=weightedMeanAbsoluteError, seed=42)
echo cv.foldScores, cv.foldWeights, cv.mean, cv.massWeightedMean
let fitted = fitWeightedPipeline(spec, X, y, weights)
let prediction = fitted.predict(query)
let restored = decodeClassicModel(encodeClassicModel(fitted), FittedPipeline)
```

For classification use `weightedRegularizedLogisticEstimator` or
`persistentWeightedRegularizedLogisticEstimator`. For probability output,
explicit `classOrder` in sorted class-ID order is mandatory; every
training fold must fit exactly that vocabulary, with positive mass in every
observed class. Metrics accept arbitrary explicit class-column order and
resolve score ties by first column.

## Weight contract

Weights are Float32 tensors of shape [N] or [N,1], finite and nonnegative.
Their total mass must be positive, including separately in every training
and held-out fold. All observations, including zero-weight rows, must be
valid. Zero mass contributes no statistical weight, but reliability-bin
row counts include those observations. No automatic class reweighting,
resampling, imputation or hidden normalization of the caller's tensor is
performed. If weights are learned from data (e.g. inverse class frequency),
derive them with training-only information. The API accepts already
specified per-observation weights; it does not estimate them from each fold.

Weighted standardization uses Float64, training-only population moments
with an anchored mean. Min-max uses extrema over positive-weight rows.
Random projection and random Fourier features depend only on width and
explicit parameters/seed, not the sample distribution. Embedded Elastic
Net/Lasso regression and regularized logistic feature selectors propagate
weights. Incremental standardization also supports raw weights via the
[weighted incremental state](WEIGHTED_INCREMENTAL.md). Unsupported preprocessing
(PCA, kernel PCA, Nyström, other selectors) is rejected explicitly instead of
silently ignoring weights. These original pipelines use dense feature matrices; individual
weighted linear estimators still accept CSR. For the additive CSR-native
workflow API, see [sparse workflows](SPARSE_WORKFLOWS.md). Existing fitted pipeline and
preprocessing codecs are reused, with additive tags for weighted incremental
statistics; individual training weights are never serialized.

## Metrics

| API | Semantics |
| --- | --- |
| `weightedMeanAbsoluteError`, `weightedMeanSquaredError`, `weightedRootMeanSquaredError` | normalized by total mass |
| `weightedLabelAccuracy`, `weightedBalancedAccuracy` | weighted hits; balanced average recall over positive-support labels |
| `weightedClassificationReport` | Float64 raw confusion mass; per-class precision, recall and F1, macro over explicit labels, micro and support-weighted averages |
| `weightedBinaryLogLoss` | probability and 0/1 labels, explicit clipping |
| `weightedMulticlassProbabilityReport` | accuracy, NLL, multiclass Brier (sum over classes); explicit column order and probability sum check |
| `weightedMulticlassLogitNll`, `weightedTopKAccuracy` | stable log-sum-exp, first-column tie rule |
| `weightedBinaryRanking`, `weightedRocAuc`, `weightedAveragePrecision` | grouped equal scores, half-credit ROC ties and stepwise AP; no positive/negative mass means undefined ROC, no positive mass means undefined AP |
| `weightedMulticlassRanking` | one-vs-rest macro and support-weighted averages of defined classes, optional micro (row weight repeated per class), explicit scratch-entry budget |
| `weightedBinaryReliability`, `weightedMulticlassReliability` | uniform bins, mass-weighted expected and maximum calibration errors; multiclass uses winning confidence |

The direct confusion and ranking reports expose definition flags rather than
silently redefining absent class metrics. The scalar ROC/AP convenience
functions raise on undefined input. Classification macro includes explicitly
listed absent labels with zero undefined scores; ranking macro excludes
undefined classes. The confusion matrix and ranking scratch bounds are
configurable. Weights and sums are processed in Float64. The probability
metrics require finite [0,1] inputs and the multiclass metrics require
proper class mapping.

## Splits and search

- `crossValidateWeightedPipeline`: full-partition explicit folds, k-fold,
  stratified or grouped by IDs. Splits are based on rows, not mass.
- `evaluateWeightedPipelineSplits`: disjoint held-out rows, partial
  coverage allowed. `crossValidateWeightedTimeSeriesPipeline` uses the
  existing ordered split builder with test-size, gap and rolling train limits.
- `weightedOutOfFoldPredict`: returns predictions, truth, sampleWeight,
  original row indices and fold IDs, sorted by original row; omitted
  rows are not filled with artificial predictions.
- `gridSearchWeightedPipelines` and `randomSearchWeightedPipelines` use the
  existing candidate/parameter grid types; optionally refit the winner on
  all rows. `nestedSearchWeightedPipelines` selects on inner splits of each
  outer training partition and never passes outer-held data to those fits.
  Its inner split callback receives independent copies of outer-training
  truth, weights and original row indices. Return local fold indices.

Each fold fits from fresh train-row copies, applies the fitted transforms to
held-out features, and passes held-out weights only to its score callback.
Custom factories and callbacks remain responsible for their internal
behavior and must not consult external held-out data or global mutable model
state. Unsupported weighted estimators must be implemented explicitly via a
`WeightedEstimatorFactory` or `PersistentWeightedEstimatorFactory`; a legacy
factory cannot be silently used in a weighted pipeline.

Search defaults to `wsaMeanByMass` (held-out fold mass weighted average).
`wsaMeanFold` treats folds equally; `wsaMeanByRows` uses test row counts.
The standard deviation is the population standard deviation of fold scores
without fold weighting. A mass-weighted average of nonlinear scores (ROC,
F1, RMSE, etc.) is not the pooled OOF metric; compute the desired pooled
metric explicitly using `weightedOutOfFoldPredict`.

## Qualification

Run `nimble test` and the independent offline scientific corpus:

```bash
bash tools/run_independent_oracles.sh release all
bash tools/run_independent_oracles.sh bounds all
bash tools/run_independent_oracles.sh sanitize all
```

Category `weighted_evaluation` adds independent sklearn/NumPy cases for
fractional and extreme weights, score ties, zero-mass classes, explicit
class order, reliability, weighted feature standardization, Elastic Net
pipeline inference/codec and fold scoring including large offsets. Tests
also check invalid weights, unsupported steps, isolation of nested fits,
out-of-fold row alignment and mass aggregation. No Python dependencies
are needed at runtime.

For weighted CART, random forests and first-order gradient boosting, see [weighted ensembles](WEIGHTED_ENSEMBLES.md). For weighted batch Naive Bayes and SVM see [weighted NB and SVM](WEIGHTED_NB_SVM.md).
