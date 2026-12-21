# Incremental standardization and Naive Bayes

NimML provides bounded, resumable statistical estimators in addition to the
existing batch models. All names below are exported by `import nimml`.
The original standardizer and Naive Bayes APIs and wire formats are unchanged.

```nim
import nimml

proc trainBatches(a,b,ya,yb,query:Tensor):Tensor =
  var m = newIncrementalGaussianNB(a.shape[1], [-7, 3, 18],
                                   smoothing=0.01)
  m.partialFitGaussianNB(a,ya)
  saveClassicModel(m,"checkpoint.nml")
  m = loadClassicModel("checkpoint.nml",IncrementalGaussianNB)
  m.partialFitGaussianNB(b,yb)
  result = m.predictIncrementalGaussianProba(query)
```

- `newIncrementalStandardizer(width)`, `partialFitStandardizer`,
  `mergeStandardizers`, `fitIncrementalStandardizer`, and
  `incrementalStandardize`: per-feature population mean and variance.
  The scale is sqrt(variance), replaced with 1 when below `minScale`
  (default 1e-7). Accessors expose FP64 mean, variance and scale.
- `newIncrementalGaussianNB(width, classes)`, `partialFitGaussianNB`,
  `mergeGaussianNB`, `fitIncrementalGaussianNB`,
  `predictIncrementalGaussianNB` and `predictIncrementalGaussianProba`:
  class-wise FP64 mean and population variance. Prediction adds the
  absolute positive `smoothing` (default 1e-9) to the variance.
  This is neither the existing batch model's sample variance nor sklearn's
  global-data-relative variance smoothing.
- `newIncrementalMultinomialNB(width, classes)`,
  `partialFitMultinomialNB`, `mergeMultinomialNB`,
  `fitIncrementalMultinomialNB`, `predictIncrementalMultinomialNB`,
  `predictIncrementalMultinomialProba`: FP64 class counts and feature
  sums, empirical class priors and additive positive `alpha` (default 1).
  Accepts nonnegative dense or CSR features, including fractional values and
  all-zero rows; no densification of sparse training/query data.

All models expose `incrementalWidth` and `incrementalSampleCount`.
For classifiers, `incrementalClasses` (sorted), `incrementalCounts`,
`incrementalGaussianMeans/Variances`, or `incrementalFeatureCounts`
expose independent copies of sufficient statistics. Training labels are
finite integral Float32 values and must belong to the fixed vocabulary.
One-shot fits infer classes if none are supplied; callers may supply
`classes = @[-7,3,18]` explicitly. An unobserved class has zero prior
and posterior, even with smoothing. Ties choose the first sorted observed
class. Transform/prediction before any observation is an error.

## Partitioned training and persistence

For disjoint batches or partitions, update independent models with the same
width, vocabulary and hyperparameters, then merge into one model. Merging
overlapping partitions counts the shared observations twice. FP64 anchored
Welford moments and Chan combination reduce cancellation; preserving input row
order across batches gives the same state, but different merge trees may
have small roundoff differences. No old observations are retained. The model
is not synchronized for simultaneous writes by multiple callers; use separate
states and merge after their workers join. Dense reductions parallelize
independent features/groups; scoring and transformation parallelize query
rows via the execution context. CSR accumulation is serial, while sparse
scoring parallelizes independent rows.

Standalone states may be checkpointed before or after fitting and resumed
using the typed classic codec (tags 32–34). Updates validate finite inputs,
shape, label vocabulary, and configured `maxWork` / `maxBytes` before
committing; failed updates leave the original state unchanged. Limits
(default 500M work units, 128 MiB accounted working storage) are per
operation estimates, not process RSS or a bound on external tensors.
There are at most 1M feature-group pairs, 4096 groups, and counts must fit
both host int and exact FP64 integer range. Results returned to Tensor
callers remain Float32. Extreme Gaussian score arithmetic that cannot
produce finite normalized posteriors is rejected rather than silently
returning an arbitrary class. The original types have no sample weights; use the additive [weighted
incremental states](WEIGHTED_INCREMENTAL.md) for that. Neither type supports
decay, missing-value imputation, or automatic class-vocabulary expansion.

## Pipelines

```nim
let spec = persistentPipeline(
  [incrementalStandardizeStep(batchSize=128)],
  persistentIncrementalGaussianNBEstimator(batchSize=128,
    probabilities=true, classes = @[-7,3,18]))
```

Ordinary estimator factories are also available without the `persistent`
prefix. The fitted pipeline performs training-only preprocessing and
persistable inference, not streaming pipeline updates; use standalone
states for `partialFit`. Pipeline fitting still receives a full dense
Tensor. Do not standardize multinomial features into negative values; use
the multinomial estimator directly or a nonnegative-compatible pipeline.
