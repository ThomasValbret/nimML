# Information-theoretic feature selection

`import nimml` exposes two supervised selectors for dense finite Float32
features [N,D] with scalar targets [N] or [N,1]. These are feature filters,
not learned projections: fitted selection always returns the original columns
in their original ascending order.

## Mutual information (MI)

```nim
import nimml

let m = fitMutualInformationSelector(train, labels, k=5,
                                    target=miClassification,
                                    bins=16, binning=miQuantile)
let scores = m.featureScores
let chosen = m.selectedFeatures
let queryFeatures = m.selectFeatures(query)
```

The estimator calculates empirical discrete mutual information in **nats**
from an integer contingency table, with FP64 summation. It can detect
nonlinear dependence even when the Pearson correlation is zero. It is not
the continuous k-nearest-neighbor MI estimator used by some ML packages.

- `miQuantile` (default): sort values and assign tied groups by their
  zero-based midpoint rank, floor(bins * (start + stop) / (2N)). Equal
  values are never split; some bins may be empty. A constant is one level.
- `miUniform`: equal-width intervals from the training min/max, evaluated
  in FP64, upper endpoint assigned to the final bin.
- `miDiscrete`: exact distinct Float32 values, no discretization; reject
  a column with more than `bins` distinct values.
- `miClassification`: target class IDs are arbitrary representable integers,
  factorized into categories, not binned. Limit unique classes with
  `maxClasses` (default 4096, configurable up to 65536).
- `miRegression`: targets are binned using the same mode and bin count as
  the features. With `miDiscrete`, this means treating distinct target
  values as categories, useful only for genuinely low-cardinality targets.

`mutualInformationFeatureScores` returns the per-column relevance without
fitting a selector. MI values are nonnegative; constants score zero. Equal
scores within 1e-12 nats are resolved by ascending index, using groups
anchored to the highest remaining score rather than a nontransitive
tolerance-based sort comparator.

## Maximum relevance, minimum redundancy (mRMR)

```nim
let m = fitMrmrSelector(train, labels, k=5, bins=16,
                        redundancyWeight=1.0)
let compact = m.selectFeatures(query)
```

First select the variable with maximum relevance to the target. At each
subsequent step maximize

    MI(candidate; target) - redundancyWeight * mean MI(candidate; selected)

This is the greedy MID (difference) variant. A weight of zero reproduces
plain MI selection. For very large finite weights the objective is rescaled
to avoid overflow; ties within 1e-12 in the comparison scale use the lowest
column index. For k=1 the selector agrees with MI. Scores in the fitted
object are the fixed **relevance** terms; they are not the step-dependent
mRMR objective or a rank order. Selected indices are stored in original
column order, not greedy selection order.

Binned columns are computed once; redundancy is updated only against
the latest selected column. No D×D matrix is constructed. Approximate
work is O(D N log N) for quantile/exact levels (O(DN) uniform),
O(D(N + B C)) for MI with B bins and C target levels, plus
O(K D (N + B²)) for mRMR. Feature-major bin codes use 2 bytes/entry;
contingency tables and sorting buffers are private to workers. The greedy
steps themselves are sequential, while independent columns and candidate
redundancy updates use the active execution context. Reduction order
within each score is fixed; results are deterministic for the same
inputs and math library.

The default budgets are 500 million estimated operations,
128 MiB estimated scratch/live data, 2–256 bins. Limits are explicit
(`maxWork`, `maxBytes`, `maxClasses`) for direct calls; the model rejects
oversized requests. They are conservative estimates, not a process RSS
cap or a worst-case wall-clock guarantee; the surrounding pipeline can
also own input copies. Budget estimates depend on configured concurrency.

## Pipeline and persistence

```nim
let spec = persistentPipeline(
  [mrmrStep(5, target=miClassification, bins=12)],
  persistentTreeEstimator(tkClassify))
let model = fitPipeline(spec, train, labels)
saveClassicModel(model, "model.nimcml")
let restored = loadClassicModel("model.nimcml", FittedPipeline)
let predictions = restored.predict(query)
```

Use `mutualInformationStep` or `mrmrStep` with ordinary or persistent
pipelines. They fit only on training rows (including cross-validation
folds), and queries select columns without refitting or applying bins.
The default resource limits apply in these steps. Direct fit APIs allow
custom bounds. Existing FeatureSelector tag 24 and payload layout are
unchanged; four new selection kinds append to the existing enum.
Old readers reject new kinds; downstream exhaustive case statements on
FeatureSelectionKind need to handle the added variants. No thresholds,
raw training data, or contingency tables are retained for inference.

## Statistical limitations

Empirical MI is biased upward in finite samples, especially with many bins
or rare categories. Choose bin counts and redundancy weights using held-out
validation, never test labels. All columns use the specified mode; there is
no mixed categorical/continuous per-feature mode, adaptive bias correction,
p-values, or conditional MI estimator. mRMR reduces pairwise redundancy,
but does not guarantee a globally optimal subset, detect pure XOR synergy
when both variables have zero marginal MI, or imply causality. It may
select weak/constant variables when k is larger than the useful subset.
