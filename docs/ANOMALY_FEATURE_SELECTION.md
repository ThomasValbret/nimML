# Anomaly detection and train-only feature selection

Public through `import nimml`. Dense finite Float32 features [N,D];
direct Float64 distances/statistics to mitigate cancellation. Anomaly
scores are **larger for more anomalous observations**; they are not
probabilities. No implicit feature scaling or contamination estimation.

## Isolation Forest

```nim
proc flagIsolation(train, calibration, query: Tensor): seq[bool] =
  let m = fitIsolationForest(train, nTrees=100, maxSamples=256, seed=42)
  let threshold = anomalyThreshold(m.isolationScores(calibration), 0.02)
  anomalyFlags(m.isolationScores(query), threshold)
```

The threshold is independent of the model.

Each tree samples without replacement using sparse Fisher-Yates swaps.
A feature is chosen uniformly among nonconstant coordinates of the node,
then a uniformly sampled split is applied. Depth is limited to
ceil(log2(sample size)); leaves use the exact harmonic path correction
c(n) = 2H(n-1) - 2(n-1)/n. Score = 2^(-meanPath/c(sample size)).
All-identical data returns 0.5. At least two training samples are required.
Independent deterministic PCG streams are assigned before dispatch; tree
construction and rows of inference use the existing execution context.

Default limits: at most 1,000,000 worst-case tree nodes and 500,000,000
estimated feature work units for fit; 100,000,000 estimated path steps
for score. These are conservative work/storage guards, not wall-time
or RSS guarantees. Tree training cost O(T·S·D·log S) with S sampled rows;
inference O(T·log S) per row. The persisted state is independent of
training tensor ownership. This implementation uses a different RNG and
exact harmonic correction from sklearn; comparison is by quality and
invariants rather than identical per-tree scores.

## Local Outlier Factor (LOF)

```nim
proc novelty(train, query: Tensor): seq[float64] =
  let m = fitLocalOutlierFactor(train, k=15)
  echo m.lofTrainingScores
  let threshold = anomalyThreshold(m.lofTrainingScores, 0.05)
  # This is an example of a threshold estimated from train scores.
  # Prefer held-out novelty calibration for deployment.
  echo anomalyFlags(m.lofScores(query), threshold)
  m.lofScores(query)
```

Exact Euclidean k-neighbors, excluding a training row itself when computing
training scores. Query scoring searches **all** fitted rows (novelty mode):
querying training data is not equivalent to the self-excluding training
score. Equal distances favor the lower original row index. Neighbor
reachability is max(actual distance, neighbor's k-distance); LRD is
1/(mean reachability + 1e-10), LOF is mean neighbor LRD / local LRD.
The epsilon gives finite scores for duplicates.

A bounded max heap chooses k neighbors; training scans N² pairs using
O(N·k) storage for the neighbor table, plus O(k) scratch per active worker.
The implementation parallelizes neighbor search, then densities, then
scores, with synchronous phase barriers. The model stores a copy of the
input and only the fitted k-distances, densities and training scores.
Default 50 million distance pairs and 64 MiB neighbor table, configurable;
query budget is N_query*N_train pairs. These are not total RSS limits.
Fit time O(N²·(D+log k)), exact query O(N_train·(D+log k)) per row.
There is no ANN index or approximate LOF.

## Feature selection

```nim
proc select(train, y, query: Tensor): Tensor =
  let m = fitRegressionSelector(train, y, k=3)
  echo m.selectedFeatures
  echo m.featureScores
  m.selectFeatures(query)
```

- `fitVarianceSelector(x, threshold=0.0)`: population variance strictly
  above threshold; rejects a fit removing all columns.
- `fitRegressionSelector(x,y,k)`: top k squared Pearson correlations
  (same ranking as univariate linear F with equal degrees of freedom).
- `fitClassificationSelector(x,y,k)`: top k one-way ANOVA eta squared
  (between-class sum of squares / total, same ranking as ANOVA F with
  equal degrees of freedom). Labels are exact integer IDs, not necessarily
  consecutive. Constant columns score zero; constant target or a single
  class gives zero scores. No p-values or multiple-testing correction.
- Scores for every input column are available, even rejected columns.
  Top-k ties select earlier original columns; output is in original order.
  Feature calculations and transforms use the current CPU context.
- Score helpers: `varianceFeatureScores`, `regressionFeatureScores`,
  `classificationFeatureScores`. High scores are not causal evidence;
  the univariate methods can miss interactions and nonlinear effects.

Use selectors **inside** a pipeline so each CV split learns only from its
own training features and targets:

```nim
proc fitted(train, labels: Tensor): FittedPipeline =
  let spec = persistentPipeline(
    [varianceSelectorStep(), classificationSelectorStep(5)],
    persistentTreeEstimator(tkClassify))
  fitPipeline(spec, train, labels)
```

`regressionSelectorStep(k)` serves regression; both work with old closure
pipelines and opt-in persistent pipelines. The enum `PreprocessKind` gains
one new variant, so downstream exhaustive case statements need to handle
`ppFeatureSelect`. Existing persisted pipeline tags remain unchanged.

## Calibration and persistence

`anomalyThreshold(scores, contamination)` computes a linearly interpolated
empirical quantile; `anomalyFlags(scores, threshold)` tests strictly greater.
Ties are not split, calibration fraction is not guaranteed out of sample,
and using held-out scores is recommended. Models can be saved using
`saveClassicModel` and restored using `loadClassicModel` with the explicit
`IsolationForest`, `LocalOutlierFactor`, or `FeatureSelector` type.
Independent wire tags 22–24 are additive; old artifacts are untouched.

The direct test runs in all four existing CI tasks. The offline scientific
campaign adds four frozen cases with sklearn LOF training/novelty scores,
independently fitted sklearn Isolation Forest classification AUC on
clear anomalies, and NumPy/sklearn variance and effect sizes.
Exact deterministic score comparison across 1 and 4 threads is included.
The corpus is finite: it does not establish accuracy on unseen real data.

For nonlinear relevance and greedy pairwise redundancy reduction (MI/mRMR),
see [information-theoretic feature selection](MULTIVARIATE_SELECTION.md).
