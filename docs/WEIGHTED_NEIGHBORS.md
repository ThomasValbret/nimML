# Sample-weighted nearest neighbors and centroid clustering

The dense weighted APIs are additive. Existing KNN/KMeans APIs, Float32
behavior and serialized model tags 3 and 4 are unchanged. Public input tensors
remain Float32; weighted distances and aggregates are evaluated in Float64.

## Common sample-weight contract

- `X` is a finite matrix `[N,D]`, with nonempty training rows and features.
- `sampleWeight` is a finite nonnegative vector `[N]` or column `[N,1]`,
  with strictly positive total mass. Zero-weight rows are validated but
  excluded from fitting, including from initialization and neighborhood selection.
- `k` counts **positive-weight rows**, not weight units; it must be in
  `1..positiveRows`. Scaling every weight by a common positive factor
  preserves predictions up to floating-point rounding; raw cluster masses
  and inertia scale by that factor. Inputs are owned by fitted models.
- Row/center ties use the original order; class vote ties choose the smallest
  class ID. Fitted class IDs are sorted and omit zero-mass classes.

## Classification and scalar regression

```nim
import nimml
let classifier = fitWeightedKNN(x, y, weights, k=5)
let labels = classifier.predictWeightedKNN(query)
let probabilities = classifier.predictWeightedKNNProba(query)
let columns = classifier.weightedKNNClasses

let regressor = fitWeightedKNN(x, target, weights, k=5, classify=false)
let predicted = regressor.predictWeightedKNN(query)
```

Classification validates integer scalar labels (including zero-weight rows).
Regression validates finite scalar targets. In both cases the neighbors are
selected by plain squared Euclidean distance among positive-weight rows.
Weight affects votes or the weighted mean, **not** distance or neighbor order.
Integer weights do not duplicate neighbors. Probability columns are local
vote-mass fractions, not calibrated posterior probabilities. Scalar predictions
have shape `[Nq,1]`. Probability shape is `[Nq,C]`; a single fitted class is
allowed. Empty query batches are supported.

Direct Float64 squared differences avoid the cancellation and Float32 overflow
of the quadratic norm identity. A bounded top-k heap uses O(k) temporary
memory per worker (in addition to the output, fitted data and query);
time is O(Nq * N * (D + log k)). Rows run independently on the active
execution context. Model getters return values, not mutable model storage.
Legacy unweighted KNN and weighted unit-mass KNN agree mathematically away
from numerical ambiguities, but bit-identical legacy results are not promised.

## Unsupervised clustering

```nim
let model = fitWeightedKMeans(x, weights, k=3, iters=100, rng=newRng(42))
let clusterIds = model.predictWeightedKMeans(query)
let centers = model.weightedKMeansCenters # owned TensorOf[float64]
let rawMasses = model.weightedKMeansMasses
let inertia = model.weightedKMeansInertia # raw Float64 sum(w * squared_distance)
let converged = model.weightedKMeansConverged
let updates = model.weightedKMeansIterations
```

Weighted k-means++ samples the first positive row with probability proportional
to its weight and subsequent distinct rows proportional to weight times the
nearest squared distance. If remaining distances are all zero, choose the
first unselected positive row. A supplied finite Float32
`initialCenters=[k,D]` overrides random initialization, and is copied.
Lloyd centroids use weighted, compensated Float64 sums; assignments and
centroid features are parallelized, with a fixed row reduction order. Empty
clusters retain their previous center: they are not artificially filled by
zero-weight rows. Duplicate observations or initials can lead to fewer than
k nonempty clusters. One initialization per fit; this is not a global optimum
guarantee. `iters` is a cap on center updates; convergence indicates stable
assignments after the final update. The final assignment, masses and inertia
are recomputed against the returned centers, even when the cap is reached.
Memory O(ND + N + kD) including owned compact training data (not O(Nk));
work O(NkD) per Lloyd assignment. No mini-batch or sparse variant in this lot.

## Pipelines and persistence

```nim
let spec = persistentWeightedPipeline(
  [incrementalStandardizeStep(batchSize=256)],
  persistentWeightedKNNEstimator(5, probabilities=true, classOrder= @[-4,7]))
let pipeline = fitWeightedPipeline(spec, x, y, weights)
let recovered = decodeClassicModel(encodeClassicModel(pipeline), FittedPipeline)
```

`weightedKNNEstimator` also provides a nonpersistent factory. Probability
factories require explicit sorted class order with at least two classes
and reject folds missing an expected positive-mass class; label and regression
factories can omit class order. Use `classify=false` for scalar regression.
Weighted KNN supports existing weighted CV/grid/random/nested evaluation
through the weighted pipeline contract. KMeans is a standalone unsupervised
estimator, not a supervised pipeline or cross-validation score.

`encodeClassicModel`, `decodeClassicModel`, `saveClassicModel` and
`loadClassicModel` support both new types, with additive wire tags 42 and 43.
Artifacts store data and diagnostics, not executable closures or RNG state.
KNN stores compact positive-mass data, raw weights, k and task type;
KMeans stores final FP64 centers, cluster masses, objective and diagnostics
(not the training rows). Both are inference artifacts, not incremental
training checkpoints.

## Validation

`tests/test_weighted_neighbors.nim` covers ties, exact class columns,
zero-row exclusion and validation, mixed-sign cancellation, large offsets,
extreme values, capped Lloyd objective, empty clusters, ownership,
malformed payloads, weighted pipeline integration and deterministic
one-/four-worker execution. The offline independent campaign uses frozen
NumPy/math.fsum full-sort nearest-neighbor and Lloyd references, with
scikit-learn unit-weight KNN and nondegenerate weighted Lloyd cross-checks.

```sh
bash tools/run_independent_oracles.sh release weighted_neighbors
bash tools/run_independent_oracles.sh bounds weighted_neighbors
bash tools/run_independent_oracles.sh sanitize weighted_neighbors
```
