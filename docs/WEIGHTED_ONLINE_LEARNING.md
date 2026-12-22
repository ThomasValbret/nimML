# Weighted online learning: supervised SGD and mini-batch KMeans

Supervised SGD accepts dense Float32 tensors and canonical CSR matrices.
Mini-batch KMeans accepts dense Float32 tensors and canonical CSR matrices. The existing
`OnlineLinear` and `MiniBatchKMeans` behavior and wire tags 29/30 are unchanged.
The new models keep Float64 parameters and raw observation mass.

## Shared contract

- `X=[N,D]` is finite; labels/targets and sample weights have shape
  `[N]` or `[N,1]`. Every weight is finite and nonnegative.
- Validate **every** input, including zero-weight rows. For classification,
  even zero-weight labels must be integer IDs in the declared vocabulary.
- Positive-weight rows take part in learning. Zero-weight rows do not take
  part in scoring, gradients, assignments, centroid updates or counters.
  An entirely zero-weight batch is a validated no-op, including the update
  counter and learning-rate schedule. A complete fit needs positive mass.
- The sample count is the number of positive-weight observations seen
  (including repeated epochs), the update count is the number of positive
  batches, and mass is the sum of raw weights (Float64, compensated).
- Failed batches leave the previous state unchanged. Input ownership,
  deterministic reductions, parameter limits and work/memory budgets follow
  the existing online API. There is no concurrent mutation of one model.

## Weighted regression and multiclass classification

```nim
import nimml
var reg = newWeightedOnlineRegressor(D, learningRate=0.01, l2=0.001, decay=0.01)
reg.partialFitOnline(X0, y0, weights0)
saveClassicModel(reg, "reg.nimmlclassic")
reg = loadClassicModel("reg.nimmlclassic", WeightedOnlineLinear)
reg.partialFitOnline(X1, y1, weights1)
let predicted = reg.onlinePredict(Xtest)
let mass = reg.onlineMass
let count = reg.onlineSampleCount

var model = newWeightedOnlineClassifier(D, [42, -7, 19], learningRate=0.1)
model.partialFitOnline(X0, labels0, weights0)
let probabilities = model.onlineProbabilities(Xtest)
let order = model.onlineClassOrder # [-7,19,42]
```

Each positive batch executes one simultaneous normalized weighted SGD step.
For half-squared loss (regression), or multiclass cross-entropy, minimize
the weighted mean loss within that batch plus L2 on non-intercept weights:

`gradient = sum_i(w_i * gradient_i) / sum_i(w_i) + L2 * parameters`

The last row is the unpenalized intercept; classifier scores use stable
softmax with sorted, fixed class columns (ties choose the smallest ID).
A fixed vocabulary may include classes absent from a batch or fold; no new
class can be added implicitly. Weight normalization occurs **within each
positive batch**, not globally across batches; raw mass is kept separately.
Scaling all weights by a positive constant preserves the gradient trajectory
up to rounding but scales the mass. Integer-weight row replication in a
single batch has the same mean-gradient objective, not generally the same
training trajectory when batch boundaries differ.

The learning rate is `rate/sqrt(1 + decay*updates)`, using the number of
previous positive updates. Zero-only batches do not consume a learning step.
There is no shuffling, momentum, Adam, class extension, or forgetting.
Scores and gradients are computed only for the compact positive subset; the
full input is validated. Gradient sums are compensated and deterministic
across one/four workers.

`fitWeightedOnlineRegressor` and `fitWeightedOnlineClassifier` implement
ordered mini-batches for multiple epochs, including the final short batch.
Their standalone state is resumable. For weighted train-only preprocessing,
CV/OOF and model selection use:

```nim
let spec = persistentWeightedPipeline(
  [incrementalStandardizeStep(batchSize=256)],
  persistentWeightedOnlineClassifierEstimator(
    [-7,19,42], batchSize=64, epochs=20, probabilities=true))
let pipe = fitWeightedPipeline(spec, X, y, weights)
let prediction = pipe.predict(Xtest)
```

There are also `weightedOnlineRegressorEstimator`,
`persistentWeightedOnlineRegressorEstimator` and
`weightedOnlineClassifierEstimator`. The fitted pipeline is for inference;
resume training via the standalone model with matching preprocessing.

## Weighted mini-batch KMeans

```nim
var clusters = newWeightedMiniBatchKMeans(initialCenters)
clusters.partialFitMiniBatchKMeans(X0, weights0)
var recovered = decodeClassicModel(encodeClassicModel(clusters),
                                   WeightedMiniBatchKMeans)
recovered.partialFitMiniBatchKMeans(X1, weights1)
let centers = recovered.miniBatchCenters
let assignment = recovered.predictMiniBatchKMeans(Xtest)
let masses = recovered.miniBatchMasses
let counts = recovered.miniBatchCounts
let inertia = recovered.miniBatchInertia(Xtest, testWeights)
```

Assignments are frozen during each batch, based on plain squared Euclidean
distance to the previous centers (first cluster wins a tie). Weight changes
the new centroid, not the geometric assignment. For each cluster, maintain
compensated raw sums of weights and weighted features in original row order:

`center_j = cumulative sum(w_i * x_i) / cumulative sum(w_i)`

Initial centers have zero mass, not a pseudo-count. Empty or unassigned
clusters retain their centers. No automatic reassignment, decay or global
convergence guarantee: past assignments are not recomputed. Cumulative
centroids are not Lloyd KMeans, although the assignment kernel is similar.
Weighted inertia is the raw sum of weight times squared distance
on the supplied evaluation matrix; an all-zero evaluation mass returns zero
after validation. Prediction accepts empty query batches. All-zero training
batches are validated no-ops.

`fitWeightedMiniBatchKMeans(X,weights,k,batchSize,epochs,seed)` initializes
from distinct positive-weight row indices sampled proportionally to their
remaining raw weight, without replacement, using a local deterministic RNG.
This is weighted random initialization, **not weighted KMeans++**. Duplicate
feature values are allowed. k cannot exceed positive rows; supply explicit
centers when initialization matters.

## Sparse supervised updates

Pass a canonical `CsrMatrix` directly to `fitWeightedOnlineRegressor`,
`fitWeightedOnlineClassifier`, `partialFitOnline`, `onlinePredict` or
`onlineProbabilities` (classification only). Targets and weights stay dense.
The same model can alternate between dense and CSR batches before and
after serialization. Both paths use tag 44. For example, given CSR batches
`x1` and `x2` with the same width and a CSR query matrix `q`,

```nim
var model = newWeightedOnlineClassifier(x1.cols, [-3, 1, 7])
model.partialFitOnline(x1, y1, w1)
let saved = encodeClassicModel(model)
var restored = decodeClassicModel(saved, WeightedOnlineLinear)
restored.partialFitOnline(x2, y2, w2)
let probabilities = restored.onlineProbabilities(q)
```

Rows with no stored entries still contribute to the intercept when their
weight is positive. Each nonempty update applies L2 to every feature
coefficient, including absent columns. CSR traversal follows stored column
order for scores and input row order for compensated gradients. A batch
with Z stored entries costs O((Z + N + D) C) work and O(N C + D C)
scratch. Parameters and gradients remain dense. No N-by-D copy is built.
The work limit for a full fit includes the parameter sweep for each batch
and epoch. The memory limit applies to batch scratch. These overloads
are for direct estimators and leave sparse pipeline specifications unchanged.

## Sparse weighted mini-batch KMeans (lot 34)

The overloads of `partialFitMiniBatchKMeans`, `fitWeightedMiniBatchKMeans`,
`predictMiniBatchKMeans` and `miniBatchInertia` accept canonical CSR features.
Initial centers are still dense, and the same tag 45 stores both paths.
Seeded weighted initialization canonicalizes signed zero to positive zero,
which CSR requires. Explicit initial centers remain unchanged.
A model can alternate dense and CSR batches and resume either from a checkpoint.

Assignments are frozen for each batch; ties retain the lowest center index.
Distances use direct coordinate differences in the same order for dense and CSR
rather than the cancellation-prone norm identity. Implicit zeros count in the
distance and the raw mass, but not in the numerator of the compensated mean.
All-zero query rows reuse their assignment within a frozen batch.
The sparse updates visit stored entries in input order and refresh affected
dense centers; validation and publication remain transactional.

No N-by-D feature copy is materialized. Sparse training scratch is O(N+KD),
with conservative work accounting O(NKD+Z+KD) for a batch of N rows, D
features, K centers and Z stored entries. Distances still have a worst-case
dense-coordinate sweep; sparse assignments use independent rows through the execution-context pool;
weighted accumulation remains serial. This is a memory-saving path, not a measured
sparse-complexity or throughput improvement. The dense weighted path uses
the same arithmetic primitives for checkpoint parity; legacy unweighted
KMeans is unchanged. Exact tie/rounding behavior is qualified on the same
platform is a test target, not a result established before qualification or a
promise between compiler/ISA combinations.

```nim
var model = newWeightedMiniBatchKMeans(initialCenters)
model.partialFitMiniBatchKMeans(xCsr, weights)
let saved = encodeClassicModel(model)
var restored = decodeClassicModel(saved, WeightedMiniBatchKMeans)
restored.partialFitMiniBatchKMeans(nextCsr, nextWeights)
let labels = restored.predictMiniBatchKMeans(queryCsr)
```

## Persistence, resource limits and evidence

Wire tags 44 (WeightedOnlineLinear) and 45 (WeightedMiniBatchKMeans) contain
all continuation state: hyperparameters, vocabulary, weights, counters,
and mass plus compensation; cluster centers, counts, mass and weighted
feature sums plus compensation. Older readers reject new tags. Checksum,
shape, finite values, mass/count and centroid consistency are checked.
Models retain no prior observations and do not serialize executable code,
RNG state or a pipeline training process.

For a dense batch of N rows, D features and C output columns, supervised update
work is O(NDC), auxiliary state O(ND + NC + DC) including the compact
positive subset. Cluster work is O(NKD), auxiliary O(ND + N + KD)
including compact data; the model has three FP64 K-by-D arrays (centers and
compensated sums), not the training history. Assignments are parallel by row
and dense centroid reductions per independent cluster feature. Work is bounded
before large temporary allocations. Exact continuation and one-/four-worker
reproducibility are tested on one platform; cross-architecture bit-exactness
and multicore speedup are not claimed. Supervised tasks cover scalar regression and fixed-vocabulary softmax
classification. Fitted preprocessing pipelines cannot be updated online.

Scientific reference corpus: independently computed weighted mean gradients
and historical-assignment weighted means with NumPy/math.fsum, and sklearn
MiniBatchKMeans comparisons where semantics align; every batch snapshot is
checked across release, bounds and sanitize profiles.
