# Weighted incremental sufficient statistics

Three additive resumable types extend the classic ML statistics module.
The original unweighted types, constructors, signatures and wire tags stay
available. No row or individual sample weight is stored in the model.

```nim
import nimml

var model = newWeightedIncrementalGaussianNB(4, [-3, 7], smoothing=0.01)
model.partialFitGaussianNB(batchX, batchY, batchWeights)
saveClassicModel(model, "weighted-statistics.nml")
model = loadClassicModel("weighted-statistics.nml", WeightedIncrementalGaussianNB)
model.partialFitGaussianNB(nextX, nextY, nextWeights)
echo model.incrementalClassMasses, model.predictIncrementalGaussianProba(query)
```

| State | Input | Incremental fit / merge |
|---|---|---|
| WeightedIncrementalStandardizer | dense | partialFitStandardizer / mergeStandardizers |
| WeightedIncrementalGaussianNB | dense | partialFitGaussianNB / mergeGaussianNB |
| WeightedIncrementalMultinomialNB | dense or native CSR | partialFitMultinomialNB / mergeMultinomialNB |

One-shot constructors are `fitWeightedIncrementalStandardizer`,
`fitWeightedIncrementalGaussianNB`, and `fitWeightedIncrementalMultinomialNB`.
The dense versions accept `batchSize` (default 256). Constructors for empty
states begin with `newWeightedIncremental...`. Existing incremental
prediction, transform and accessor names are overloaded for the new types.

## Semantics

Weights are finite, nonnegative Float32 [N] or [N,1]. One-shot fits require
positive total weight; a partial-fit batch of all zero weights is a validated
no-op, including before any positive sample. Zero-weight rows do not affect
statistics, count, or class discovery, but all their feature and label values
are validated. A zero-weight integral label need not belong to the fixed
vocabulary. Positive-mass labels must belong to it. One-shot classifier
fits infer sorted classes from positive mass unless supplied explicitly.
Declared unseen classes remain in the output with exactly zero posterior.
Unfitted transform/prediction is an error.

`incrementalSampleCount` and `incrementalCounts` count **positive-weight rows**,
not the sum of weights; `incrementalMass` and `incrementalClassMasses` expose
raw FP64 total and per-class mass. Integer weights replicate the statistical
objective but do not replicate the row count. The class priors are mass
fractions, not row-count fractions.

Weighted mean is sum(w*x)/sum(w); population variance is
sum(w*(x-mean)^2)/sum(w). The standardizer uses sqrt(variance) with the
configured minimum-scale rule. Gaussian NB adds its absolute smoothing
to the population variance (unlike historical batch Gaussian NB's sample
variance on the unweighted path). Weight scaling leaves these statistics
invariant up to floating-point rounding. Multinomial NB retains raw
sum(w*x) and absolute alpha: multiplying all weights changes smoothing.
Fractional nonnegative count inputs and all-zero feature rows are valid.

## Streaming and numerical behavior

The weighted moments maintain separate FP64 anchors, offsets and M2
values with a cross-mass term delta^2 * min(massA,massB) *
(max(massA,massB)/(massA+massB)). When the incoming mass dominates, the
anchor switches to the right state rather than relying on subtraction of
nearly equal means. This keeps small but nonzero variance even with extreme
weight disparity. The same formula is used for individual rows and shards.
Batches retain row order; merge trees can differ at FP64 rounding scale.
No automatic decay, unlearning, arbitrary concurrent writes, class
expansion or missing-value imputation. Caller must ensure partitions are
disjoint (overlap is counted twice). Dense accumulations are parallel by
independent features; CSR multinomial accumulates serially without
densification, and inference parallelizes query rows.

States are bounded by the existing count, parameter and group limits and
the estimated per-operation work and working-storage budgets. Failed
updates (including malformed labels/features/weights, incompatible merge,
or exceeded budget) leave the previous state unchanged. Limits are not
a bound on process RSS. Persisted tags 39–41 contain positive row counts
and raw masses; type checks, checksum, finite-value and shape validation
apply, including for unfitted checkpoints. Old readers reject the new
tags rather than misinterpreting them; legacy tags 32–34 are unchanged.

## Pipelines

```nim
let spec = persistentWeightedPipeline(
    [incrementalStandardizeStep(batchSize=128)],
    persistentWeightedIncrementalGaussianNBEstimator(
        batchSize=128, probabilities=true, classOrder = @[-3,7]))
let fitted = fitWeightedPipeline(spec, x, y, weights)
```

The existing incremental standardization step dispatches to the weighted
state in a weighted pipeline and preserves the unweighted state otherwise.
The new weighted Gaussian/multinomial factories are available with and
without the persistent prefix. Probability factories require an explicit
sorted class order. Since lot 36, it is forwarded to the incremental
estimator: every positive-mass class must belong to that vocabulary, but
declared classes absent from a fit/fold retain an exactly zero probability
column, as in the standalone streaming API.
The existing sparseIncrementalMultinomialNBEstimator accepts weights
and selects a native CSR weighted state. Fitted pipelines are inference
artifacts; resumable standalone states are the partial-fit API. Do not
center multinomial features into negative values. No Gaussian CSR,
weighted online gradient descent, weighted clustering or weighted KNN
is added here.

## Qualification

`tests/test_weighted_incremental.nim` covers direct analytic and extreme
moments, zero-only batches, raw masses, atomic rejection, partition order,
native CSR parity, resume/codec, pipeline integration, legacy compatibility
and a workload above the multicore fan-out threshold. Independent NumPy,
math.fsum and sklearn fixtures test full-fit, partial-fit, resume and merged
results in all three execution profiles.

```bash
bash tools/run_independent_oracles.sh release weighted_incremental
bash tools/run_independent_oracles.sh bounds weighted_incremental
bash tools/run_independent_oracles.sh sanitize weighted_incremental
```
