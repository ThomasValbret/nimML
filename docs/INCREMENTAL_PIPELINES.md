# Resumable incremental pipelines (lot 35)

The separate `IncrementalPipeline` API composes an explicitly calibrated
transform with a weighted incremental estimator. Existing fitted inference
pipelines and classic wire tags 1–45 remain unchanged.

| Preprocessing | Dense | CSR | Calibration |
|---|---|---|---|
| ipIdentity | yes | yes | none |
| ipMaxAbs | yes | yes | positive-weight rows only |
| ipStandardize | yes | no | weighted population statistics |

Supported estimators: weighted online linear regression or fixed-vocabulary
softmax classification, weighted incremental Gaussian NB (dense only),
weighted incremental multinomial NB (identity or max-abs only), and weighted
mini-batch KMeans. KMeans initial centers are raw coordinates and are
transformed once on freeze. The estimator must be fresh when constructing a
pipeline. Sparse input stays CSR throughout.

## Lifecycle

```nim
import nimml
var p = newIncrementalPipeline(newWeightedOnlineRegressor(3), ipMaxAbs)
p.calibrateIncrementalPipeline(trainCsr, weights)
saveClassicModel(p, "pipeline.bin") # even before freeze
p = loadClassicModel("pipeline.bin", IncrementalPipeline)
p.freezeIncrementalPipeline()
p.partialFitIncrementalPipeline(trainCsr, targets, weights)
saveClassicModel(p, "pipeline.bin")
p = loadClassicModel("pipeline.bin", IncrementalPipeline)
p.partialFitIncrementalPipeline(nextCsr, nextTargets, nextWeights)
let predictions = p.predict(queryCsr)
```

Calibration may use multiple batches, and positive mass is required before
freezing (identity is frozen immediately). Max-abs uses absolute maxima of
positive-weight observations, ignores zero-weight rows, and maps unobserved
or all-zero columns to a divisor of 1. Standardization stores the full weighted
running moments. All dense values and supplied weights are validated.
Calibration and training are separate phases; do not calibrate on validation
or test data. Freeze is idempotent and subsequent calibration is rejected,
because changing coordinates after training would silently change the model.
The caller may replay calibration data for training, or use later batches.

Training and prediction use the frozen transform. Unsupervised updates omit
targets; use `predictIncrementalClusters` for integer labels or
`incrementalPipelineInertia` for weighted inertia in transformed coordinates.
Classifiers expose `incrementalPipelineProbabilities` and
`pipelineClassOrder`. All models expose sample count and raw mass.
No automatic shuffling, batch scheduling, adaptive transform after freeze,
online feature selection, or arbitrary executable transformation is stored.

## Persistence and bounds

Classic wire tag 46 stores dimensions, transform kind, calibration/freeze
state, fitted statistics, estimator kind and complete estimator payload.
The existing checksum, type whitelist, decoder limits and atomic file
publication apply. Rejected batches and failed freeze preserve the old
pipeline. Model state resumes; the data-source cursor, external batch order,
and user-owned RNG are not part of this artifact and must be managed by the
caller for exact continuation.

Per-stage work and scratch limits are passed to both transform and estimator;
they are not an aggregate whole-pipeline peak-memory or cumulative work
guarantee. Use an ExecutionContext memory limit for tracked allocations.
CSR max-abs calibration is O(N + D + Z) for N rows, D columns, Z stored
entries. No performance claim is made before measurement.

Direct lifecycle tests and independent weighted online oracle campaign
cover restart, rollback and dense/CSR parity. The frozen oracle fixtures are
unchanged. Run all standard CI profiles and the independent release, bounds
and sanitizer campaigns before merging.

Lot 36 aligns width introspection with the fitted pipelines: use
`pipelineInputWidth` and `pipelineFeatureWidth`. The identity transform
validates dense finite values and scratch/work limits, returning the original
view; strided validation can allocate a temporary. MaxAbs payload scales
must be representable in Float32, as they are derived from Float32 inputs.
