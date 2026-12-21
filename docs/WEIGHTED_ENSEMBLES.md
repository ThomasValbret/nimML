# Weighted decision trees, random forests and gradient boosting

The four existing dense training functions have additive overloads accepting a final
`sampleWeight` tensor of shape [N] or [N,1]. The original signatures remain available, and omitting it continues to use
the historical unweighted fitting path. Prediction and classic model wire
formats are unchanged.

```nim
import nimml

let tree = fitDecisionTree(x, y, tkClassify, maxDepth=5, sampleWeight=w)
let forest = fitRandomForest(x, y, tkRegress, nTrees=40,
    rng=newRng(42), sampleWeight=w)
let boost = fitGradientBoostClassifier(x, labels, nEstimators=30,
    learningRate=0.2, sampleWeight=w)
echo classes(boost), lossHistory(boost)
let probabilities = predictGradientBoostProba(boost, queries)

let spec = persistentWeightedPipeline([standardizeStep()],
    persistentWeightedGradientBoostRegressorEstimator(nEstimators=40))
let fitted = fitWeightedPipeline(spec, x, y, w)
let restored = decodeClassicModel(encodeClassicModel(fitted), FittedPipeline)
```

All rows, including zero-weight rows, must have finite features and scalar
finite targets (integer class IDs for classification). Weights must be finite,
nonnegative, with positive total mass. Zero-weight rows do not contribute to
training, splitting, bootstrap sampling, class discovery or training loss.
A boosting classifier requires at least two positive-mass classes. Multiplying
all weights by one positive constant leaves the statistical objective unchanged
(up to Float32 input rounding). Weighted trees/forests accept at least one
positive-mass class.

## Algorithms and multicore behavior

- Classification CART minimizes weighted Gini impurity, predicts the largest
  leaf class mass (ties by lower class ID). Regression CART minimizes weighted
  squared error, predicts the weighted mean.
- Sorted feature scans use independent prefix/suffix masses, compensated
  weighted target sums, and the between-child gain identity. No total-minus-left
  cancellation or subtraction of nearly equal variances. A threshold is the
  lower observed feature value (the existing NimML convention); this can differ
  from other libraries on query points in gaps.
- Positive-mass observations count towards `minSamples` (minimum number at the
  parent for a split, not a minimum leaf occupancy). Bootstrap duplicates count
  separately. A uniform positive-mass weight vector does not guarantee byte-for-
  byte equality with the old tree implementation (different tie/impurity
  arithmetic). Weighted fitting is not always equivalent to integer row
  replication, in particular with stopping constraints.
- Forests draw uniformly with replacement from positive-mass rows, with draw
  count equal to the number of such rows. The observation's weight contributes
  per draw. There is no second weight-proportional resampling step. Forest
  regression averages tree predictions; classification votes as before.
- Feature scans and forest batches use the existing bounded execution context
  and seeded RNG order. Parallel feature winners are reduced in feature order;
  memory is bounded by the active worker scans and bootstrap wave.
- Squared-error boosting initializes with the weighted target mean. Each tree
  learns the (unweighted per-row) residual with the observation weight applied
  once by CART. Classification starts from log weighted class priors and
  fits one residual tree per positive-mass class, freezing softmax probabilities
  for the whole stage. This is first-order gradient boosting, not Newton/
  XGBoost or scikit-learn's logistic terminal-node line search.
  Loss history is the weighted mean objective on training rows.

## Workflows

`weightedTreeEstimator`, `weightedForestEstimator`,
`weightedGradientBoostRegressorEstimator`, and
`weightedGradientBoostClassifierEstimator` work in weighted dense pipelines,
including fold evaluation and model selection. Their corresponding
`persistentWeighted...Estimator` factories use the original fitted model
tags and store no weights or training rows. `weightedGradientBoostProbabilityEstimator`
accepts an explicit sorted class order and fails if a fold lacks a
positive-mass class; it returns probabilities but is not a persistent factory.
Standalone boosting supports probability prediction after serialization.

This lot does not introduce CSR-native trees, weighted incremental estimators, tree probability outputs, or new
explainability APIs. Legacy ensemble code without sample weights is retained.

For weighted batch Naive Bayes and SVM added in lot 29, see [weighted NB and SVM](WEIGHTED_NB_SVM.md).

## Verification

Run the standard Nimble test, bounds and sanitizer tasks, or the independent
oracle campaign:

```bash
bash tools/run_independent_oracles.sh release weighted_ensembles
bash tools/run_independent_oracles.sh bounds weighted_ensembles
bash tools/run_independent_oracles.sh sanitize weighted_ensembles
```

The frozen references use weighted scikit-learn CART on positive-mass observed feature
values (not midpoint-gap queries), and an independent NumPy/SciPy exhaustive
weighted child-SSE implementation for the first-order boosting stages.
Direct tests additionally cover the exact bootstrap draw contract, persistence,
scale invariance, extreme weights, invalid inputs, and deterministic multicore
fit.
