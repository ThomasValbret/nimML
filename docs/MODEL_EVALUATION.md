# Model evaluation and selection (lot 15)

Available from `import nimml`, with no new dependencies. These APIs complement,
rather than replace, the existing binary metrics and full-partition CV.

## Classification and calibration

Supply the **actual column order**, not a sorted set of labels (including
labels absent in the validation set). For example:

```nim
let order = [9, -3, 42]   # model output column 0, 1, 2
let report = classificationReport(predictedLabels, truth, order)
let quality = multiclassProbabilityReport(probabilities, truth, order)
let ranking = multiclassRanking(margins, truth, order, includeMicro=false)
let reliability = multiclassReliability(probabilities, truth, order, bins=10)
let top3 = topKAccuracy(margins, truth, order, k=3)
let temperature = fitTemperatureScaling(logits, classColumnIndices(truth, order))
```

- Confusion matrix is Int64, true label on rows, predicted label on columns.
  Precision, recall and F1 have explicit defined flags. Macro classification
  averages include every supplied class and substitute zero for undefined rates;
  weighted scores use truth support. Balanced accuracy averages only present
  truth classes. Micro uses pooled counts.
- Probability inputs are finite, in [0,1], and rows sum to 1 within tolerance.
  No implicit normalization. Brier is the mean of the sum of squared errors
  across classes (not divided by the number of classes). Probability log loss
  clips the true probability at epsilon; logit NLL uses stable log-sum-exp.
  Top-k is O(N*C), with equal scores resolved in supplied column order.
- Reliability: top-label multiclass confidence versus correctness, or binary
  positive probability versus frequency of label 1. Equal-width bins are
  left-closed/right-open, except the last bin includes 1. Empty bins have
  count zero and placeholder means. ECE weights by observation count.
- One-vs-rest ranking sorts each column once for ROC AUC and non-interpolated
  average precision. Ties are grouped. An absent positive class has neither
  metric defined; with no negatives, only AP is defined. Macro/weighted
  ranking averages omit undefined classes independently per metric, with
  contributing counts. Optional micro flattens the score matrix; it is
  appropriate only when scores across columns are comparable.
  Confusion budget is four million cells by default. Ranking scratch is
  capped at ten million entries; disabling micro reduces scratch to O(N)
  besides the class report and any contiguous input copy.

For binary probability calibration, use **independent held-out scores** or
out-of-fold margins, not fitted training predictions. Labels must be exactly
0/1 and both must occur. Scores may be margins/logits or other finite scalar
scores. The inference result is [N,1], the positive probability.

```nim
let platt = fitPlattScaling(calibrationScores, calibrationTruth)
let isotonic = fitIsotonicCalibration(calibrationScores, calibrationTruth)
let p1 = applyPlattScaling(platt, testScores)
let p2 = applyIsotonicCalibration(isotonic, testScores)
saveClassicModel(platt, "platt.nimcml")
let restored = loadClassicModel("platt.nimcml", PlattCalibration)
```

Platt uses normalized scores, an FP64 damped Newton solve with a positive
slope penalty, and the empirical prior as baseline. Inspect convergence and
regularized objective diagnostics; they are not independent test performance.
A negative fitted slope is allowed if score orientation is reversed. Isotonic
uses weighted pool-adjacent-violators over grouped equal scores, linear
interpolation between knots and constant extrapolation. It assumes
nondecreasing probability with score; it can overfit small calibration sets.
Both support the classic model codec. Only Platt inference currently uses the
active CPU pool; isotonic inference, evaluation and search orchestration
remain sequential.

## Explicit validation and model selection

```nim
let folds = timeSeriesFoldIndices(x.shape[0], nSplits=4,
                                  testSize=20, gap=3, maxTrainSize=100)
let axes = [ParameterAxis(name:"ridge", values: @[0.0, 0.1, 1.0, 10.0])]
let candidates = gridPipelineCandidates(axes,
  proc(v:seq[float64]):PipelineSpec =
    persistentPipeline([standardizeStep()], persistentLinearEstimator(ridge=Scalar(v[0]))))
let score:ScoreFn = proc(p,y:Tensor):float64 = float64(meanSquaredError(p,y))
let search = gridSearchPipelines(candidates, x, y, folds, score,
                                direction=sdMinimize, seed=42, refit=true)
let predictions = outOfFoldPredict(candidates[search.bestIndex].spec, x, y, folds, seed=42)
```

Use chronological row order for temporal splits. Training is expanding
(default) or limited to the last maxTrainSize rows. The gap immediately
preceding each test is omitted from training; initial rows are never tested.
The test blocks are disjoint, and previous test rows can enter later training
windows. Feature engineering performed before splitting remains the caller's
responsibility (avoid centered windows or future-derived features).

`evaluatePipelineSplits` accepts explicit nonempty train and test splits,
including a single holdout or partial temporal coverage. It rejects duplicate,
out-of-range and overlapping indices and repeated test rows. Existing
`crossValidatePipeline` still requires full coverage. Out-of-fold predictions
provide original row indices, fold IDs, truth and [held,C] predictions;
untested rows are omitted. The caller must guarantee consistent output column
semantics across folds, particularly if a fold lacks a class.

Candidates are evaluated sequentially on these exact splits, with identical
per-fold RNG seeds. Estimators may parallelize internally. Objective is mean
fold score by default or row-weighted mean; neither is necessarily equal to
a metric calculated globally on pooled predictions (e.g. AUC or RMSE).
Ties favor the earliest original candidate. Failures/nonfinite scores are
reported rather than silently skipped. Optional refit uses all supplied rows;
keep a completely independent test set if reporting final model quality.

`parameterGrid` and `gridPipelineCandidates` enumerate a finite Cartesian
product with explicit maximum count and overflow checks. `randomParameterGrid`
and `randomPipelineCandidates` sample uniformly without replacement, without
materializing the product, in deterministic index order. Names are unique;
values are finite and nonduplicated per axis. `randomSearchPipelines` samples
an existing candidate list without replacement.

`nestedSearchPipelines` runs search only within each outer train partition,
refits the winner on that outer train set and scores it on outer test.
The inner callback receives only outer-training labels and original training
row IDs (indices it returns must be local to that subset). Preserve groups
and chronology in the inner callback. Results retain inner trial evidence,
outer scores and selected candidate indices, not every fitted model.
This estimates the selection procedure; it does not refit a final model.
Custom factories, builders and scoring callbacks must be fresh/read-only as
specified by the pipeline contract and are not sandboxed. The OOF score of
a candidate selected on those same folds is not an unbiased test estimate.

Tests: `tests/test_model_evaluation_selection.nim` (portable, SIMD, bounds,
ASan/UBSan tasks), with analytic metrics, binary ranking comparisons, exact
artifact round trips, malformed payloads, temporal split and independent
selection oracles.

## Reproducible synthetic experiment (2026-12-20)

`tools/bench_model_evaluation.nim` (Nim 2.4.0, x86-64 Xeon Platinum
8573C, release O3) uses independent deterministic PCG streams: 15,000
calibration rows and 100,000 test rows from a known Bernoulli logistic
signal, with intentionally miscalibrated raw scores. Five measurements per
context (1 and 4 threads, one warmup omitted). Same scores in both contexts.

| Model | Held-out binary log loss | Binary Brier |
|---|---:|---:|
| Uncalibrated | 0.780383 | 0.199332 |
| Platt | 0.512728 | 0.168948 |
| Isotonic | 0.513874 | 0.169291 |

Ranking additionally compares separate binary ROC/AP passes against the
combined one-sort implementation on 20,000 rows, 8 classes with tied
scores. Macro AUC = 0.7198174261 and AP = 0.4346956226 for both paths
(checked to 1e-10 each run). One-thread median elapsed times: 84.55 ms
separate and 41.43 ms combined. The concurrent local test compilation
caused variable wall-clock contention, so these are indicative paired
measurements, not a controlled CPU speedup or a general quality guarantee.
Do not infer cross-context speedup from this run. Raw measurements:
[CSV](benchmarks/model_evaluation_20261220_x86.csv).
