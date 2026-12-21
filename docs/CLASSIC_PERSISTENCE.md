# Classic ML inference persistence (format v1)

NimML's traditional estimators are independent of neural-network checkpoints.
`import nimml` exposes a separate typed inference persistence API. No new
dependencies, serialized executable objects or external interpreters.

```nim
import nimml

# X,y are training tensors; Xtest has the same feature width.
proc trainAndSave(X,y:Tensor;path:string) =
  let m=fitLinearSVM(X,y,cost=2.0)
  saveClassicModel(m,path)

proc restoreAndPredict(path:string;Xtest:Tensor):Tensor =
  let m=loadClassicModel(path,LinearSVM)
  predictLinearSVM(m,Xtest)
```

All four generic functions infer the writer type or take an explicit reader
type: `encodeClassicModel(model)` returns a **binary string**,
`decodeClassicModel(bytes, Type)` restores it, `saveClassicModel(model,path)`
and `loadClassicModel(path,Type)` use files. No retraining occurs. The
extension is optional (e.g. `.nimmlclassic`). Files are not JSON, ONNX,
SafeTensors or NN training checkpoints. Do not treat the binary string as
UTF-8 or paste it into text fields. Type mismatches and unsupported versions
are rejected rather than guessed. Future incompatible schema changes must
use a new version, not reinterpret v1 fields.

| Fitted type | Preserved inference state |
|---|---|
| LinearRegression, LogisticRegression | Weights, bias where separate, R² / loss history |
| KMeans | Centers, k, inertia, iterations |
| DBSCAN | Radius, density threshold, fit labels, core indices and copied core features (tag 20) |
| Agglomerative | Sample count, linkage and validated dendrogram (tag 21) |
| IsolationForest | Validated flat isolation trees and harmonic correction parameters (tag 22) |
| LocalOutlierFactor | Copied fit features, k, k-distances, local reachability densities, fit scores (tag 23) |
| FeatureSelector | Original width, selection kind, selected IDs and per-column scores (tag 24); MI/mRMR kinds append to the enum; scores are relevance in nats; Elastic Net kind stores absolute coefficient scores |
| KernelPCA | Training features, centered kernel statistics, positive spectrum, normalized eigenvectors (tag 25) |
| RandomProjection | Projection kind, FP64 weights (tag 26) |
| RandomFourierFeatures | RBF gamma, FP64 frequencies and phases (tag 27) |
| Nystrom | Kernel kind, gamma, landmarks, FP64 normalization basis and spectrum (tag 28) |
| OnlineLinear | FP64 weights, class IDs, learning rate, L2, decay, updates and samples (tag 29; resumable) |
| MiniBatchKMeans | FP64 centers, assignment counts, updates and samples (tag 30; resumable) |
| RegularizedRegression | FP64 coefficients, feature/target anchors and offsets, penalty and convergence diagnostics (tag 31) |
| IncrementalStandardizer | FP64 anchored population moments and count (tag 32; resumable) |
| IncrementalGaussianNB | FP64 class-wise population moments and fixed vocabulary (tag 33; resumable) |
| IncrementalMultinomialNB | FP64 class feature sums, counts, vocabulary (tag 34; resumable) |
| RegularizedLogistic | FP64 coefficients and centered biases, classes, penalty and convergence diagnostics (tag 35) |
| WeightedIncrementalStandardizer | FP64 raw mass and anchored population moments, positive row count (tag 39; resumable) |
| WeightedIncrementalGaussianNB | FP64 raw class masses and moments, positive row counts and vocabulary (tag 40; resumable) |
| WeightedIncrementalMultinomialNB | FP64 raw class masses and feature counts, positive row counts and vocabulary (tag 41; resumable) |
| WeightedKNN | Owned positive-mass training rows, targets, weights, k and task type (tag 42) |
| WeightedKMeans | FP64 centers, raw cluster masses, inertia and convergence diagnostics (tag 43) |
| WeightedOnlineLinear | OnlineLinear state, compensated raw mass (tag 44; resumable) |
| WeightedMiniBatchKMeans | MiniBatchKMeans state, compensated raw cluster masses and feature sums (tag 45; resumable) |
| KNN | Training feature and target tensors, k |
| GaussianNB, MultinomialNB | Classes, means/variances or FP64 log probabilities, priors |
| DecisionTree, RandomForest | Fitted feature width, tree kind, depth and split metadata, ordered nodes/trees |
| PCA | Components, variance statistics, F32 public mean and optional FP64 precise center |
| StandardizeParams, MinMaxParams | Scale/bounds and optional FP64 precise mean |
| LinearSVM, KernelSVM | FP64 coefficients, support vectors, kernel/bias parameters, class IDs, KKT diagnostics |
| GradientBoostRegressor, GradientBoostClassifier | Trees in order, initial scores, rates, width, classes, loss history |
| TemperatureCalibration | Logit width, temperature, before/after calibration NLL |
| PlattCalibration | Score normalization, slope/intercept, convergence and objective diagnostics |
| IsotonicCalibration | Ordered unique score knots and nondecreasing probabilities |
| FittedPipeline | Ordered fitted transformations and tagged built-in model, output mode |

Floating values are encoded by their IEEE-754 bits (including signed zero).
Only finite fitted values are accepted. Publicly writable parameter objects
can be invalid; invalid shape/state is rejected. Tensor payloads use
logical contiguous row-major order, not raw backing storage or strides.
Loaded tensors own independent storage, including KNN's training data.
SVM and PCA/standardization FP64 parameters are not rounded to F32 during
persistence. Restored tree RNGs are nil: the format stores **inference**
state, not resumable tree training or random-generator state. The online linear
mini-batch K-means and incremental statistics / Naive Bayes payloads are explicit exceptions: they preserve all
state required for continuation with the same future batches. Manually assembled
trees without a known fitted width and empty forests cannot be saved.
Predictors now reject mismatched feature widths before accessing raw model
arrays; KNN/Gaussian NB also handle strided views correctly, and KNN
classification checks selected class IDs instead of unchecked narrowing.

## Persistent pipelines

The existing `pipeline(steps, estimatorFactory)`, `EstimatorFactory`,
and all original factories keep their types and call behavior. Arbitrary
predictor closures cannot safely be serialized; even a pipeline made with
the old built-in factory pathway is closure-only. Fitting a new pipeline
intended for deployment is an explicit opt-in:

```nim
import nimml

proc trainPipeline(X,y:Tensor;path:string) =
  let spec=persistentPipeline(
    [standardizeStep(),pcaStep(2)],
    persistentLinearSVMEstimator(cost=2.0))
  let p=fitPipeline(spec,X,y,newRng(42))
  doAssert isPersistable(p)
  saveClassicModel(p,path)

proc deployPipeline(path:string;Xtest:Tensor):Tensor =
  let p=loadClassicModel(path,FittedPipeline)
  p.predict(Xtest)
```

Supported factories take the same arguments as their original counterparts:

- persistentLinearEstimator, persistentLogisticEstimator (including probability mode)
- persistentKNNEstimator (classification or regression)
- persistentTreeEstimator, persistentForestEstimator
- persistentGaussianNBEstimator, persistentMultinomialNBEstimator
- persistentIncrementalGaussianNBEstimator, persistentIncrementalMultinomialNBEstimator (label or probability output; optional fixed vocabulary)
- persistentRegularizedLogisticEstimator (binary or joint multinomial, label or probability output)
- persistentLinearSVMEstimator, persistentKernelSVMEstimator
- persistentGradientBoostRegressorEstimator, persistentGradientBoostClassifierEstimator

Use `fitPipeline`, `predict`, `transformFeatures`, and
`crossValidatePipeline` normally. Every fit owns distinct learned state;
preprocessing is fitted on training data only. Only data is stored, not
callback code: the reader constructs a predictor from a **fixed whitelist**
and validates the width of every step and the final estimator. Custom
factories and pipelines previously fit through the closure-only API must
be refit via the persistent equivalent (or save their underlying direct
model when available); no unsafe closure discovery or automatic migration.
The existing pipeline input remains dense.

## Validation and resource boundaries

- File and in-memory input length are checked before parsing; defaults:
  256 MiB complete artifact, 1,000,000 items per encoded sequence, 1,000,000
  total tree nodes across one artifact. Override with a
  `classicLimits(maxBytes=...,maxItems=...,maxNodes=...)` argument.
  Tree depth cannot exceed `MaxTreeDepth` (64).
- Header type/version/length and SHA-256 are checked before the payload;
  unknown tags, trailing bytes, noncanonical booleans, invalid dimensions,
  truncated payloads, nonfinite parameters, invalid classes, incompatible
  tree/forest/boosting structure and pipeline width mismatch are rejected.
  Tensor lengths/products are checked against remaining bytes **before**
  allocation. The existing ExecutionContext tracks tensor allocation; a
  MemoryLimitError remains distinct from format errors. Plain Nim
  sequences, strings, tree objects and encoder/decoder scratch are not
  charged to the tensor budget. File-size limit is **not** a total RSS cap.
- The parser uses only fixed schema dispatch, never paths embedded in the
  file, callbacks, dynamic imports, native pointers or arbitrary object
  graph reconstruction. Tree serialization rejects cycles/shared nodes.
  A checksum protects against corruption, **not malicious authenticity**;
  a sender can recompute it. Verify the source and use restrictive limits
  for untrusted artifacts. A syntactically valid but adversarial model may
  predict arbitrary values, be expensive, or overflow at inference.
- KNN artifacts contain training observations and labels by design.
  Treat artifacts as potentially sensitive; the format is not encrypted
  or signed. On POSIX temporary files are created exclusively with 0600
  permissions; publication is same-directory flush + fsync + atomic
  rename, best-effort directory fsync. Parent directory must exist and
  be trusted. On an exception before publication the old file remains
  intact, and the temporary file is removed. An interrupted process can
  leave an orphan temporary file; no general journal or crash recovery.
- `ClassicFormatError` (a ValueError) reports rejected file schema;
  OS I/O errors and context memory exhaustion are separate. A failed
  load returns no partially constructed model. The reader bounds the
  artifact, not subsequent user inference dimensions (use context limits).

## Wire contract v1

All offsets below start at zero. Integers and IEEE Float32/Float64 bit
patterns are little endian, independent of host byte order. No padding
or native object memory dumps.

| Offset | Field |
|---:|---|
| 0 | 8-byte magic: ASCII NIMCML followed by two NUL bytes |
| 8 | uint32 version = 1 |
| 12 | uint32 model tag (table below) |
| 16 | uint64 payload byte length |
| 24 | Exactly that many payload bytes |
| 24 + length | 64 lowercase ASCII hexadecimal SHA-256 characters of header + payload |

The entire file has exactly 88 + payloadLength bytes.

Payload primitives: I = signed 64-bit integer (host range checked);
B = byte 0/1; F = IEEE binary32; G = IEEE binary64; T32/T64 = uint32 rank
(1 or 2), rank I dimensions, then row-major F/G elements; L(F/G/I) = I
count followed by elements. Counts are nonnegative. Ordered fields below:

| Tag | Payload fields |
|---:|---|
| 1 Linear | T32 w, G r2 |
| 2 Logistic | T32 w, F b, L(F) losses |
| 3 KMeans | I k, T32 centers, F inertia, I nIter |
| 4 KNN | I k, T32 X, T32 y |
| 5 GaussianNB | L(I) classes, T32 mean, T32 variance, L(G) logPrior, F smoothing |
| 6 MultinomialNB | I width, L(I) classes, T64 logProb, T64 logPrior |
| 7 Tree | I width, B regression, I maxDepth, I minSamples, I maxFeatures, node |
| 8 Forest | B regression, I tree count, repeated tree payload |
| 9 PCA | T32 mean, T32 components, L(G) explained variance, G totalVar, B preciseMean present, optional T64 |
| 10 Standardize | T32 mean, T32 std, B preciseMean present, optional T64 |
| 11 MinMax | T32 lo, T32 hi |
| 12 LinearSVM | I width, L(I) classes, T64 weights, T64 bias, diagnostics |
| 13 KernelSVM | L(I) classes, G gamma, G biasSquared, T32 support vectors, T64 coefficients, diagnostics |
| 14 Boost regressor | I width, I depth, G rate, G initial, L(G) history, I tree count + tree payloads |
| 15 Boost classifier | I width, I depth, G rate, L(I) classes, L(G) initial, L(G) history, I tree count + tree payloads |
| 16 Temperature | I width, G temperature, G beforeNll, G afterNll |
| 17 Pipeline | I inputWidth, I transformedWidth, I step count, repeated uint32 step tag + payload (9/10/11/24/25/26/27/28/32), uint32 estimator tag, B output mode, estimator payload |
| 18 Platt | G center, G scale, G slope, G intercept, I iterations, B converged, G initialObjective, G finalObjective |
| 19 Isotonic | I knot count, repeated G score + G probability |
| 25 KernelPCA | uint32 kernel kind, G gamma, G grand mean, T32 training features, L(G) row means, L(G) eigenvalues, T64 normalized eigenvectors |
| 26 RandomProjection | uint32 projection kind, T64 weights |
| 27 RandomFourierFeatures | G gamma, T64 frequencies, L(G) phases |
| 28 Nystrom | U32 kernel kind, G gamma, T32 landmarks, T64 basis, L(G) positive spectrum |
| 29 OnlineLinear | T64 weights, L(I) sorted classes (empty for regression), G rate, G L2, G decay, I updates, I samples |
| 30 MiniBatchKMeans | T64 centers, L(I) counts, I updates, I samples |
| 31 RegularizedRegression | L(G) weights, L(G) anchors, L(G) offsets, G target anchor, G target offset, G alpha, G L1 ratio, G tolerance, B fit intercept, I sweeps, G objective, G absolute KKT, G relative KKT |

| 32 IncrementalStandardizer | G minScale, Moments |
| 33 IncrementalGaussianNB | G smoothing, L(I) sorted classes, Moments |
| 34 IncrementalMultinomialNB | I width, G alpha, L(I) sorted classes, L(I) counts, L(G) sums |
| 35 RegularizedLogistic | L(I) classes, L(G) anchors, L(G) offsets, L(G) parameters (one binary or K multinomial heads, row-major features then bias), G alpha, G ratio, G tolerance, B fitIntercept, I iterations, G objective, G KKT |
| 39 WeightedIncrementalStandardizer | G minScale, WeightedMoments |
| 40 WeightedIncrementalGaussianNB | G smoothing, L(I) sorted classes, WeightedMoments |
| 41 WeightedIncrementalMultinomialNB | I width, G alpha, L(I) sorted classes, L(I) positive row counts, L(G) masses, L(G) weighted feature sums |
| 42 WeightedKNN | I k, B classification, T32 positive training matrix, T32 scalar target column, L(G) positive weights |
| 43 WeightedKMeans | T64 centers, L(G) cluster masses, G inertia, I center updates, B stable assignments |
| 44 WeightedOnlineLinear | OnlineLinear payload (29), G mass, G mass compensation |
| 45 WeightedMiniBatchKMeans | MiniBatchKMeans payload (30), L(G) cluster masses, L(G) mass compensations, T64 weighted sums, T64 sum compensations |

Moments = I width, L(I) counts, L(G) anchors, L(G) offsets, L(G) M2.
WeightedMoments = I width, L(I) positive row counts, L(G) masses, L(G) anchors, L(G) offsets, L(G) M2.
Class-group arrays are row-major. The standalone incremental states may
be unfitted and resumable; fitted pipelines reject unfitted estimators.

Tags 25–35 and 39–41 are additive: previous payloads and version 1 remain unchanged; older readers reject these new types.

Node = B leaf; when leaf, F value; otherwise I feature index, F threshold,
then left and right node in preorder. Diagnostics = I count followed by
(I epochs, G maxViolation, B converged). Pipeline output mode is true for
logistic probability, KNN classification, Gaussian/multinomial Naive Bayes (including incremental weighted states) and regularized logistic
probability output; false for their other modes and other supported estimators. Embedded payloads have
no additional header or digest. Stable wire IDs must never be reassigned.
These are format semantics, not a promise to accept arbitrary non-fitted
or numerically invalid state.

## Qualification

The test `tests/test_classic_persistence.nim` covers the 17 supported
artifact types, all 11 persistent estimators (including the two output
modes), precise centering, exact byte re-encoding, predictions, independent
Python struct/hashlib golden wire including negative zero, deliberately
malformed and rehashed payloads, bounded deterministic mutation campaign,
budget unwind and file publication failure injection. It is registered in
portable, SIMD, strict bounds and ASan/UBSan tasks.

`nimble benchClassicPersistence` measures in-memory encoding/decoding and
prediction; see [CPU profiling](CPU_PROFILING.md). This is not a
cross-language pickle/ONNX importer or a model registry.
