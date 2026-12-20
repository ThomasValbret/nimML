# Scalable projections: streaming covariance PCA and Nyström

Both methods are general classical ML transforms, not dependent on language
models or external Python libraries. They use the existing Float32 Tensor
API; internal statistics/kernel eigensystems are Float64.

## Exact streaming covariance PCA

```nim
import nimml

# Fit independent observations in batches, without retaining past rows.
var state = newIncrementalPCA(width = 12)
state.partialFitPCA(batch1)
state.partialFitPCA(batch2)
let pca = state.finalizePCA(k = 4)
let z = pca.pcaTransform(query)

# Or fit a pre-existing matrix in batches:
let model = fitIncrementalPCA(train, 4, batchSize = 128)
```

The state contains count, mean and the centered scatter matrix. Batch-local
means are stored relative to an input anchor, including across updates; Chan's covariance merge includes the between-batch
mean correction. No previous observations are retained. For independent
shards, `left.mergeIncrementalPCA(right)` adds counts and moments (do not
merge overlapping datasets unless intentional). Updates create new statistics
before publication; copies of a state and already finalized PCA models remain
independent. Concurrent mutation of one state is not supported. The state is
not an inference artifact and has no checkpoint codec; persist the finalized
PCA using the existing PCA codec and API.

The covariance eigensystem is computed only upon finalization, with sample
variance denominator n−1. It is exact covariance PCA up to floating-point
rounding, **not** a truncated incremental SVD like scikit-learn's IncrementalPCA.
Singleton batches and rank-deficient datasets are supported; finalization
needs at least two observations. Equal/close eigenvalues may have nonunique
bases; signs are canonicalized but compare subspaces, not individual vectors.
PCA's existing Float32 inference limitations remain (including extreme
finite values whose centered difference exceeds the Float32 range).

Persistent storage O(D²) rather than O(ND); each update needs O(BD²) work,
and cyclic Jacobi finalization O(D³) per sweep. The accumulator is useful
when N is large and D is moderate, **not** for extremely wide sparse data.
Row batches may be read from disk by the caller; the ordinary pipeline still
takes an in-memory Tensor. A strided batch may be copied, and PCA transform
uses the existing centered Float32 intermediate. Default covariance workspace
estimate 64 MiB (64 D² bytes, not total RSS), default estimated work 500M.
The work bound is per direct update/finalization, and aggregate for
`fitIncrementalPCA`. Override the limits explicitly for larger workloads.
Parallel workers compute disjoint covariance entries with fixed summation
order; merge and Jacobi are serial.

## Nyström feature map

```nim
let map = fitNystrom(train, landmarks = 64, k = 24,
                     gamma = 0.3, seed = 42)
let zTrain = map.nystromTransform(train)
let zQuery = map.nystromTransform(query)
# If landmarks are supplied by an upstream sampling algorithm:
let fixedMap = fitNystromLandmarks(referenceRows, 16, kernel = kpRbf)
```

Choose M distinct training row indices uniformly without replacement via
seeded Floyd sampling, then form W = K(L,L). For k positive retained modes,
the map is C U_k Λ_k^(-1/2), C = K(X,L).
Its Gram estimates C W_k^+ Cᵀ. RBF (gamma > 0) and uncentered linear dot
product kernels are available; gamma does not affect the linear kernel.
Numerical rank is checked using a relative tolerance (default 1e-10);
duplicate/near-duplicate landmarks can require a smaller k. With all
independent landmarks included and full rank, their Gram is recovered
(up to numerical rounding). Out-of-sample mapping does not use any
statistics of the query batch. There is no centered kernel PCA eigensystem
here: chain a PCA stage for centered features. The approximation quality
depends on the data, rank, kernel and sampled landmarks.

Training scans all input values for finiteness, stores only landmark rows
and the M×k normalization basis, needs O(M²D + M³ per sweep) work and
O(M²+MD+Mk) workspace. Sampling requires O(M) auxiliary state, not O(N)
indices. The query kernel is evaluated one row at a time (O(M) scratch per
worker), never materializing all N×M kernel entries. Output work is
O(NM(D+k)); default output cap 256 MiB and work budget 500M. The fit memory
estimate defaults to 64 MiB, excluding input and total process RSS.
Strided query inputs may be copied. Transform large datasets in caller
chunks; the final output itself must fit memory. Transform/fit kernel rows
are parallel, eigenvectors and sampling are deterministic on the same
platform, and sign canonicalization is explicit. No exact equality across
different architectures/libm implementations is promised.

## Leakage-safe pipelines and persistence

```nim
let spec = persistentPipeline([
  incrementalPcaStep(8, batchSize = 128),
  nystromStep(64, 16, gamma = 0.3, seed = 42)
], persistentLinearEstimator(ridge = 0.01))
let fitted = fitPipeline(spec, train, targets)
let restored = decodeClassicModel(encodeClassicModel(fitted), FittedPipeline)
```

Each fit uses only the training subset before transforming validation data.
Use enough samples/landmarks for every fold. Both ordinary and persistent
pipelines accept the steps. Incremental PCA finalizes to the existing PCA
type/tag 9, so its fitted artifact is readable by previous readers.
Nyström adds wire tag 28 and appends `ppNystrom` to `PreprocessKind`:
older readers reject the new kind, and external exhaustive case statements
need an extra branch. Previous tags/payloads remain unchanged. No general
SVD streaming, centered Nyström-KPCA, sparse kernel, automatic landmark
selection or accumulator checkpointing is implemented in this lot.
