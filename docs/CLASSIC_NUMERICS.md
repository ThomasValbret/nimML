# Numerical and classical machine learning

The public tensor type remains Float32 (`Tensor`); the decomposition
workspaces and sensitive statistics use Float64 internally. No external
BLAS/LAPACK dependency is required.

## Linear algebra

```nim
import nimml

let a = full([12, 4], 0.1)
let b = full([12, 2], 0.2)
let qr = qrThin(a)             # q [12,4], r [4,4]
let sv = svdThin(a)            # u [12,4], s [4], vt [4,4]
let x = leastSquares(a, b)     # [4,2], minimum norm for this rank deficiency
let xsv = leastSquares(a, b, lsSVD, rcond=1e-8)
```

- Householder thin QR works with tall, wide, empty and rank-deficient
  matrices. It is not column-pivoted. Independent trailing columns can
  use the current execution context; their inner reductions are ordered.
- Direct one-sided Jacobi SVD returns sorted singular values and thin
  orthonormal factors, including deterministic null-space completion.
  It does not form the normal equations. This is a reference dense SVD,
  not a randomized/truncated or high-performance LAPACK implementation.
- `leastSquares` accepts a vector or multiple RHS columns. Auto tries
  QR for tall matrices and falls back to SVD for rank deficiency or
  underdetermined systems. The QR diagonal ratio is a rank heuristic,
  not an exact singular-value cutoff. For explicit spectral truncation
  choose `lsSVD`; directions below the internal FP64 relative floor
  (about 1e-15 in singular-value ratio) are already treated as zero.
  Explicit `lsQR` rejects a detected rank deficiency.
- `solve` and `luSolve` also accept matrix RHS and apply the full pivot permutation before forward substitution; LU retains its original
  pivot threshold. `eigh` uses a relative Frobenius off-diagonal tolerance
  and checks symmetry. Neither Jacobi implementation returns silently
  unconverged factors. Results outside finite Float32 are rejected by
  the new decompositions/eigensolver.

## Regression and PCA

```nim
let features = full([16, 3], 0.1)
let targets = full([16, 1], 0.2)
let model = fitLinearRegression(features, targets, ridge=0.01)
let stable = fitLinearRegression(features, targets, solver=lrSVD)
let reduced = fitPCA(features, 2, solver=pcaAuto)
let z = pcaTransform(reduced, features)
let recovered = pcaInverse(reduced, z)
```

`lrAuto` retains GEMM/normal equations only for ordinary, safely scaled
problems whose computed Gram matrix passes a conservative conditioning
check (bound or estimate <= 256). Otherwise it uses QR/SVD. This is a
heuristic, not a proof of the condition number of the original design.
Use `lrQR` or `lrSVD` to skip normal equations; `lrNormalEquations`
explicitly selects the historical solver. Ridge regularizes the weights,
not the intercept; robust solvers use an augmented least-squares system.
Logistic regression reuses work buffers and fuses its gradient/loss
loop, including a finite sigmoid calculation for very negative logits.

PCA defaults to covariance/eigh for tall matrices and thin SVD for wide
matrices when k <= min(N,D). `pcaCovariance` retains up to D axes;
`pcaSVD` requires k <= min(N,D). Centering and variance rescaling are
done in Float64, with a precise center retained inside fitted PCA.
The public mean is still Float32; modifying it explicitly overrides its
corresponding internal center. Eigenvector signs and rotated bases within
degenerate eigenspaces are not a stable external representation. Test
reconstruction and explained variance instead.

CART feature selection and random-forest fitting/prediction use the
existing thread budget. Forest bootstrap draws and per-tree seeds stay in
historical order; workspaces are bounded by the number of active workers.
Tree/threshold/vote tie-breaking remains unchanged. Model nodes must not
be mutated concurrently with predictions.

## Data preparation and evaluation

```nim
let ds = tensorDataset(features, targets)
for (train, test) in kFoldSplits(ds, 4, newRng(42)):
  let params = fitStandardize(train)
  let trainScaled = mapped(train, standardizeTransform(params))
  let testScaled = mapped(test, standardizeTransform(params))
  # Fit only on trainScaled, evaluate on testScaled.
  discard trainScaled
  discard testScaled

let r2: Metric = metricR2()
r2.update(targets, targets, targets.shape[0])
echo r2.result
```

K-fold partitions are balanced (sizes differ by at most one), optionally
shuffled by the supplied RNG; the default is sequential. Each sample is
held out exactly once. These are index-based views, not stratified/grouped
or time-series splits. Fit transformations within each training fold to
avoid leakage. Standardization uses Welford's Float64 moments in one pass
over the dataset; the historical near-constant-feature scale of one is
retained. Min-max scaling uses a Float64 span and handles constant
large-offset features.

`metricR2` keeps the public `MeanMetric` return type, but accumulates the
global target variance and residual sum of squares. A generic batch weight
is intentionally ignored; every tensor element counts once. For the old
mean-of-batch-scores behavior use `metricMean("r2", r2score)`. For constant
targets, perfect predictions score 1 and imperfect predictions 0.
Confusion-derived metrics reject invalid class labels rather than indexing
out of bounds. Classification labels are still integer class IDs.

## Validation

`tests/test_classic_numerics.nim` covers analytic and reconstruction
oracles, scale extremes, strided input, rank deficiency, multi-RHS,
deterministic forest structure and RNG parity, global metrics, partition
coverage and preprocessing. It is registered in the portable, SIMD,
bounds and sanitizer test tasks. Run `nimble benchClassicNumerics` for the
fixed-seed CPU workload suite. See [CPU profiling](CPU_PROFILING.md).
