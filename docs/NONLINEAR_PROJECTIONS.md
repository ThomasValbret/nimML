# Nonlinear and randomized projections

All three fitted transforms accept finite dense Float32 tensors [N,D], return
Float32 [N,K], own their fitted state, and support empty query batches. Kernel,
centering, eigensolve and dot products use Float64. They are exported by
`import nimml`, with no new runtime dependency.

## Exact Kernel PCA

```nim
import nimml

let m = fitKernelPCA(train, 3, kernel=kpRbf, gamma=0.25)
let trainEmbedding = m.kernelPcaTransform(train)
let queryEmbedding = m.kernelPcaTransform(query)
let spectrum = m.kernelPcaEigenvalues
```

The RBF kernel is exp(-gamma * squared Euclidean distance). Linear kernel
(`kpLinear`) is also supported. Kernel centering is fitted exclusively on
training rows: subtract the training column mean and the query row mean,
then add the training grand mean. The query mean is computed independently
for each row. Components are sorted by descending positive eigenvalue and
eigenvectors have canonical signs; degenerate eigenspaces are not unique.
Requests exceeding numerical rank are rejected, not padded. A relative
rank threshold defaults to 1e-10. An FP64 Jacobi solve (`eigh64`) preserves
the existing FP32 `eigh` contract. Anchoring the linear kernel and removing
the constant term of the RBF kernel improve numerical centering.

This implementation is exact and deliberately bounded: default 512 training
rows, 64 MiB conservative dense-matrix budget, 50 million kernel pairs,
80 eigensolver sweeps, and 500 million estimated kernel-feature operations.
These are explicit limits, not total process RSS or a wall-clock guarantee;
the eigensolve is serial O(N³) per sweep. Kernel construction and query
rows use the active execution context; query evaluation uses O(N) scratch
per worker, not a full query-by-training matrix. Fit keeps the training
features and normalized eigenvectors. `maxSamples`, `maxKernelBytes`,
`maxDistancePairs`, `maxSweeps`, `rankTolerance` and `maxWork` are tunable.
No inverse/preimage, sparse inputs, t-SNE or UMAP. For a separate uncentered Nyström feature map, see [scalable projections](SCALABLE_PROJECTIONS.md).

## Random projection and Fourier features

```nim
let p = newRandomProjection(width=32, components=8, kind=rpAchlioptas, seed=42)
let projected = p.randomProjectionTransform(query)
let f = newRandomFourierFeatures(width=32, components=256, gamma=0.1, seed=42)
let features = f.randomFourierTransform(query)
```

Gaussian weights have variance 1/K; Achlioptas weights are
±sqrt(3/K) with probability 1/6 each, and zero otherwise. The latter is
sparse in distribution but currently stored and evaluated densely.
Random Fourier frequencies use N(0,2 gamma), independent phases uniform
on [0,2π), and sqrt(2/K) cos(xW+b). Their dot products approximate an RBF
kernel, rather than computing exact PCA coordinates. `fitRandomProjection`
and `fitRandomFourierFeatures` are convenience wrappers using input width;
neither learns a data-dependent basis. Seeded local PCG state is independent
of the global RNG. Results preserve row order; random approximation quality
depends on K, data and seed. K may exceed D (feature expansion instead of
dimensionality reduction). Default weight budget is 1 million elements
and the transform work budget is 500 million estimated multiply terms.
The transform rejects invalid dimensions, nonfinite features and Float32
output overflow. Extremely large Fourier arguments can lose phase precision;
scale features appropriately and tune gamma on training/validation folds.

## Pipelines and serialization

```nim
let spec = persistentPipeline(
  [standardizeStep(), randomFourierStep(128, gamma=0.2, seed=42)],
  persistentLinearEstimator(ridge=0.01))
let m = fitPipeline(spec, train, targets)
saveClassicModel(m, "model.nimcml")
let restored = loadClassicModel("model.nimcml", FittedPipeline)
let predictions = restored.predict(query)
```

`kernelPcaStep`, `randomProjectionStep` and `randomFourierStep` are
available in ordinary and persistent pipelines with default resource limits.
Use direct fit/transform for custom limits. Wire tags 25–27 append to v1
without changing previous payloads. Old readers reject new transform tags.
External exhaustive case statements on the public PreprocessKind enum now
need to handle three additional variants. No change to Tensor or its alias.
