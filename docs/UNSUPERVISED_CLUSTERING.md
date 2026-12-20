# Unsupervised clustering

All functions are available via `import nimml`. Inputs are finite dense
Float32 feature matrices [samples, features], including strided views.
Distances and statistics use FP64 direct coordinate differences. Scaling
features remains the caller's choice; no implicit standardization.

## Density-based clustering (DBSCAN)

```nim
import nimml
proc discover(X, Xnew: Tensor): seq[int] =
  let m = fitDBSCAN(X, eps=0.25, minSamples=5)
  echo m.labels
  echo m.coreIndices
  echo m.clusterCount
  saveClassicModel(m, "density.nimmlclassic")
  let restored = loadClassicModel("density.nimmlclassic", DBSCAN)
  restored.predictDBSCAN(Xnew)
```

- Euclidean closed-radius neighborhoods; the point itself counts toward
  minSamples. Arbitrary-shaped clusters, noise label -1, deterministic
  cluster IDs assigned in input order. Border points shared by two clusters
  belong to the first expanded cluster.
- Exact radius scans take worst-case O(N²D) time. Neighborhood counts are
  parallelized using the active execution context; expansion is sequential
  to preserve deterministic border assignment. No NxN adjacency matrix.
  Model stores copied core rows and integer assignments, O(ND) worst case.
- maxDistancePairs defaults to 50 million; fit conservatively requires
  budget >= 2*N*N even when early termination or sparse cores reduce work.
- predictDBSCAN is an explicit **out-of-sample extension**, not canonical
  DBSCAN refitting: nearest fitted core within eps, ties by original index,
  otherwise noise. Border predictions can differ from fitted assignments.
  Prediction has a separate N_query*N_core pair budget. All-noise and
  empty query cases are supported.

## Agglomerative clustering

```nim
proc hierarchy(X: Tensor): seq[int] =
  let tree = fitAgglomerative(X, linkage=linkageWard)
  echo tree.merges
  echo tree.cutDistance(2.0)
  tree.cutTree(3)
```

The exact dendrogram supports single, complete, average (UPGMA) and Ward
(Euclidean variance) linkage. Ward heights follow SciPy's convention.
Leaf node IDs are 0..N-1; internal nodes are N..2N-2 in merge order.
Each merge includes children, distance and cardinality. Ties use the
lexicographically earliest active slot pair (merged slot is the smaller).
Cuts number clusters by their first input leaf. The threshold is inclusive.

Distances are initialized in parallel, then updated with Lance–Williams
recurrences using a packed FP64 triangle. Cached row minima reduce repeated
scans, but worst-case time remains O(N³) and distance storage N(N-1)/2
Float64 values. The default `maxSamples=1024` and
`maxDistanceBytes=64*1024*1024` reject oversized requests; the byte limit
applies to the triangle, not total process RSS. There is no out-of-sample
prediction; this is a transductive hierarchy. Both clustering types can
round-trip through the typed classic persistence API (wire tags 20 and 21).

## Quality metrics

```nim
proc evaluate(X: Tensor; labels,truth: seq[int]) =
  echo silhouetteScore(X, labels, ignoreNoise=true)
  echo daviesBouldinScore(X, labels, ignoreNoise=true)
  echo adjustedRandIndex(truth, labels)
  echo normalizedMutualInfo(truth, labels)
```

- Silhouette is the mean of per-row coefficients. `silhouetteReport`
  includes original row indices and individual values; singletons produce
  zero. Streaming row distances use O(N) label storage plus O(K) per-worker
  scratch, parallelized with deterministic final reduction.
- Davies–Bouldin measures within-cluster scatter relative to separation;
  lower is better. Coincident centroids with nonzero combined scatter are
  undefined and rejected, while identical zero-scatter centroids give zero.
- Internal scores require 2..N-1 distinct clusters among retained rows.
  Noise (-1) is included by default; ignoreNoise explicitly excludes it.
  For external scores, all labels (including -1) are always included.
- Adjusted Rand and arithmetic-normalized mutual information compare
  partitions, independent of ID permutation. Sparse contingency tables avoid
  allocating K_true*K_pred cells; identical degenerate partitions score 1.
- Label tensors [N] or [N,1] with exact finite integer labels are supported,
  or pass native integer sequences to avoid Float32 ID representability limits.
- Pair budgets also apply to silhouette (N² retained rows) and
  Davies–Bouldin (K² centroid pairs).

## Verification

`tests/test_unsupervised_clustering.nim` is part of portable, SIMD, bounds
and sanitizer tasks. The independently frozen sklearn/SciPy references add
two moons, three blobs and irregular one-dimensional data; check exact DBSCAN
labels/core indices, four dendrograms, cuts, scores and artifact round trips
in the offline [oracle campaign](INDEPENDENT_ORACLE_CAMPAIGN.md).
These are bounded exact CPU implementations, not approximate spatial-index
DBSCAN, HDBSCAN, spectral clustering, GPU or distributed algorithms.
