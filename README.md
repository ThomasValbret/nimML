<img src="https://raw.githubusercontent.com/ThomasValbret/ThomasValbret/4230ac3aebfb220a2c186a7b709fa870a9024b19/nimml.webp" width="100%" alt="Matrix engine">

# NimML

[Quick start](#quick-start) · [CPU profiling](#cpu-profiling) · [Optional GPU](docs/GPU_OPENCL.md) · [Scope](#scope) · [Capability inventory](docs/CAPABILITIES.md)

General-purpose, native CPU-first machine learning in Nim (2.4+): tensor operations, classical learning, neural-network training and inference, including (but not limited to) language models. Standalone extraction from nimblue; no mandatory external runtime or Python dependency. MIT license.

**Naming:** the repository / Nimble package is **`nimml`** (`import nimml`). “nimLM” in project notes refers to the language-model oriented scope of the same library, not a separate package.

## Quick start

```sh
nimble test
# Only on an x86 CPU supporting AVX2 and FMA:
# Separate whole-binary ISA qualification with -mavx2/-mfma;
# normal builds use runtime dispatch.
nimble testSimd
nimble demos
nimble install
```

```nim
import nimml
let a = ones([2, 3])
let b = ones([3, 4])
let c = zeros([2, 4])
matmul(c, a, b)
```

For complete, runnable public-API workflows (classical ML, neural training and
language models), see [end-to-end workflows](docs/PUBLIC_WORKFLOWS.md).

## Optional GPU execution

`import nimml/gpu` enables an explicit Linux OpenCL FP32 backend: owned device
buffers, CPU/device transfers, elementwise operations, GEMM and Dense inference.
The ordinary CPU facade remains independent of OpenCL. There is no implicit CPU
fallback and no GPU autograd or high-level `fit` support yet. See the
[scope, example and qualification levels](docs/GPU_OPENCL.md); a PoCL CPU test
must not be interpreted as physical GPU qualification or a speed claim.

## External CPU benchmarks

See [CPU comparison with external ML libraries](docs/CPU_EXTERNAL_BENCHMARK.md)
for reproducible, numerical-oracle-gated comparisons with NumPy,
scikit-learn and CPU PyTorch. The separate campaign records actual timings
and process peak RSS; no speed claim is made without completed receipts.

## CPU profiling

`nimble benchModels` measures full Transformer, MoE, SSM and VAE workloads.
Use `profileCpuThreads` and `withProfiledThreads` to choose workload-specific
thread budgets without changing the default behaviour or recreating a model's
state. See [CPU profiling](docs/CPU_PROFILING.md) and [multicore](docs/MULTICORE.md).

## Multi-session generation

Use the opt-in [generation scheduler](docs/GENERATION_SCHEDULER.md) for
bounded FIFO KV admission, round-robin decoding, optional chunked prefill
(`prefillChunkSize`), and independent request completion/cancellation on a
shared model. Existing single-session and
explicit batch APIs remain unchanged.

## Scope

Float32 tensors with a safe public view API and an explicit expert path (`docs/TENSOR_SAFETY.md`), strided views, GEMM and linear algebra, dynamic autograd, conventional neural layers (including BatchNorm1D and classic Embedding), optimizers, data loaders, metrics and classical ML. High-level training in the core (`configure`, `fit` / `evaluate` / `predict`, callbacks, interchangeable metrics, model save/load) with direct access to layers, gradients and kernels. Transformer sequence layers, MHA/GQA/MQA, RoPE/ALiBi, GPT-like, encoder classifier and encoder-decoder, KV caching, BPE/WordPiece, reference INT4/INT8 projections, local F32 SafeTensors subset.

For dense QR/SVD, robust regression, PCA, deterministic multicore forests and data validation, see [classical numerics](docs/CLASSIC_NUMERICS.md). For estimator pipelines, stratified/grouped validation, ranking metrics, CSR sparse matrices and multinomial Naive Bayes, see [classical workflows](docs/CLASSIC_WORKFLOWS.md). For dense/CSR linear SVM, bounded exact RBF SVM, gradient boosting and held-out temperature scaling, see [supervised learning](docs/SUPERVISED_ENSEMBLES.md). For versioned inference artifacts (classic estimators, transforms and explicit persistent pipelines), see [classic persistence](docs/CLASSIC_PERSISTENCE.md). For multiclass evaluation, binary calibration, temporal validation and grid/random/nested model selection, see [model evaluation](docs/MODEL_EVALUATION.md). For DBSCAN, hierarchical clustering, silhouette, Davies–Bouldin, ARI and NMI, see [unsupervised clustering](docs/UNSUPERVISED_CLUSTERING.md). For Isolation Forest, Local Outlier Factor and train-only feature selection, see [anomaly detection and feature selection](docs/ANOMALY_FEATURE_SELECTION.md). For exact Kernel PCA, Gaussian/Achlioptas projections and random Fourier features, see [nonlinear projections](docs/NONLINEAR_PROJECTIONS.md). For streaming covariance PCA and landmark Nyström maps, see [scalable projections](docs/SCALABLE_PROJECTIONS.md). For nonlinear relevance and redundancy-aware selection, see [mutual information and mRMR](docs/MULTIVARIATE_SELECTION.md). For resumable mini-batch regression, multiclass classification and K-means, see [online learning](docs/ONLINE_LEARNING.md). For weighted dense/CSR Lasso, Elastic Net and embedded regression feature selection, see [regularized regression](docs/REGULARIZED_REGRESSION.md). For mergeable standardization and resumable Gaussian/multinomial Naive Bayes (including CSR), see [incremental statistics](docs/INCREMENTAL_STATISTICS.md). For weighted dense/CSR L1/Elastic Net binary and multinomial classifiers and embedded classification selection, see [regularized logistic classification](docs/REGULARIZED_LOGISTIC.md). For weighted evaluation, preprocessing, cross-validation, model selection and persistence, see [weighted workflows](docs/WEIGHTED_EVALUATION.md). For CSR-native transformations, pipelines, cross-validation, model selection and persistence, see [sparse workflows](docs/SPARSE_WORKFLOWS.md). For sample-weighted CART, forests and gradient boosting, see [weighted ensembles](docs/WEIGHTED_ENSEMBLES.md). For weighted Naive Bayes and SVM, see [weighted NB and SVM](docs/WEIGHTED_NB_SVM.md). For raw-weight resumable standardization and Naive Bayes, see [weighted incremental statistics](docs/WEIGHTED_INCREMENTAL.md). For weighted KNN classification/regression and weighted Lloyd clustering, see [weighted neighbors](docs/WEIGHTED_NEIGHBORS.md). For weighted resumable dense/CSR SGD and mini-batch cluster learning, see [weighted online learning](docs/WEIGHTED_ONLINE_LEARNING.md).

For calibration/freeze and resumable dense/CSR training pipelines, see [incremental pipelines](docs/INCREMENTAL_PIPELINES.md).

For the classical API map, final consolidation findings and reproducible benchmark, see [classic consolidation](docs/CLASSIC_CONSOLIDATION.md).

Research-only methods belong under `src/nimml/experimental/` (conventions in that folder’s README); they are not re-exported by `import nimml`.

The imported code is not a guarantee of production readiness. See [provenance](docs/PROVENANCE.md), [roadmap](docs/ROADMAP.md) and the Actions tab. Full model quantization and broader checkpoint interoperability remain open. No benchmark or portability claim without measured results.
