# Independent machine-learning oracle campaign

The original QA-only branch was prepared against NimML PR #100, head
`1e272c6fd50a59dc55212be8c39e1dab89e0b96d`. It changes no production code,
no existing test, and no existing GitHub Actions workflow. The extra campaign
can run separately from the PR under review, including on an Omnitest host.
Lot 16 integrates that branch and adds exact clustering reference cases.
Lot 17 adds anomaly detection and feature-selection cases.
Lot 18 adds exact and randomized projection references.
Lot 19 adds empirical MI and mRMR selection references.
Lots 20–24 add scalable projections, online learning, regularized regression,
incremental statistics and regularized logistic classification.
Lot 25 adds weighted dense/CSR penalized regression and classification.
Lot 26 adds weighted evaluation, preprocessing and model-selection workflows.
Lot 27 adds CSR-native preprocessing, estimators and evaluation workflows.
Lot 28 adds weighted trees, forests and first-order gradient boosting.
Lot 29 adds weighted Gaussian/multinomial Naive Bayes and linear/RBF squared-hinge SVM.
Lot 30 adds weighted mergeable standardization and incremental Gaussian/multinomial NB.
Lot 31 adds weighted nearest neighbors and Lloyd centroid clustering.
Lot 32 adds weighted online SGD and mini-batch KMeans with per-update reference states.

Lot 33 reuses the supervised cases from Lot 32 for CSR. It checks the
encoded model after every batch against the dense reference path and
compares sparse predictions and probabilities to the independent fixtures.

Lot 34 extends the existing independent weighted online clustering cases to CSR,
including exact per-batch checkpoint comparison and sparse query labels/inertia.

Lot 35 extends the weighted online reference cases to resumable identity pipelines,
checking predictions and exact checkpoint continuation without replacing the frozen references.

Lot 36 adds direct regressions for declared but absent weighted incremental NB
classes, consistent pipeline shape contracts and multicore CSR clustering;
the independent frozen corpus is unchanged.

## Corpus and oracle conventions

The twenty-one small JSON datasets in `tests/fixtures/independent_oracles/` are
self-contained. All feature inputs are rounded to the binary32 values NimML
actually receives. References are calculated in binary64, then checked against
NimML with explicit absolute/relative tolerances. An input fingerprint manifest
is checked before each run. Expected results are never recalculated by NimML.

| File | Cases | Independent references |
|---|---:|---|
| evaluation.json | 7 | sklearn confusion, precision/recall/F1 and ROC/AP; NumPy stable top-k, Brier and reliability; SciPy log-sum-exp and BFGS penalized Platt; sklearn isotonic |
| numerics.json | 8 | NumPy lstsq with appended unpenalized intercept, ridge via augmented least squares, sklearn full-SVD PCA projection and explained variance |
| estimators.json | 6 | sklearn multinomial/Gaussian NB, KNN regression/classification, KMeans (co-membership and inertia), TimeSeriesSplit + StandardScaler/Ridge, Iris |
| neural.json | 6 | NumPy dense forward/chain-rule gradients for identity/ReLU/sigmoid/tanh; direct NCHW cross-correlation with analytical input/weight/bias gradients, rectangular stride/padding and 3x3 kernels |
| clustering.json | 3 | sklearn DBSCAN, silhouette, Davies–Bouldin, adjusted Rand, normalized mutual information; SciPy single/complete/average/Ward linkage and cuts |
| anomaly_selection.json | 4 | sklearn LOF train/novelty, Isolation Forest ranking on synthetic anomalies (different RNG), NumPy variance, sklearn regression/ANOVA effect sizes |
| projections.json | 4 | sklearn KernelPCA centered train/query Gram and spectrum, analytical RBF and linear Gram with sklearn randomized feature-map quality references |
| multivariate_selection.json | 5 | SciPy rankdata and NumPy binning, sklearn contingency mutual information and independent full-pair greedy mRMR |
| scalable_projections.json | 6 | NumPy batch covariance PCA, independently constructed Nyström kernel maps |
| online_learning.json | 6 | NumPy explicit mini-batch updates, deterministic clustering updates |
| regularized_regression.json | 7 | sklearn Lasso/ElasticNet and NumPy direct ridge solve |
| incremental_statistics.json | 6 | NumPy batch statistics, sklearn multinomial NB and log-domain Gaussian NB |
| regularized_logistic.json | 8 | sklearn SAGA and independent KKT verification |
| weighted_linear.json | 11 | weighted sklearn Lasso/ElasticNet/SAGA, NumPy weighted ridge, independent KKT checks; both native dense and CSR training/prediction |
| weighted_evaluation.json | 9 | weighted metrics, sklearn weighted confusion/ROC/AP and Elastic Net/StandardScaler, NumPy calibration reliability and independent fold references |
| sparse_workflows.json | 7 | sklearn/SciPy sparse scaling, normalization, variance, weighted Elastic Net folds and KKT-certified logistic, Multinomial NB |
| weighted_ensembles.json | 8 | sklearn weighted CART, independent NumPy exhaustive SSE split search and SciPy softmax residual boosting |
| weighted_nb_svm.json | 11 | NumPy/sklearn weighted Gaussian and multinomial NB, exact active-set dual SVM with independent KKT certificates and sklearn primal linear SVM cross-check |
| weighted_incremental.json | 12 | independent FP64 batch moments (math.fsum/NumPy), sklearn weighted StandardScaler/Gaussian NB and multinomial batch and partial_fit; fragmented/resumed/merged states |
| weighted_neighbors.json | 13 | NumPy/math.fsum full-sort weighted KNN and Lloyd; sklearn unit-weight KNN and weighted Lloyd, large offsets, ties, capped iterations |
| weighted_online_learning.json | 13 | NumPy/math.fsum weighted mean-gradient steps and historical assignment sums, sklearn weighted MiniBatchKMeans partial_fit, exact per-batch states and resumes |
| **Total** | **160** | |

The regression and PCA cases include rank deficiency, underdetermination,
strong regularization, noise, anisotropy, and large offsets. Evaluation includes
explicit unsorted class IDs, missing classes, ties, extreme logits, constant and
reversed calibration scores. The temporal case uses a 3-row gap and 24-row
rolling train window with a distribution shift; expected OOF predictions and
fold scores come from an independent sklearn pipeline. The KNN query is repeated
400 times to exercise larger parallel work without bloating the fixtures.

- Missing ranking metrics are represented as JSON null, and flags are tested.
  Tie rules are explicit; no direct sklearn top-k call with a different tie rule.
- The multiclass Brier score sums squared error across the classes, matching
  NimML's public convention. The logit NLL reference uses SciPy logsumexp.
- PCA eigenvector signs are arbitrary: compare reconstruction and spectrum,
  not individual signs. Large offset reconstruction is checked at local F32
  representability; regression uses the minimum-norm *augmented* intercept
  contract rather than a differently centered pseudoinverse.
- KMeans is nonconvex; compare best co-membership/inertia over eight fixed
  NimML restarts against sklearn on clearly separated clusters. This is not
  a claim of identical initialization or universal clustering quality.
- Dense and CNN gradients use independently generated upstream cotangents
  and analytical formulas, not self-comparison or finite differences of NimML.
  Convolutions compare auto, direct, im2col, fused and applicable Winograd modes.
- Kernel PCA compares spectra and train/query Gram, including tiny gamma and
  large linear offsets; random projections and Fourier features compare bounded
  Gram approximation error, not identical draws across RNG implementations.
- MI and mRMR compare empirical relevance, selected columns and persistence
  with independently binned sklearn contingency tables and a full pairwise
  reference (classification, regression, ties, high offsets and redundancy).
- Artifact round trips are checked against the same external predictions.
- Iris: sklearn's bundled Fisher Iris dataset; 120 train rows and 30 held-out
  rows (every fifth row), fixed split, class IDs remapped.
- Diabetes: sklearn's bundled Efron et al. (2004), *Least Angle Regression*
  benchmark, a bounded 160/24 train/query subset, with standardization fit on
  the 160 training rows only (load_diabetes(scaled=False)), used only to compare numerical
  ridge predictions, not for clinical use or a model-quality claim.
  Source: <https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html>.
  No identifying data or private data; the generator reads the local public
  benchmark copies shipped with sklearn rather than downloading a dataset.

The corpus is finite and primarily small; it is not a general accuracy
guarantee, a real-time throughput benchmark, or full property-based fuzzing.
Running a four-thread context does not guarantee every small kernel fans out.
There are no new CUDA, distributed, LLM or architecture-specific comparisons.

## Run without Python

From repository root, with Nim 2.4.0, GCC, bash, and GNU sha256sum:

```bash
bash tools/run_independent_oracles.sh release all
bash tools/run_independent_oracles.sh bounds all
bash tools/run_independent_oracles.sh sanitize all
```

The runner uses the repository's existing supported sanitizer flags (including
its existing Nim-specific UBSan null exclusion and leak-detection setting).
Override the compiler via `NIM=/path/to/nim`; `NIMML_QA_PARALLEL_BUILD`
defaults to 4. Each profile has a separate build directory. Select
`evaluation`, `numerics`, `estimators` `neural` `clustering` `anomaly_selection` `projections`, `multivariate_selection`, `scalable_projections`, `online_learning`,
`regularized_regression`, `incremental_statistics`, `regularized_logistic` or
`weighted_linear`, `weighted_evaluation`, `sparse_workflows`, `weighted_ensembles`, `weighted_nb_svm`, `weighted_incremental` `weighted_neighbors` or `weighted_online_learning` in place of `all`
to run only that category. Each successful case prints its name, thread
budget and backend. Any assertion or compilation failure exits nonzero.

Each profile checks the 160 cases in three contexts: scalar 1 thread,
scalar 4 threads, automatic ISA 4 threads. The source does not infer a
particular ISA merely from the automatic backend. A successful local x86
run does not imply a native ARM64 qualification; rerun the same corpus
on ARM64 through Omnitest to establish that.

## Regeneration (optional)

Only fixture regeneration requires Python and scientific packages; running the
campaign does not. Dependency versions and seed are recorded in each JSON.
Use the same versions and a single BLAS thread for reproducible generation.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/generate_independent_oracles.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/generate_weighted_linear_oracles.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/generate_weighted_evaluation_oracles.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/generate_sparse_workflow_oracles.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/generate_weighted_ensemble_oracles.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/generate_weighted_nb_svm_oracles.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/generate_weighted_incremental_oracles.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/generate_weighted_neighbors_oracles.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/generate_weighted_online_oracles.py
sha256sum -c tests/fixtures/independent_oracles/SHA256SUMS
```

Treat a changed checksum as an explicit review event. Do not silently update
expected values to accommodate NimML. For intentional new cases or a reviewed
oracle/version change, regenerate, inspect and commit the fixture manifest
and new provenance together. Exact regenerated bytes are verified locally
with the recorded dependencies; different CPU, library versions or BLAS
implementations may differ. The frozen fixtures, not a local regeneration,
are the test inputs.

## Omnitest structured proofs (lot 37)

The operator selects local `proof_depth 3`; cards cannot elevate this setting.
The oracle runner deposits the actual per-case check counts, numeric comparison
counts and maximum finite absolute error/tolerance ratio in level 2, along
with profile/category and status. Level 3 adds the actual/reference numeric
comparisons (including tolerances), the frozen fixture checksum manifest and
public toolchain/revision provenance. Nonfinite values are represented in CSV
as textual numeric tokens; an error ratio is only accumulated when finite and
the tolerance is positive. A failed assertion emits the incomplete case with
status failed; a process crash can truncate the last record. Use the actual
command status and evidence manifest, not just the presence of files.
No private logs, environment dump, or raw checkout is copied.
