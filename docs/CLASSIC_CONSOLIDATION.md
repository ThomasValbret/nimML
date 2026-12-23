# Classical ML consolidation — lot 36

Audit baseline: main merge commit `86ae78438bafaf4ad82f778adc5dabb3c9b87253`
(lot 35). Its push and PR workflows each passed six jobs; Omnitest 1521 passed
the three independent-oracle profiles on the exact lot 35 head. This is
a bounded source review and qualification plan, not an exhaustive audit or
a certification of every estimator.

## Capability and API map

| Need | API family | Constraints / evidence |
|---|---|---|
| Dense scalar regression / classification | Linear, logistic, regularized, NB, KNN, trees, forests, SVM, boosting | Weighted methods have explicit separate overloads; use signed integral class IDs where supported |
| Clustering / novelty | KMeans, weighted KMeans, DBSCAN, agglomerative, Isolation Forest, LOF | Weighted mini-batch KMeans is resumable; not Lloyd KMeans |
| Projection / selection | PCA, streaming PCA, kernel PCA, Nyström, random projections, RFF, MI/mRMR, embedded selectors | Some projections are dense-only; do not imply sparse support |
| Dense fitted inference | pipeline / weightedPipeline / persistent variants | Transform fitted only on training split; custom callbacks not persistable |
| CSR fitted inference | sparsePipeline / fitSparsePipeline | Native CSR subset; no centering; probability factories require explicit vocabulary |
| Dense/CSR incremental training | IncrementalPipeline | Identity or calibrated frozen MaxAbs; dense centered standardization; Gaussian NB dense only; no automatic cursor persistence |
| Evaluation | classic_metrics, multiclass_metrics, weighted_metrics, clustering_metrics | Explicit label/probability shapes and weights; nonlinear fold-score means are not pooled OOF |
| Model selection | model_selection / sparse_model_selection | Grid/random/nested and explicit temporal/grouped folds; no implicit global preprocessing |
| Persistence | saveClassicModel / loadClassicModel | Typed whitelist, checksum, budgets, atomic publication; tags 1–46 stable |

All three pipeline families now expose `pipelineInputWidth` and
`pipelineFeatureWidth`. The latter may differ for feature selection.
Use the fitted inference APIs for repeated prediction, and
`IncrementalPipeline` only when continuing updates is required.

## Confirmed source findings and changes

1. **Fixed class vocabulary lost in weighted incremental NB factories.**
   Dense Gaussian/multinomial (ordinary and persistent factories) and CSR
   weighted incremental multinomial passed no declared classes to fit,
   then compared the inferred vocabulary with the requested vocabulary.
   A valid fold missing a class could fail. Forward the explicit classes
   to fit; absent classes retain zero posterior mass. No change to inferred
   vocabulary when none is provided. Test all five routes and serialization.
2. **Dense callback output mismatch.** Dense fitted pipelines accepted
   [N,0] where the CSR contract rejects it. Align validation; tests exercise
   both callback forms, and width introspection.
3. **Identity transform validation.** Public incremental identity transform
   previously returned dense values without checking finite values or budget;
   validate without changing the returned view. Strided validation may need
   a contiguous temporary. CSR is canonical; negative budgets are rejected.
   A checksum-valid malformed MaxAbs artifact with a non-Float32 scale
   is rejected before use. Tests cover strided values, zero/nonfinite data,
   small budgets and malformed payload.
4. **CSR mini-batch KMeans assignment serial bottleneck.** Assign independent
   rows via the execution-context pool. Compute the zero-row assignment
   once outside worker execution. Each distance still follows the exact
   ordered coordinate arithmetic; accumulation and publication remain
   unchanged. Regression checks 1/2/4 threads, full encoded dense/CSR states,
   labels and weighted inertia on a workload crossing the pool threshold.
   Worst-case O(NKD) arithmetic remains. No claimed acceleration without data.

## Reproducible measurement

Run from the candidate checkout with Nim 2.4:

```bash
bash tools/run_classic_audit.sh
# Optional: NIMML_CLASSIC_BENCH_REPS=7 bash tools/run_classic_audit.sh /tmp/candidate
```

The benchmark uses two fixed synthetic workloads, dense and CSR, scalar
execution with 1 and 4 threads, a warmup and five timed repetitions.
It separates training, prediction and encode/decode timings, checks
deterministic artifact/prediction digests across configurations, and
records compiler, revision, CPU and peak RSS (GNU time if available).
Input creation and digest calculation are outside measured time; codec time
includes exact re-encoding validation. RSS covers the whole separate process,
all three workload families, input construction, warmups and allocator behavior;
the dense case also retains the small CSR source. No claim of isolated
per-estimator peak memory or allocator bytes. Results are raw CSV in
`build/classic-audit/`. Preserve these files from the testing host;
Omnitest's published summary may contain only command statuses and durations.

For a before/after comparison, copy the identical benchmark source and
script to a separate checkout of the baseline and run on the same host,
compiler, affinity and load, alternating process order. Width introspection
is not required by the benchmark; both revisions expose the training APIs.
Compare per-case medians, raw dispersion and RSS, not a single run.
External sklearn/PyTorch speed comparison is reserved for lot 48; the
independent frozen reference fixtures remain the correctness evidence.
There is no timing-based merge gate on shared runners.

## Known limitations and next work

- Sparse KMeans still sweeps all coordinates for nonzero rows: a norm/dot
  shortcut needs a cancellation-aware design and a separate parity proof.
- Sparse online SGD scatter and cluster updates still have serial sections;
  no general speed/linear scaling claim.
- Fixed transformations, not adaptive streaming preprocessing. External
  data cursor and dataset order remain caller-owned.
- Separate model-family contracts and several historically different
  unweighted/weighted conventions remain; maintain compatibility, do not
  unify merely by renaming or changing statistics.
- Per-stage memory budgets are not a cumulative peak guarantee; ordinary
  Nim allocations are not all tracked by the execution context.
- Classic model coverage is substantial but not exhaustive; no guarantee
  of arbitrary third-party estimator equivalence. General fuzzing,
  exact external package interoperability, large real data benchmarks
  and platform qualification beyond Linux x86/ARM are not complete.

The next development focus is lot 37: canonical neural Parameter identity,
gradient accumulation and optimizer ownership. This document and the
candidate changes need six CI jobs, direct regressions and full independent
oracles before merge. Benchmark numbers remain unmeasured until execution.

## Omnitest proof producer (lot 37)

The local operator has selected depth 3 for NimML. The benchmark now deposits
level-2 per-configuration medians, sample counts, status and RSS data (a
header-only RSS file means neither GNU time nor the Linux VmHWM fallback provided measurements). Level 3
adds raw benchmark samples and public compiler/CPU/revision provenance.
The script preserves the actual test exit code and attempts to deposit
explicitly generated partial results even on failure. No retroactive change
to sealed results. Check `evidence/manifest.json` on every new run and verify
its source revision before comparing metrics. Use the raw sample hashes as
strings, never floating-point numbers.

RSS collection uses GNU time when available, otherwise Linux `/proc/self/status`
`VmHWM` in the benchmark process itself. Missing measurements are never replaced
with zero; a header-only file is not evidence of memory usage.
