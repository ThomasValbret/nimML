# Weighted Naive Bayes and squared-hinge SVM

This lot adds sample-weight overloads to existing standalone classifiers
and weighted dense pipeline factories. Multinomial NB and linear SVM
also accept weights in the existing native CSR pipeline. All original
unweighted fitting signatures are retained.

```nim
import nimml

let gn = fitGaussianNB(x, y, sampleWeight=weights, smoothing=1e-6'f32)
echo gn.classes, predictGaussianProba(gn, query)

let mn = fitMultinomialNB(toCSR(counts), labels, sampleWeight=weights, alpha=0.5)
echo classes(mn), predictMultinomialProba(mn, toCSR(queryCounts))

let svm = fitLinearSVM(toCSR(x), y, sampleWeight=weights,
    cost=1.0, tol=1e-6, maxEpochs=10000)
echo svmDiagnostics(svm), decisionLinearSVM(svm, toCSR(query))

let radial = fitKernelSVM(x, y, sampleWeight=weights, gamma=0.5,
    maxKernelBytes=32*1024*1024)
```

Weights are finite nonnegative Float32 [N] or [N,1] with positive total
mass. Every feature and label is validated, even on zero-mass rows.
Zero-mass rows do not fit counts, moments, priors, cost, classes or
support vectors. NB may fit a single positive-mass class; SVM needs
at least two. Class IDs must be exactly representable finite integers;
probability/margin columns follow sorted positive-mass classes.

## Gaussian NB

The weighted overload computes the population variance
`sum(w*(x-mu)^2)/sum(w)`, with weighted class mean and prior.
`smoothing` is an absolute positive additive variance floor, not
scikit-learn's global relative variance smoothing. Explicit positive
unit weights consequently use population variance, whereas the old
unweighted fit retains its historical sample variance denominator.
Rescaling all sample weights by the same positive constant leaves these
statistics unchanged up to input rounding.

Independent class/feature moments use compensated FP64 sums and a second
centered pass, with column/class parallelism under the execution context.
Fitted means/variances remain Float32 in the existing model layout;
unrepresentable moments raise rather than produce corrupt state.
The dense prediction code now accumulates FP64 log likelihoods and
provides stable softmax via `predictGaussianProba`. This also fixes
overflow of squared Float32 residuals in old model prediction; close
decision ties can resolve differently due to improved arithmetic.
No CSR Gaussian fit is introduced: use dense Gaussian or CSR multinomial.

## Multinomial NB

Raw frequency weights multiply nonnegative feature/token counts and
class masses. The smoothing pseudo-count `alpha>0` is absolute,
so rescaling all weights **changes** the smoothing balance (unlike
Gaussian NB). Integer weights give the same objective as repeating rows.
The solver never materializes a dense CSR feature matrix; the learned
class-feature log probabilities are inherently dense. All-zero rows
contribute to the class prior but not feature counts.

## SVM

The existing L2 squared-hinge objective becomes

```
0.5 * ||theta||^2 + C * sum_i w_i * max(0, 1-y_i*f(x_i))^2
```

The regularized constant feature `biasScale` is part of theta;
zero disables it. The dual diagonal is `1/(2*C*w_i)` for positive
mass, computed as the existing reciprocal cost divided by weight.
Zero-mass coordinates are omitted; nonrepresentable dual costs raise.
Raw weights are intentional: multiplying all weights by k equals
multiplying C by k (no internal mass normalization). With all unit
weights, the coordinate schedule and diagnostics coincide with the
original unweighted solver. Multiclass uses one-vs-rest.

Dense and CSR linear solvers share the coordinate descent; CSR only
visits stored features. RBF remains exact dense, compacts positive-mass
rows before allocating the Gram, caps that Gram at `maxKernelBytes`,
and retains only support vectors. No implicit sparse-to-dense kernel
or objective change. Standalone models return diagnostics even if the
iteration cap is reached; weighted pipeline factories instead reject
nonconvergence. Margins are not probabilities. This is not a standard
unregularized-intercept C-SVC.

## Pipelines and persistence

- `weightedGaussianNBEstimator`, `weightedMultinomialNBEstimator`,
  `weightedLinearSVMEstimator`, `weightedKernelSVMEstimator` and their
  corresponding `persistentWeighted...Estimator` factories work with
  the weighted dense pipeline, CV and model-selection APIs.
- For probability mode, pass explicit sorted `classOrder`; each
  fold must match that order using positive-mass rows. The Gaussian
  and multinomial standalone probability outputs are serializable.
- Existing `sparseMultinomialNBEstimator` and `sparseLinearSVMEstimator`
  accept weight tensors through `fitSparsePipeline` and the weighted
  sparse CV/OOF/search APIs. Lot 30 extends incremental multinomial separately
  (see [weighted incremental statistics](WEIGHTED_INCREMENTAL.md)).
- No training weights are serialized. Standalone tags/payloads and
  existing label-mode pipeline encodings stay unchanged. New dense
  persistent NB probability mode uses the existing mode flag, newly
  allowed for those tags; readers predating this lot reject that new
  mode rather than silently treating probability outputs as labels.
- This lot does not introduce weighted KNN, unsupervised estimators or CSR
  RBF SVM. Weighted incremental NB is covered by the subsequent
  [incremental statistics](WEIGHTED_INCREMENTAL.md) lot.

## Tests

`tests/test_weighted_nb_svm.nim` covers analytic NB moments/counts,
noncontiguous views, extreme ratios and overflow, integer repetition,
SVM analytic optima, unit-weight parity, Gram cap, invalid input,
pipeline persistence, CV/OOF, nonconvergence and multicore determinism.

```bash
bash tools/run_independent_oracles.sh release weighted_nb_svm
bash tools/run_independent_oracles.sh bounds weighted_nb_svm
bash tools/run_independent_oracles.sh sanitize weighted_nb_svm
```

Frozen references use NumPy compensated population moments cross-checked
with weighted sklearn GaussianNB, sklearn multinomial NB on CSR, and
independent exhaustive active-set solves of small strictly convex SVM
dual problems with projected KKT certificates. Linear margins are also
cross-checked against the separate sklearn primal solver.
