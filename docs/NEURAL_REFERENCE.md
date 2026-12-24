# Lot 41 — Independent neural qualification

## Previous lot

[Omnitest 1529](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261224T121923-c992895dd265cb85/report.md)
and 1528 both passed all 16 units at the exact lot 40 functional source.
The 1529 proof contains 77 files (34,364,433 bytes, depth 3). The three
release/bounds/sanitizer activation checkpoint receipts agree:
retained allocation 98,736 -> 65,824 B (-33.3%); forward peak
131,648 -> 115,192 B (-12.5%); entire training step peak stayed
197,472 B. These are context-accounted reservations, not RSS.
Replay improves retention, not necessarily maximum training memory.
The independent proof below is a correctness lot, not a memory optimization.

## Double-reference protocol

The frozen JSON is generated offline from analytical NumPy binary64 math,
using small exact dyadic binary32 operands. It is not a PyTorch-generated
fixture. The independent GitHub workflow **Neural reference (PyTorch)**
imports pinned CPU PyTorch 2.8.0 and verifies every frozen value with actual
PyTorch operators and autograd, including torch.optim.SGD. The workflow fails
if installation, execution, or agreement fails. No model downloads, GPU,
network calls from NimML, or torch dependency in the normal test path.
PyTorch is an additional reference, not a replacement for the existing
independent classical/NumPy/scikit-learn/SciPy fixtures.

- Five Dense chains: FP32, FP16, BF16, tied FP32/BF16 with frozen bias,
  tied FP16/FP32. ReLU, tanh, exact GELU. Compare output, input gradient,
  per-slot gradient (including duplicate owner), and actual SGD-updated
  weights. Run each with manual differentiation and Autograd, ordinary
  forward and automatic/1/2-layer checkpoint spans.
- Two LayerNorm cases: nonuniform gamma/beta, rank-3 input, constant row
  variance with nonzero epsilon. Manual and Autograd output/gradient.
- Two attention cases: ordinary multi-head and grouped-query causal
  sliding window with nonzero projection biases; dense and online
  with tile lengths 1 and 3. Compare output, input and Q/K/V/O
  parameter gradients independently.

Mixed precision is not equivalent to torch autocast. NimML's reduced operands
are rounded on forward (FP16/BF16) with FP32 master parameters and derivatives
through the stored rounded operands; PyTorch validation uses a straight-through
casting surrogate and float64 reference arithmetic. The fixture excludes
NaNs/infinities, zero-sized inputs, RoPE, ALiBi, padding and dropout. This
does not qualify Transformer blocks or arbitrary model architectures end to end.

9 frozen cases, 960 reference values; NimML exercises 50 variants and 5,340
numeric comparisons at 3e-5 absolute + 3e-5 relative tolerance.
PyTorch independently checks the 960 values using 2e-9 absolute + 2e-8 relative
tolerance. No tolerance adjustment from NimML observations.

## Reproduce

```bash
python tools/neural_reference.py --generate           # NumPy only
python tools/neural_reference.py --verify-torch       # requires numpy and torch
bash tools/run_neural_reference.sh release
bash tools/run_neural_reference.sh bounds
bash tools/run_neural_reference.sh sanitize
```

The runner writes case error summaries and fixture SHA-256 at proof depth 2,
and individual numeric observations and provenance at depth 3.
No fixture regeneration is performed by NimML or Omnitest. Both the PyTorch
cross-check and NimML CI must pass before treating the independent qualification
as validated. A local environment without Nim or Torch cannot certify these
runtime comparisons.


## Lot 43 — Matched FP32 accuracy benchmark

Lot 41 validated the independent oracle against FP64 PyTorch, **not** a
head-to-head FP32 comparison. The NumPy analytical fixture and both original
acceptance tolerances are unchanged; the existing FP64 check still runs.
Lot 43 adds an actual CPU PyTorch FP32 execution (pinned PyTorch 2.8.0,
one thread, deterministic operators) and pairs each observed output/gradient/
SGD-updated parameter with the exact same fixture coordinate and NimML
variant on the same CI runner. For the FP16/BF16 variants, both implementations
round the operands and compute with FP32 masters/gradients under the same STE
contract; this is not a native-autocast performance comparison.

- All 960 unique PyTorch values and 5,340 NimML values (50 variants) must
  be present exactly once in their respective receipts. Unknown, duplicated,
  missing, nonfinite, inconsistent reference or non-binary32 values fail.
- Absolute, relative (nonzero references), RMSE and integer FP32 ULP distance
  to the rounded FP64 fixture are measured. Relative/ULP statistics near
  zero can be misleading: additionally isolate reference magnitudes <= 1e-12,
  reporting absolute errors there and relative/ULP statistics outside that
  reporting floor. The floor is **not** a changed acceptance threshold.
- Report actual paired absolute-error wins, losses and ties for the 5,340
  matched observations, per variant and globally, alongside unique PyTorch
  statistics (960 values) and the explicitly repeated matched baseline.
  No superiority threshold is imposed before empirical calibration.
- The previous campaign's real receipt has been replayed with this evaluator:
  5,340/5,340 records accepted, 4,028 correctly rounded to the fixture,
  95th percentile 2 ULP. Large near-zero ULP distances include key-projection
  bias gradients whose analytical value should vanish by attention's
  uniform-logit-shift invariance; the FP64 fixture has small residuals.
  This is a reason to report absolute error, not to discard the records.
- Build the reference in CI; the test VPS does not need PyTorch, NumPy,
  a model download or network access for the Nim-only evaluation. Omnitest
  depth 3 records the raw values plus the per-variant accuracy summary.
  CI publishes actual paired CSV and JSON with tested source/tool versions.
- No numerical kernels have been changed in this lot. The next optimization
  should be based on the observed largest meaningful same-precision error
  (for example FP64 intermediate accumulation or compensated summation);
  benchmark accuracy and runtime before selecting a default implementation.

Local commands when Python, Nim and the optional pinned Torch stack are available:

```bash
python3 tools/test_neural_precision.py
python3 tools/neural_reference.py --verify-torch --torch-fp32 --observations build/precision/torch-fp32.csv
OMNITEST_PROOF_DIR="$PWD/build/precision/nim-proof" OMNITEST_PROOF_DEPTH=3 bash tools/run_neural_reference.sh release
python3 tools/neural_precision.py --nim build/precision/nim-proof/3/neural-reference-comparisons.csv --torch build/precision/torch-fp32.csv --output build/precision/comparison.json --detail build/precision/comparison.csv
```

Lot 42 cache precondition: [1531](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261224T133015-3f1a166664b7f519/report.md)
passed 19 functional units; the failed cache prerequisite was verified alone
at the same source by [1532](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261224T134352-3c7d1873b6f15d0c/report.md).
The small cold/warm Nim build took 1.90/0.57 s and reused six C objects.
This is not a measurement of full-CI wall time.
