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
