# Lot 74 — Short row arithmetic and adaptive decode

The [base revision](https://github.com/ThomasValbret/nimML/commit/6f58407cb4a090fe8f71f241101f4b72ddab808c)
includes [lot 73](precision-lot73.md). Keep the lot 71–73 paired
controls for the grouped lot 75 campaign.

## Where the arithmetic changes

* On x86, the final partial vector in FP32 add, subtract, multiply and
  scale uses masked loads and stores. A small positive output offset
  relative to an input retains forward scalar semantics. Inactive lanes
  must not raise an invalid-operation exception for an infinite scale.
* Treat bias separately. Masked stores on each packed row were slow even
  with an explicit VADDPS. A stride experiment isolates the cost of
  adjacent partial rows without changing the amount of arithmetic.
  For two or more disjoint rows up to four vectors wide, hoist the bias
  and read the complete right edge before any overlapping store.
  Every repeated column is computed from its original value.
  Widths below a register use narrower vectors or scalar specializations.
  There is no tensor padding or extra allocation.
* The matching gradient starts with the existing bias gradient, accumulates
  in row order and writes once. Under GCC on AVX-512, 2–4 rows of 33–64
  columns use a masked memory VADDPS for the last vector. Keep the
  intrinsic control for comparing the instruction choice in isolation.
  The original row loop handles aliases, larger widths and one row.
* For ordered reductions, feature tiles reuse the same source index over
  up to four AVX-512 vectors. The compensated scores, rows and compact
  products use signed magnitude selection and XOR3 through intrinsics.
  GCC attention gradients use the register sequence from lot 73 for the
  joint, query and paired KV paths. Single-key KV retains the portable
  correction. Compact FP16/BF16 panels broadcast directly into FP32
  multiplication, with unchanged K order, accumulation and replay.
* ISA-specific Clang attributes stay in the x86 translation units.
  The runtime still admits only supported CPU and OS combinations.
  No compiler-wide AVX option is needed.

## Task selection

Only adaptive dense FP32 AVX-512 decode with two available participants,
unit feature strides, compact weights and no accumulation is eligible.
For square 512 × 512 products in either mode and both native FFN products
(512 × 768 and 768 × 512),
replacing the incumbent requires six paired wins and both window medians
at the existing margin. The comparison is strictly
`challenger_ns * 1.07 < incumbent_ns`. Each side gets a warmup and six
measured calls. Other shapes keep the previous rule. The ISA decision
remains independent. A different winner at a different restart is
possible when the real timings change.

## Independent checks for lot 75

| Command | Scope |
| --- | --- |
| `bash tools/lot74/run.sh guards` | Linux x86-64 memory boundaries, exact outputs and inactive scale lanes |
| `bash tools/lot74/run.sh` | Same guards plus kernel pairs, bias and stride diagnosis |
| `python3 -B tools/lot74/check.py build/ordered-attention/lot74/kernels` | Replay coverage, rounds, repetitions and ratios |
| `bash tools/lot73/run.sh vote2 17` | Reuse the decode driver to isolate the task vote at 2/2 |
| `bash tools/lot73/run.sh vote8 17` | Repeat with an eight-participant prefill and two-participant decode |

Run the kernel checks with GCC and Clang separately. The Linux runner
requires AVX2/FMA, checks AVX-512F/DQ/BW/VL and tests F16C separately.
Exit 77 indicates unsupported hardware. A guard page follows each live
buffer. Each timing uses the actual exported symbol. Tests compare all
output bits and masks before reporting timings. Preserve the CSV files
per machine and compiler. Never merge emulated timings with native runs.

* `total.csv` compares the frozen arithmetic against the optimized C
  intrinsics and the selected implementation.
* `order.csv` keeps the new panel broadcasts and row tiling on all sides.
  The reference retains the old compensated ordering. Compare matching
  cases across the two files to separate layout from instruction choice.
* `bias.csv` varies width, row count and one versus sixteen rotating
  destinations. Every variant sees the same addresses. The summary
  reports medians of per-shape median paired time ratios, with values
  above one favouring the selected implementation.
* `stride.csv` holds 64 rows and the mask constant over 4,096 calls per
  sample. Compare packed, full-vector and vector-plus-one spacing.
  This diagnostic changes spacing only in a private scratch buffer.

For the decode modes repeat at least seeds 17 and 43, adding independent
seeds for validation. Each mode compares the previous and current vote
with identical arithmetic and initial task counts. Validate the original
task and ISA samples, warm decisions, allocations, chunk counts and logits
across three fresh processes. Track both the 13-projection task pattern
and the ISA pattern. Keep paired release-to-release timings separate from
the vote comparison. Speed thresholds are deliberately absent from CI.
