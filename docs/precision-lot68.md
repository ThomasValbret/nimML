# Lot 68 — ordered single-row projections on CPU

Campaign 1561 showed that at width 512 each decoder projection used one
logical task, even with eight threads available. The largest projection was
393,216 products, below the general matrix admission threshold of 1,048,576.
This experiment targets a row vector times a matrix, including the last-token
head. The separate matrix-times-column-vector API retains its existing path.

## Selection

Use `typedTransformerConfig(..., forwardGemv=tgvAdaptive)` for the typed
Transformer, or `gemv=tgvAdaptive` with `matmulAs`, `matmulIntoAs` or
`matmulProductAccurate`. The selection affects homogeneous FP32 and FP64
contractions with M=1, K at least 8, work at least 16,384 products and at
least one full output vector. Larger M, mixed precision, compact types,
unsupported ISAs and small shapes keep their usual paths. No change to
gradient policy, normalization, attention, the pool or the model format.

| Policy | Contiguous output kernel | Scheduling |
| --- | --- | --- |
| `tgvLegacy` (default) | One vector | Lot 67 |
| `tgvBlocked` | Multiple vectors | Lot 67 task cap |
| `tgvParallel` | One vector | One-row task cap |
| `tgvAdaptive` | Multiple vectors | One-row task cap |

The v1 checkpoint stores the ordinal in `forwardGemv`. Old snapshots default
to legacy. Invalid ordinals and types are rejected. The option applies to
forward projections, including forward work during training. Backward
contractions keep their previous policy. The existing bounded ISA tuner
separates trials by one-row policy. Explicit backend choices still bypass
tuning and the kernel verifies the available ISA.

## Arithmetic and memory

- One K loop broadcasts each input to two independent vectors on AVX2,
  four on AVX-512 or AArch64 NEON. All weight loads cover complete vectors
  and allow unaligned addresses. Row and activation strides may be signed.
  Remaining vectors use the existing kernel, then scalar lanes. A tied,
  transposed head or a non-unit output stride uses the original strided
  kernel and can still use the one-row task cap.
- Each worker owns disjoint outputs and the entire K sequence. Each lane
  retains its own compensated sum in the original order. Standard products
  round separately. Product-accurate FP32 widens both operands before
  multiplication, FP64 adds the explicit fused product residual. The kernel
  stores only finite lanes and returns a 64-bit success mask. Rejected lanes
  replay the existing scalar rules against the original destination even
  with `add=true`. No weight packing, panel allocation or K reduction.
- A task needs at least `max(65536, 8192 * lanes)` products for contiguous
  lanes or `max(65536, 4096 * lanes)` for gathers. The pool needs at least
  two such tasks. An initial local sweep showed submission costs exceeding
  the work saved on 256 by 256 cases with a smaller grain. These are
  conservative trial thresholds. The cap also accounts for output width
  (one 64-byte line per task on average), full vector groups, the execution
  context, scoped thread budget, nesting and the existing 32-task limit.
  `tileTasks` counts logical ranges. `blockedCells` counts lanes attempted by
  the new kernel, including any subsequently replayed lanes.

## Qualification and campaign 1562

The primitive suite checks offsets, negative strides, transposed weights,
a cancellation witness, overflow recovery, Inf/NaN lanes including bit 63,
destination canaries and alias rejection, tails, task budgets, nested calls
and tensor allocations. The Transformer suite compares identical weights
with both product modes on a one-block tied GQA model (d128, FFN 2055,
vocabulary 131), including chunk prefill, four appends, a one-token training
loss and all parameter gradients. Existing independent Decimal fixtures and
the CPU PyTorch CI comparison remain in place.

Run the following modes of `bash tools/bench_ordered_attention.sh` for each
seed (17 and 43). Raw CSV and validated JSON go to Omnitest depth 3. A
failure in the reporter fails the command. Performance has no pass threshold.

| Mode | Per seed |
| --- | --- |
| `lot68-gemv` | 96 warm pool observations, then 9,792 contraction samples per supported fixed ISA across 17 shapes, both dtypes, two product contracts and 1/2/4/8 threads |
| `lot68-lm` | 8,192 uninstrumented prefill/decode samples. Four arms and eight balanced repetitions in 256 groups |
| `lot68-profile` | 4,096 samples in a separate instrumented binary. Four balanced repetitions and per-stage execution receipts |

The six microbenchmark arms are two legacy replicas, blocked only,
one-row scheduling only and two adaptive replicas in balanced order.
The shapes include the 16,383/16,384 boundary, M=2/4 controls, an odd
width, transposed heads and square projections through 2048. Each measured
batch checks its final output bitwise and its allocation count. Reported
weight GB/s uses logical weight bytes divided by elapsed time. Cache reuse
and actual memory traffic are unmeasured.

The language model compares two replicas of each policy, legacy and adaptive
in the same binary. Use automatic ISA selection, identical accurate
normalization and the same affine product mode on both sides. Each width
and product family starts a fresh process to bound ISA tuner occupancy.
Two synthetic GQA blocks use d128/256/512/768, hidden width 1.5d, four
query and two KV heads, tied vocabulary 128 and prefixes 8/32. Check the
last prefill logits and all four decode results bitwise. Latency is per
prefill chunk or decoded token. Tensor allocations are counted on the
calling thread per timed group. Peak bytes are cumulative context-managed
buffers excluding model construction. Profile times include synchronous
workers and nested stages overlap. Use the uninstrumented runs for speed.

Keep the new policy opt-in pending server qualification. Compare each
component with the A/A and B/B variation, especially at small widths and
high thread counts. QKV submission fusion and additional weight layouts
are separate experiments.
