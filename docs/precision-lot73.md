# Lot 73 — ordered CPU contractions and decode FFN scheduling

The base is [lot 72](https://github.com/ThomasValbret/nimML/commit/18757fc6739a174c5fd07e78394c4697a38eb122).
Retain the [lot 71](precision-lot71.md) and [lot 72](precision-lot72.md)
comparisons for the grouped lot 75 campaign.

## Where the optimizations apply

The shared contraction unit serves mixed products, strict and accurate
matrix tiles, full GEMV groups, short strips and fixed 128 × 64 K/V.
The first four families now broadcast in the input dtype and store
complete contiguous finite vectors together. The short and fixed paths
already had dedicated broadcasts and stores. Strided destinations and
failed groups retain per-lane stores. Check finiteness after conversion
to the destination format, including widened FP32 products.

The magnitude selection inside each compensated addition uses two
register instructions on AVX-512DQ. VRANGE selects the signed operand
with larger absolute value. VPTERNLOGD with truth table 0x96 recovers
the other operand by XOR. Equal-magnitude opposite signs cancel exactly
in either order. On AArch64, FACGE, EOR, BSL and EOR select the original
operand bits. AVX2 keeps the compare and blends. CPU and OS admission,
product rounding, explicit FP64 product residual, order along K, output
ownership and scalar replay of exceptional lanes stay unchanged.

For dense FP32 native FFN projections of 512 × 768 and 768 × 512 in
adaptive decode, a verified AVX-512 kernel starts the vote locally under
a ceiling of two participants. Each direction keeps its own key.
Automatic dispatch needs all three paired ISA samples and the median
to justify switching to AVX2, as for the other local priors. Task
selection still tries one and two participants and can switch after
two agreeing windows and at least five of six paired wins at the
existing margin. No extra calibration calls. Explicit backend choices,
other widths, FP64, precise FFN, prefill and the default policy retain
their scheduling rules. Assembly fixes the register sequence.
Pool wake-up time and the decisions of fresh processes can still vary.

## Independent qualification

On Linux with a supported SIMD backend, use proof depth 3 and run the
following units serially, then repeat with seed 43 in reverse order.
The commands use local deterministic inputs. The optional `--smoke`
flag shortens the grid within each case and skips restart conclusions.

| Unit | Isolated test |
| --- | --- |
| `bash tools/lot73/run.sh splat 17` | Explicit broadcast vs lane fill |
| `bash tools/lot73/run.sh order 17` | Register assembly vs magnitude compare and blends, with disassembly check if GNU objdump is available |
| `bash tools/lot73/run.sh store 17` | Full-group finite store vs per-lane checks |
| `bash tools/lot73/run.sh all 17` | All three together vs the frozen kernels |
| `bash tools/lot73/run.sh up 17` | Up projection prior and associated ISA vote only, budgets 2/2 and 8/2 |
| `bash tools/lot73/run.sh down 17` | Down projection prior and associated ISA vote only, same budgets |
| `bash tools/lot73/run.sh decode2 17` | Both scheduling changes, native and precise FP32, 2/2 |
| `bash tools/lot73/run.sh decode8 17` | Same comparison at 8/2 |
| `bash tools/lot73/run.sh controls 17` | Neighbouring widths, 16- and 64-key pages, FP64 and explicit backends |

The first four units load two local builds of the same C unit. All
other features are held at their new settings. Each pair alternates
order and compares complete results and masks with offset buffers and
sentinels. Ratios above one favour the candidate. Unaffected kernels
measure timing noise. Keep the individual ratios separate.

The model units use the new kernels in both arms. Each process owns a
fresh model, pool and tuning caches. One cold session and three warm
sessions each consume a 32-token prefix and 96 single-token appends.
All 13 projection decisions and attention worker counts are checked
at every warm position. The controller compares every logit byte for
like inputs across processes and reconstructs both votes independently
from raw samples. Inspect task and ISA pattern counts separately.
A count of one means agreement across the three starts for that group.
For a release-to-release throughput estimate compare actual checkouts
under the same CPU allocation.

Replay with `python3 -B tools/lot73/measure.py MODE SEED RAW.jsonl BACKENDS.txt NEW.json`
and the original smoke setting. The runner verifies summary bytes and
rejects altered records. Include precision primitives, scalar, bounds,
sanitizers and Transformer gradient tests. Report ARM emulation as a
correctness check only.
