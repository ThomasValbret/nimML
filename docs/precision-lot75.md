# Lot 75 — bias rows and the five-lot CPU campaign

The kernel reference is [lot 74](https://github.com/ThomasValbret/nimML/commit/64b8a265c82f86daebc3872ab57a95fbe5a00bf7).
[Card 1566](https://github.com/ThomasValbret/nimML/blob/omnicards/omnicard-1566.json)
pins the candidate. Keep the same revision, one command at a time, proof
depth 3 and a quiet CPU throughout. Only repeat failed units.

## Production behavior

The new paths serve contiguous FP32 rows on x86-64 after normal ISA and
OS admission. The raw operand ranges must be disjoint, with 2–512 rows.
The existing short-row kernels cover up to four vectors. All remaining
shapes and unqualified aliases retain their prior paths.

| Operation | AVX2 columns | AVX-512 columns | Work per pass |
| --- | --- | --- | --- |
| Add bias | 33–128 | 65–512 | Two rows share each bias vector |
| Accumulate bias gradient | 33–1024 | 65–1024 | Up to eight independent vectors of columns |

In the forward pass, compute the complete right edge of each row before
any potentially overlapping store. The odd row does this too. Shared
columns use their original inputs and are never incremented twice.
For Clang the paired loop uses an unaligned memory operand in VADDPS.
It helped consistently on short stacks of wide rows in separate width
tests. GCC keeps intrinsics. No extra padding or temporary tensor.

For the gradient, load the initial gradient once per column block, add
all rows in order and store once. Only the final incomplete vector needs
a mask. The loop retains FP32 accumulation and does not split a column
between workers. Forcing memory VADDPS here did not consistently improve
the compiler result. The GCC short-row exception in lot 74 is unchanged.
The height cap limits the working set of strided column passes. The width
limits reflect local measurements, and should be rechecked on other CPUs.
Production task votes, ISA detection and precision policies are unchanged.

## Independent measurements

Each command below represents a separate Omnitest unit. Replace `gcc`
with `clang` for the second compiler. If Clang is absent, its optional
unit records a skip and supplies no timing evidence. The kernel drivers
require Linux x86-64 with AVX2 and FMA. They also exercise AVX-512 when
the required feature set is available.

| Command | Scope |
| --- | --- |
| `bash tools/lot75/kernels.sh lot74 gcc` | Historical arithmetic, layout, bias and masked stride comparisons |
| `bash tools/lot75/kernels.sh bias gcc` | Forward only, with the old loop, alternative instruction choice and production |
| `bash tools/lot75/kernels.sh gradient gcc` | Backward only, same three variants |
| `bash tools/lot75/stress.sh isa_dispatch` | Offset buffers, cancellation and aliases under ASan and UBSan |
| `bash tools/lot75/stress.sh ci_robustesse` | Repeated pool creation, shutdown and job counts |
| `bash tools/lot75/stress.sh dispatch_race` | Concurrent cold dispatch and ISA publication |
| `bash tools/lot75/stress.sh execution_context` | Thread budgets and independent concurrent contexts |

The wide-row driver uses a read-only input and inaccessible pages after
both live ranges. Use `guards` as a final argument for boundaries alone.
Each complete measurement rotates the three real symbols through all six
orders, twice. Each symbol gets identical addresses and updates. Compare
all output bytes and sentinels. First take the median paired ratio for
each shape and destination count, then the median across those cases.
Separate complete vectors, partial vectors and unchanged controls.
`production_over_74` divides lot 74 time by production time.
`asm_over_intrinsics` divides intrinsic time by assembly time regardless
of which implementation ships. A value above one favors the numerator
named in the ratio. Report the slower cases as well as the median.

## Campaign 1566

The 92 commands comprise 24 correctness and stress units, six compiler
and kernel units, 50 historical comparisons, four additional task-vote
checks and eight release comparisons. Keep the isolated grids from
[71](precision-lot71.md), [72](precision-lot72.md), [73](precision-lot73.md)
and [74](precision-lot74.md). Seed 43 reverses the order of the seed 17
comparisons. Seeds 97 and 149 repeat the vote and release checks in
opposite orders. These seeds also appeared in local development.
The historical C guards and comparison binaries freeze later kernels.
The grouped speedup cannot identify an individual change.

`bash tools/lot75/release.sh 2 17` builds identical driver source against
the real [lot 70 tree](https://github.com/ThomasValbret/nimML/commit/034b581048d5ac4de1626b0b7d1cbd757a339eb4)
and the checked-out revision. Replace 2 with 8 for the other prefill
ceiling. Decode always allows two participants. Missing local history
fails this unit. Each revision has a separate Nim cache and shares the
validated compiler cache. No model provider, external dataset or network
request is involved in the measurements.

The two-block FP32 model uses width 512, hidden width 768, four query
heads, two KV heads, eight-key pages and tied embeddings. Compare native
and widened affine products separately. Each product gets four fresh
pairs of processes in alternating order. A process runs one cold and
five warm sessions with the same weights, 32 prefix tokens and 96
single-token appends. Time prefill separately. Exclude copying and
checking logits from append time. Check all 12,416 FP32 values per
session and the decode allocation count within and across processes.
A cold session includes calibration. For each warm pair, divide the
median lot 70 duration by the median candidate duration. Retain the
four ratios individually. The optional `--smoke` uses one process pair
per product and one warm session and cannot establish speed or stability.

The release evidence includes source SHAs, every phase time, output
digests and allocation counts. Replay it with
`python3 -B tools/lot75/release.py THREADS SEED SHA RAW.jsonl`, adding
the original smoke flag if applicable. Replay kernel evidence with
`python3 -B tools/lot75/rows.py MODE RAW.csv GUARDS.txt`. The runners also
test that missing, reordered or altered evidence is rejected. Timing
ratios do not decide CI success.
