# Lot 72 — single-token attention and repeatable decode decisions

The reference is [lot 71](https://github.com/ThomasValbret/nimML/commit/54813d7506f68284fad93853bba8b3a93e1bc55a).
These tests belong to the [grouped lot 75 campaign](precision-lot71.md).
Keep the lot 71 measurements. Run each comparison independently and retain
its raw evidence. The two benchmark drivers have separate compiler caches.

## Scope

A cache with eight keys per page never supplied a complete 16-key FP32
score group to AVX-512. The new path handles one query per head on a
cached read. Each primary vector still owns a whole group. Three changes
can be measured in isolation.

1. After AVX-512, a verified AVX2 kernel handles a complete half group
   (eight FP32 keys or four FP64 keys) when available.
2. The remaining live keys use the bounded 128-bit score kernel on
   x86-64 or AArch64. Only the last valid row may be replicated. The
   success mask is shifted by the number of attempted keys. A failed
   lane in an earlier group always gets the original scalar replay.
3. Head widths from 16 through 256 are eligible. On x86, after the
   last complete transpose, each remaining feature is loaded separately.
   NEON consumes columns in feature order. Widths outside this interval
   and strided queries retain the scalar score path.

The page and softmax boundaries, value kernel, product dtype, compensation,
worker estimate, cache payload and rollback are unchanged. The two extra
score counters are subsets of the successful vector count. `isa` gives
the primary dispatch. The scalar mode, values-only mode, multi-query
prefill and uncached forward retain their original admission rules.

The fourth change applies only to the same two dense FP32 adaptive
geometries as lot 71 under a two-participant decode ceiling. An automatic
ISA switch also changes the initial task count there. Require a greater
than 5% paired advantage in **all three** measured pairs and the median
before selecting AVX2. Other shapes keep the two-of-three rule. This uses
the original eight calls including warmup. Explicit backend requests,
task trials, their two-window vote and the default policy are unchanged.

## Independent tests for lot 75

Use proof depth 3, one command at a time, seed 17 then 43 in reverse
mode order. Use the same revision and CPU availability throughout.
These commands make no network or model-provider calls.

| Example command | Comparison |
| --- | --- |
| `bash tools/lot72/run.sh half 17` | Only half groups enabled, with exact primary groups and AVX2 as controls |
| `bash tools/lot72/run.sh tail 17` | Only bounded remainders enabled, including single keys |
| `bash tools/lot72/run.sh width 17` | Only width admission enabled, with existing and out-of-range controls, plus Linux guard pages |
| `bash tools/lot72/run.sh current 17` | Combined attention across page sizes, small heads, long context and both dtypes |
| `bash tools/lot72/run.sh vote2 17` | Prior and new ISA vote, identical new attention, 2/2 prefill/decode ceiling |
| `bash tools/lot72/run.sh vote8 17` | Same isolated ISA comparison at 8/2 |
| `bash tools/lot72/run.sh decode2 17` | Full FP32 model at width 512, eight-key pages, 2/2 ceiling |
| `bash tools/lot72/run.sh decode8 17` | Same model at 8/2 |
| `bash tools/lot72/run.sh controls 17` | Widths 112, 120, 128, 136 and 768, 16-key pages at 512, FP64 and forced ISAs |

Append `--smoke` for local checks. Single-query page tests retain their
full counts. Short model tests use 24 tokens and one start. Only normal
runs qualify restart stability. Also keep the precision primitives,
typed attention and Transformer tests, FMA, forced scalar, sanitizer and
architecture checks. Rerun only failed units.

## Interpreting the results

Each model process builds a fresh two-block model, pool and tuner. The
training pass uses 32 prefix tokens and 96 single-token appends. For
each decode budget and arithmetic mode, three fresh starts per training
policy measure cold reproducibility. The isolated vote tests change
only the ISA rule, then repeat one warm session. The decode tests train
either with the previous or the new policy and attention. Each process
then holds its actual decisions fixed across four rotated and mirrored
rounds. Every round has the previous score path, each single change,
the combined path and a repeat of the combined path. The old score path
is a switch in the same binary. It does not time an old checkout.

The executable compares all logits bitwise and checks all 13 projections
at every warm token, including task counts, ISA, and post-calibration
state. It checks the last attention layer's worker count and work estimate
against the training session at each position. The independent Python
validator reconstructs the key coverage, number of launches, allocation
counts, ISA votes, arm order and grid. The negative tests reject altered
measurements. Compare `target_patterns` and `task_patterns` separately.
One pattern means identical decisions over all three starts. A stable
warm session alone says nothing about a new process.

For each warm arm the time ratio is the median of paired prior time
divided by arm time. Values above one favor the candidate. A repeat
near one estimates timing noise. Half groups and 128-bit tails can
cover the same keys in separate trials. Their gains cannot be added.
Do not infer model throughput from attention-only timings. Report both
seeds and distinguish emulated ARM checks from native measurements.

To replay a saved unit, run
`python3 tools/lot72/measure.py MODE SEED RAW.jsonl BACKENDS.txt NEW.json`
with the same smoke flag, then compare the summary bytes. For later
lots preserve these paired controls or disable later changes on both
sides of each measurement.
