# Lot 71 — isolated CPU comparisons for the lot 75 campaign

## Release behavior

The reference is the merged lot 70 tree at
[034b581](https://github.com/ThomasValbret/nimML/commit/034b581048d5ac4de1626b0b7d1cbd757a339eb4).
[Omnitest 1565](https://github.com/ThomasValbret/Omnitest/blob/5caceb3e8fc86599a7524ad5e52259a617e3f8af/runs/run-20261228T033624-a86dc869ab8ee920/report.md)
motivated two separate experiments. All four native FP32 cases at width
512 with a two-thread decode ceiling lost to lot 69. K/V stayed local
in those cases. The six unstable *precise* FP32 cases all used AVX-512
for K/V. Forcing a split there produced mixed results.

After ISA selection, a dense adaptive FP32 decode with an effective
two-participant ceiling, AVX-512 and no accumulation now favors one
participant in an inconclusive vote for the following shapes only.

| Product | K × N | Model sites in these tests |
| --- | --- | --- |
| Native FP32 | 512 × 512 | Query and attention output |
| Widened FP32 | 512 × 256 | Key and value |

Both participants still get a warm call and six real samples. A challenger
must win by more than 7% in at least five pairs and both three-pair median
windows. The incumbent changes neither ISA trials nor the available task
counts. The workload key uses geometry, so other projections matching
the exact same conditions also receive this behavior. The MLP, native
FP32 K/V, FP64, AVX2, NEON, other ceilings and isolated contractions
retain lot 70 scheduling. The default remains `tgvLegacy`.

On AVX-512 and NEON, short precise rows group two or three remaining
full vectors into a single K traversal. The incomplete vector still uses
bounded loads. Every lane preserves the product, compensation, residual,
narrowing and exceptional replay order. The AVX2 kernel already uses
groups of two. The specialized 128 × 64 path stays separate.

## Regression contract for lots 71 through 75

Use one grouped Omnitest campaign at lot 75. No intermediate card is
needed. Keep an individual test and an isolated comparison for each new
change. At each lot, run its tests locally and in CI where available,
record its reference and retain its independent on/off control for the
grouped campaign. Keep later changes out of a comparison or hold them
identical on both sides. A full-stack run is useful in addition to
these paired results. Never infer individual effects by subtracting
unrelated runs or adding speedups.

For lot 71, keep these as separate commands in the eventual card, once
for seed 17 and once for seed 43. Use proof depth 3, execution width 1,
a quiet CPU and opposite mode order on the second pass. Keep the
existing primitive, Transformer, numerical trace, bounds, scalar,
sanitizer and pool-stress controls. Run `bash tools/lot71/test_provenance.sh`
once to check metadata collection with and without accessible CPU topology.
Only re-run failed units. Each
command builds the same executable incrementally using the same Nim
cache. Use the same source revision across the grouped campaign.

| Command with example seed | Effect under test | Controls |
| --- | --- | --- |
| `bash tools/lot71/run.sh native 17` | Native FP32 incumbent | Force only Q, only output, only up or only down to 1 vs 2 |
| `bash tools/lot71/run.sh kv 17` | Widened FP32 K/V incumbent | Force only K/V to 1 vs 2, native FP64 control |
| `bash tools/lot71/run.sh tail 17` | Remaining complete vectors | Old and grouped kernels on 12 shapes, both dtypes, exact reference and Linux guard pages |
| `bash tools/lot71/run.sh small 17` | Complete model at widths 112, 120, 128 and 136 | Lot 70 short path off, lot 70, grouped tail and repeat |
| `bash tools/lot71/run.sh pool 17` | Notification before vs after unlocking | Same persistent pool, 1/2/4/8 participants, reverse order each pair |

Local wiring checks can append `--smoke` to each command. These produce
distinct filenames and summaries. They cannot qualify the full session
grid. Normal runs use three fresh starts for the scheduling comparisons,
prefix 32, 96 tokens, six warm repetitions and both 2/2 and 8/2 ceilings.
Small models use one fresh start per configuration and a 1/1 ceiling.
Smoke runs use one start, 24 tokens and two repetitions. The direct
kernel and pool loops keep their full counts in both modes.

## Interpreting evidence

One process owns a model, context and fresh tuner. All variants share
weights, input, ISA and measured scheduling trials. The initial session
trains using real calls. `current` is the release policy in the
instrumented executable. `prior` replays the lot 70 vote with the
same trial durations, or selects its original small-row kernel. This
isolates the effect of the changed rule at steady state. A new process
may make different decisions. The training session is reported separately
and cannot establish a comparative cold-start speedup.

The 13 receipts per token cover Q, K, V, output, up and down in both
blocks, followed by the head. Fields are K, N, ISA, actual tasks,
incumbent, small cells and fixed K/V cells. Zero incumbent means bypass.
Q/output share a measured key, as do K/V. Forced comparisons override
only the target site after settlement. Remaining choices stay fixed.
Logits are checked bitwise after timing each append. All warm decisions
must match across tokens. The reporter verifies each shape, the exact
trial order, the two-window vote, positions, unaffected projections,
allocation counts and the expected grid. A second pass checks the
summary bytes and rejects deliberately corrupted copies.

For `X_over_Y`, the reported speedup divides time Y by time X for each
pair, then takes the median. Above one favors X. Report the two seeds
separately before aggregating and count fresh starts separately from
repetitions. `early` covers the first 24 tokens including the first.
`tail` covers the remaining 72. Within small models, compare `prior`
against `withoutSmall` for the lot 70 effect and `current` against
`prior` for the lot 71 effect. Width 128 is a negative control.

The pool experiment marks one timestamp per participant on separate
cache lines. Last arrival includes dispatch and scheduling. Time from
last arrival to synchronous return includes job completion and joining.
One participant calls directly. The alternative notification order is
compiled only in the lot 71 benchmark. Production synchronization is
unchanged. Test failure propagation, budget changes and restarts before
using the timing results.

Each mode writes a JSONL file, backend inventory and validated summary
under `build/ordered-attention/lot71`. To replay saved evidence, run
`python3 tools/lot71/measure.py MODE SEED RAW.jsonl BACKENDS.txt NEW.json`
with the same smoke flag if applicable. These synthetic CPU tests do
not measure model training throughput or token sampling.
