# Lot 70 — short precise SIMD rows and stable CPU scheduling

Campaign 1564 exposed a large scalar cost just below 8,192 products.
It also showed that one repeatedly accessed matrix could favor one task
while the surrounding decoder lost time. This lot keeps `tgvLegacy` as
the default and preserves all enum ordinals and checkpoint formats.

## Using the two phase budgets

```nim
# Build the model with forwardGemv = tgvAdaptive. With an eight-thread
# execution context, let prefill use eight participants and decode up to four.
let s = newTypedGenerationSession(model, 128, prefillThreads=8, decodeThreads=4)
discard s.appendTypedTokens([2,4,6])
let next = s.appendTypedTokens([7])
```

These settings are per session. A one-token append uses the decode ceiling,
including on an empty session. A larger chunk uses the prefill ceiling.
Zero inherits the surrounding limit. A negative value raises ValueError.
The scope can only narrow an outer budget. It restores the caller's budget
and workload tag on return or error, without replacing the pool. Actual
task counts can be smaller. No particular pair of budgets is assumed optimal.

## Small GEMV

For precise FP32 or FP64 products under `tgvBlocked` or `tgvAdaptive`,
a dense row with K and N each at least 8 and K × N below 16,384 uses the
verified SIMD backend, including below 8,192. The activation has unit
stride and the weight strides are [N, 1]. Offsets may be unaligned.
The fixed 128 × 64 path still records `kv64Cells`. Other eligible dense
shapes record `smallCells`, counting attempted in-range cells including
exceptional lanes. Native products, other layouts, unsupported CPUs and
larger matrices retain their previous admission rules.

| Kernel | FP64 lanes | Vectors per broadcast | Last incomplete vector |
| --- | ---: | ---: | --- |
| AVX2 + FMA | 4 | 2 | Masked FP32 or FP64 load |
| AVX-512 + FMA | 8 | 4 | Zero-masked load |
| AArch64 NEON | 2 | 4 | Single lane load |

Each strip spans up to 64 actual outputs with the original weight pitch.
Complete groups share the same ordered arithmetic as the fixed K/V kernel.
The tail never requires padding or a temporary panel. FP32 widens before
multiplication. FP64 includes the fused residual. The output mask is tested
after narrowing. Only failed in-range cells replay in the scalar contract.
There is no task submission, tensor allocation for scratch or K reduction.

## Scheduling

ISA selection precedes task selection. An isolated contraction and one
inside a single-token session append use separate ISA and task entries.
The pool ceiling, verified ISA, layout, product mode and policy remain
in the task key. State is bounded, thread-local and contains no tensors.

* The usual initial count is 1 below 393,216 products, 2 below 786,432
  and 4 above, clipped to the eligible count. Decode first tries a pair
  from 262,144 products.
* Only during dense adaptive decode with an effective two-thread budget,
  precise products or FP64 may try two tasks from 131,072 products. The
  initial count there is 2. A measured downshift is possible. The isolated
  512 × 256 benchmark stays local, as do nested pool calls.
* Each distinct candidate among 1, 2, min(4, limit), limit gets one warm
  call and six measured calls in alternating directions. These are real
  requested projections. A change requires a reference/challenger ratio
  above 1.07 in five of six pairs and in both three-round median ratios.
  This applies in both directions. Ambiguous results retain the incumbent.
* A choice settles after 14, 21 or 28 successful calls after ISA sampling.
  Timings include submission and join. Replays, exceptions and invalid
  durations cannot teach a choice. Two rejected trials abandon the key.
  A transient change in system load does not reset a settled choice.

## Campaign 1565

Use `bash tools/bench_ordered_attention.sh MODE SEED` with seeds 17 and
43 on an otherwise quiet host. The three modes reuse one binary. The
existing lot 69 trace still checks loss rounding, logits and gradients.
Use Omnitest depth 3 for the raw CSV, backend inventory and validated JSON.

| Mode | Work per seed |
| --- | --- |
| `lot70-micro` | 22 small shapes at one thread and 7 larger ones at 2, 4 and 8 threads. 2,752 rows per supported fixed ISA. The reporter replays both votes from raw trials. Also 96 pool samples. |
| `lot70-stability` | Width 512, two threads, precise FP32 and native FP64, prefixes 8 and 32. Three fresh starts per case, automatic ISA and each supported fixed ISA. 492 sessions per backend, 24 decoded tokens each. |
| `lot70-long` | Widths 128, 256, 512 and 768, both types and product modes. Prefix 32 then 96 tokens. Budgets 1/1, 2/2, 4/4, 8/2, 8/4, 8/8 in opposite orders across seeds. 960 sessions. |

For the stability grid, compare lot 69 and the new adaptive path, a second
warm replica of the latter, and a two-by-two placement experiment. K/V
is local or split, with the other projections following lot 68 fixed counts
or lot 69 measured counts. Each split control shares the ISA and large
projection decisions of its local control. The reporter checks those
matches. The stable arm selects its own K/V placement. The duplicate arm
measures timing variation and shares the decision. Only process restarts
give fresh tuning observations.

All arms share immutable synthetic weights. Session setup, validation and
serialization are outside the timed regions. Compare prefill and each
decoded logit bitwise. First use is cold for the corresponding policy key,
with a shared process, pool and hardware caches. Compare the first token,
the next 19, and the remaining 4 or 76. The benchmark build records a
fixed-size decision array in the timed process. It copies receipts at
tokens 1, 20 and the last token after stopping each timer. Each of the 13
entries encodes ISA, task count, ISA phase, schedule phase and completed
schedule steps, in Q/K/V/output/up/down order for two blocks then the head.
The last two snapshots must agree and all warm snapshots must be settled
or bypassed. The JSON reports task-pattern changes across three restarts
and pairwise differences on matching ISA calls. Repeated calls and the two
blocks are correlated observations.

Speed ratios above one favor the candidate. Divide the reference duration
by the mean adaptive duration within each warm repetition, then take the
median. Report first-use costs separately. The longer runs compare matched
token sequences, excluding token sampling and training. They do not
establish speed on an unmeasured architecture or a trained model.
