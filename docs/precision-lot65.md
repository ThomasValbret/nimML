# Precision lot 65 — small-row LayerNorm and single-token decoding

## Scope and compatibility

Prioritize the small geometry hot path of the opt-in accurate LayerNorm introduced in lot 64. No change to global precision defaults, default (non-accurate) normalization, BatchNorm, gradient formulas, attention tuning or dependencies. `typedLayerNormForward(..., accurateForward=true, preciseSmallRows=false)` reproduces the previous path; the default `preciseSmallRows=true` affects only accurate forward. For a Transformer/LM, `typedTransformerConfig(..., accurateForwardNorm=true, legacyPreciseNormKernel=true)` opts out in all selected LayerNorm sites (forward/training and KV inference). Checkpoint input defaults absent fields to false and rejects wrong types.

## Implementation

- At most eight independent rows qualify, with vectorization restricted to contiguous features and weights (row pitch and base alignment unrestricted). Dispatch skips redundant CPUID/XGETBV on the calling thread: cache the verified requested ISA, invalidate on TLS override changes, never trust an unsupported raw override. This assumes stable CPU features in the OS execution domain. Calls outside the small-row region retain the historic path.
- Direct row loop for one row or estimated work below 65,536, preserving historic pool admission above that limit. No closure, atomic flag or pool bookkeeping on the direct path. Any failing native row triggers whole-operation replay through the established scaled algorithm, not partial output. Validate weights before allocating; complete vector blocks only, scalar tail.
- On x86 select AVX2/FMA for contiguous width >=4, AVX512/FMA for width >=16 when verified, and on AArch64 NEON for width >=2. Smaller, strided, scalar or unsupported configurations retain the strict scalar or original fallback. FP32 uses widened binary64 centered differences/products and explicit affine FMA; FP64 uses lane-local double-double sums/products/FMA residuals with refined scalar division/root. Compensated reductions consume every lane in the original left-to-right order, and scalar tails use original formulas. No FMA reassociation, horizontal reordered reduction, relaxed accuracy or width-sized scratch; only fixed vector temporaries. Nonfinite, extreme, and exceptional data replay as in lot 64.
- The FP32 vector arithmetic by itself does not yet show a convincing standalone improvement on the local CPU; the fixed-cost elimination dominates the observed FP32 API gains. FP64 native gains are more convincing, especially from width 16. Width thresholds are conservative static choices, not a trained or portable optimum. Reevaluate with measurements on AVX2-only/ARM CPUs before generalizing the policy.

## Qualification

Local Nim 2.4.2 / GCC x86_64 (AVX512/FMA verified): 920 bitwise output/cache-VJP comparisons per dtype, 240 SIMD configurations per dtype, rows 1/2/4/8/9, edge and odd widths 1–1025, scalar/auto/available forced ISAs, offset contiguous and strided, near-constant and asymmetric inputs, nonfinite weights and extreme replay. Test includes detached cache gradients (dX, dGamma, dBeta), nonfinite validation before output allocation and invalid requested ISA. Release, FMA-stress, forced scalar, bounds and ASan+UBSan pass. Full model test includes training gradients and tokenwise cached decode bitwise parity, opt-out and checkpoint compatibility. Historical raw norm and Transformer observations are byte-identical to the previous fixtures. ARM native execution must be verified by CI/campaign on hardware; no local ARM claim.

Local seed 17 (single x86 virtualized AMD EPYC 9V74 host; timings indicative, not a performance gate; compilation/testing partly overlapped the tail of the microbenchmark and the decode benchmark). API and native benchmark: 1,520 geometries, 72,960 recorded measurements; decode: 24 geometries, 1,152 measurements; each sample consists of repeated operations, not individual latency observations. Ratios are medians of paired per-rep mean old/new replica times, then medians across the indicated geometries.

| Geometry | FP32 | FP64 |
|---|---:|---:|
| LayerNorm API, one row | 51.51x | 24.73x |
| LayerNorm API, two rows | 36.72x | 15.21x |
| LayerNorm API, four rows | 31.00x | 8.63x |
| LayerNorm API, eight rows | 16.86x | 5.42x |
| LayerNorm API, nine rows (unchanged control) | 1.00x | 0.99x |
| Native row only (automatic ISA) | 0.97x | 1.57x |
| Two-layer token decode, d=64 | 1.26x | 1.35x |
| Two-layer token decode, d=256 | 1.10x | 1.07x |

Do **not** extrapolate the API speedups to bare arithmetic or entire models. Old one-row calls on this VM took a median ~32–34 us across widths and modes (runtime hardware verification dominating); new ~0.6 us FP32/~1.2 us FP64. Native FP64 x86 result is noisy (median legacy A/A abs log ratio 0.34), and some decode geometries regress locally (minimum 0.89x for FP32 d=256). Exact arithmetic parity is the gate; independent campaigns establish performance on the production server.

## Omnitest campaign 1559

Keep prior raw Decimal85 oracle and LM trace, release/fma/scalar/bounds/ASan+UBSan checks, attention regression, and independent timing replicates. The small benchmark includes 1/2/4/8/9 rows, twenty widths, 1/4/8 threads, inference/capture, two dtypes; native kernel controls include scalar, auto and the available forced AVX2/AVX512/NEON. Decode includes two model widths, two cache prefixes and 1/4/8 threads, prefill excluded. Both seeds 17 and 43 execute four arms (two replicas per policy), four warmup and 12 timed balanced repetitions. Reports fail on missing/duplicate geometry/replicas or invalid ISA, preserve full CSV, record actual ISA (native/API), paired speedups and within-policy A/A noise. Cumulative context peak is not an isolated per-arm allocation measure. No arbitrary speedup gate, no GPU requirement. Exact source SHA in the card; use existing compiler-cache helper; no dependency changes.

CI planner classification checked locally: targeted, 85 test units / 12 shards. Broader optimization of loss, gradient/tuner, multi-site precision and new kernels outside normalization is deferred to preserve the priority and isolate empirical causality.
