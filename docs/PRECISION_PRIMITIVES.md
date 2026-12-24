# Lot 45 — Direct floating conversion and ordered typed reductions

Lot 44 is merged (#131, main 79632bf3b0a8e0a7d173eee970959e903cd95d59, CI green);
1534 was still in progress when lot 45 was started. Its card and source
remain untouched. This lot extends the opt-in registry, not FP64 GEMM or
training. Existing legacy FP32 functions continue using their existing
parallel/SIMD paths.

## Casts and views

All floating storage pairs F64/F32/F16/BF16 are available via explicit
`TensorOf.to` / `floatingCast`. Binary64 -> F16/BF16 uses integer exponent
and significand extraction, round-to-nearest ties-to-even (one rounding,
no FP32 intermediate). Widening a half through F32 is exact for every finite
half value. Signed zeros, subnormals, infinities, canonical quiet signed NaNs
on narrowing; same-type copies preserve bits. F64 -> F32 uses native
conversion. Existing integer conversion rules retained. The cast is still
raw, not a differentiable cast; lot 49 addresses typed autograd.

Contiguous storage uses direct pointer loops (same-type memcpy); noncontiguous
views use a checked logical read cursor, with inline indices up to rank 8 and
O(rank) metadata above that. No full-size source copy for transposed,
negative-stride, or broadcast reads. Every public read boundary validates
geometry; reachable span calculations reject multiplication/addition
overflow even in release. The cursor retains its owner; mutating unsafe
geometry during traversal is outside its contract.

## Typed operations

```nim
import nimml
let a = onesOf[float64]([2, 3])
let p = newPrecisionPolicy(uniformPrecision(dtFloat64))
let compact = a.to(Float16)
let s = sumPrecisionAs(a, p, float64)
let d = dotPrecisionAs(a, a, p, float64)
let m = momentsPrecisionAs(a,p,float64)
let l = logSumExpPrecisionAs(a,p,float64)
# raw operations are available with explicit arithmetic types:
let x = sumAs(compact, float32, float64)
let y = dotAs(compact, compact, float32, float64)
```

- `sumPrecisionAs` and `dotPrecisionAs`: output type must match the spec;
  computation, accumulator and output each may explicitly be F32/F64,
  operands may independently store any floating format. Narrowing a
  computation or accumulator is only performed when explicitly requested.
  Uniform legacy F32 (no strict product requirement) still uses historical
  dispatch. Other registered routes use ordered compensated scalar kernels.
  `sumPrecision`/`dotPrecision` keep F32 return signatures.
- Dot separately rounds the product to the requested compute type (a typed
  volatile scalar temporary prevents compiler FMA contraction), then
  accumulates in the selected type. FP32-product/FP64-sum is **not**
  FP64-product/FP64-sum: tests demonstrate an exact residual of 2^-46
  only in the latter. The reference rounding barrier has a cost; later
  SIMD kernels must preserve the rounding contract.
- Neumaier compensation for sum/dot in logical order. NaN propagates;
  opposite infinities yield NaN; empty sum/dot yield +0. If finite terms
  alone overflow the running sum, replay scaled terms in a rare path,
  with no full-size copy. This can recover intermediate overflow, but is
  not an exact superaccumulator (tiny terms can be lost when scaled);
  independently rounded overflowing products/conversions are not repaired.
- Moments return count, mean and population variance (ddof=0). Centered
  multi-pass variance uses scaled differences, including a scaled mean
  retry when total overflows. Empty raises, nonfinite operand returns NaN
  mean/variance. Finite extreme deviations may overflow; no universal
  error bound. LogSumExp shifts by maximum; empty/all -Inf => -Inf,
  +Inf => +Inf unless NaN present. Moments/logsumexp require compute
  and accumulator to match; output F32/F64 is independently explicit.
- Raw reducers reject tracked inputs. New routes are serial, O(1)
  arithmetic workspace plus O(rank) for a strided cursor; deterministic
  same logical order across 1 and 4 thread contexts. Not a multithreaded
  acceleration claim. Legacy F32 sum/dot are unchanged; no gradient,
  optimizer, neural FP64, automatic adaptation, or new SIMD/ASM arithmetic
  kernel is registered. Lot 46 implements real FP64 GEMM/GEMV next.

## Qualification

`tests/test_precision_primitives.nim` exhausts 64,384 adjacent positive finite
target boundaries (including overflow), exact RNE ties and both adjacent
binary64 values, each sign, exact widening, special values and known
double-rounding counterexamples. A separately generated fixture uses exact
rational sums, separately rounded binary64 products, exact rational mean and
variance and 100-digit Decimal logsumexp. 22 cases, 1/4 thread contexts;
fixture regenerates byte-identically via Python standard library. Further
tests cover F32/F64 distinct product rounding, transient accumulation overflow,
zero/rank-0/broadcast/transposed/reversed/high-rank, malformed overflow views,
precise result dtype, tracked rejection and actual memory budget: a strided
F64 -> F16 conversion fits input+output reservations exactly (no source
materialization).

Local Nim 2.4.0 amd64 release, scalar, bounds, ASan/UBSan all passed; policy
test and existing mixed/tensor/ISA/neural reference sentinels passed.
Planner contracts pass; new test included in all four existing catalogues
(ARM portable). Shared core changes intentionally require full CI; targeted
Omnitest runs primitive profiles, independent fixture, bench, related mixed
and neural sentinels only. ARM qualification pending.

## Preliminary local conversion baseline

[64 raw samples](benchmarks/precision-lot45-local.csv), Linux x86-64, Nim
2.4.0, GCC 14.2.0, -O3, 262,144 dyadic values, one thread, same outputs in
these cases, 1 first-call/2 warmups/5 warm samples per variant. No CPU
pinning/cache flush; allocation included, compilation and input preparation
excluded. CSV SHA-256:
`03244a88681cfe0ba68902b99bcd8df195cebf15b785d57f94476b1c76bc3059`.

| Target / layout | Direct warm median ms | Via F32 warm median ms |
|---|---:|---:|
| F16 contiguous | 0.8544 | 0.9187 |
| BF16 contiguous | 0.6527 | 0.5832 |
| F16 strided | 3.1218 | 5.0349 |
| BF16 strided | 3.1468 | 4.3496 |

Peak context reservations: direct 2,621,584 B versus transit 3,670,232 B
(all four conditions), saving one full F32 intermediate (~1 MiB, 28.6% of
peak). Direct conversion is required for correct rounding irrespective of
speed; contiguous BF16 was slightly slower in this sample. No universal
speedup claim. Specialized vector conversion/strided blocking are next
optimization opportunities. The real VPS campaign will independently measure.
