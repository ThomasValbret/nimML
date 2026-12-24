# Lot 46 — contractions matricielles typées, CPU scalaire de référence

The lot 45 primitive contracts now apply to raw GEMM and GEMV. Existing F32
GEMM and compact F32-accumulator GEMM retain their existing routes. No global
dtype settings or native CPU ISA changes.

```nim
import nimml
let policy = newPrecisionPolicy(uniformPrecision(dtFloat64))
let a = onesOf[float64]([3,5])
let b = onesOf[float64]([5,2])
let c = matmulPrecisionAs(a,b,policy,float64)
let y = matvecPrecisionAs(a,onesOf[float64]([5]),policy,float64)
matmulPrecisionInto(c,a,b,policy,add=true)

let p = newPrecisionPolicy(precisionSpec(dtFloat32,dtFloat32,
  dtFloat64,dtFloat32,dtFloat64,separateProduct=true))
let z = matmulPrecisionAs(a.to(float32),b.to(float32),p,float64)
```

- GEMM requires rank two and compatible inner dimensions; GEMV requires a
  matrix and rank-one vector. Both accept any floating storage pair
  (F16/BF16/F32/F64) and F32/F64 product, accumulator and result types.
  FP16/BF16 arithmetic and output are not registered by this lot.
- Same policy priority as before (operation override > layer override >
  default). The typed GEMV registry uses the appended `precisionMatvec` enum
  member; existing enum ordinals are preserved. Raw `matmulAs`, `matvecAs`,
  `matmulIntoAs`, `matvecIntoAs` also accept compile-time compute/acc/output.
- Typed scalar: convert operands to compute type, round product separately
  (volatile barrier, no contraction), convert product to accumulator type,
  Neumaier compensated sum in logical K order, cast final result to output.
  If finite accumulator terms alone produce overflow, replay scaled terms;
  not a superaccumulator or an unconditional error guarantee. Products
  already overflowing before accumulation cannot be recovered. NaN propagates,
  opposite infinities yield NaN, zero K overwrites with +0. The optional
  separateProduct flag forbids FMA; the typed scalar route always uses
  separate product even if FMA was permitted.
- `matmulPrecision` remains a wrapper returning F32 and rejects a different
  requested output type. Uniform F32 GEMM and existing compact-F32 GEMM
  keep historical arithmetic and dispatch. GEMV uses typed scalar on all
  policies; no claim that the legacy GEMV kernel is selected here.
- Into APIs overwrite by default. In add mode, the old output element is
  converted to accumulator type as the first compensated term; no extra
  rounding of the standalone product sum to destination format. Zero K
  in add mode preserves all old bits. Require contiguous, correctly shaped,
  untracked destination. Reject same storage as either same-type operand
  even for disjoint views; deliberately refuse arbitrary overlapping output
  layouts. Validate before any write. Unsafe fabricated cross-type storage
  aliases are outside the tensor contract. Read-only inputs may alias.
- Geometry checked before hot loops; absolute storage indices support
  transpose, negative/zero strides and offsets; no per-cell view, full
  input materialization, zero-fill for nonempty overwrite or heap scratch.
  Allocating route reserves exactly one output storage; into reserves no
  storage. O(1) arithmetic workspace and small shape metadata. Allocator
  accounting covers storage, not process RSS or object metadata.
- Typed scalar is serial and deterministic across context thread counts.
  The analytic gradient identities in tests use raw matmuls; no tracked
  FP64 autograd, layer conversion, optimizer, native SIMD or adaptive
  selection yet.

## Validation

Extended existing precision primitive test (no new full test catalogue):
16 independent exact dyadic/integer GEMM/GEMV cases across contexts 1/4,
including M=1, prime/tail K/N, zero M/K/N, transposed, negative/zero strides,
offsets, compact input, separate F32/F64 product residual, nonfinite,
intermediate accumulator overflow recovery, zero-K add, alias/geometry/
tracked/output rejection, exact storage budget and analytic derivatives
with exact finite differences for A. Existing 64,384 conversion boundaries
and 22 reduction oracles still run. Local Nim 2.4.0 AMD64 release, forced
scalar, bounds, ASan/UBSan and historical precision policy test pass.
Planner tests pass. No ARM run locally; the existing portable ARM CI will
qualify the new test. CI scanner tracks new public entry points so later
facade consumers cannot bypass wider coverage.

## CPU baseline, not a speedup claim

`bash tools/run_precision_primitives.sh matrixbench` checks exact dyadic
integer references, records 210 samples: 3 shapes × 2 input layouts × 5
contracts × 7 repetitions. One first call, one warmup, five warm samples.
Same machine, same exact inputs, single thread, Nim 2.4.0/GCC 14.2.0 AMD64,
-O3; no affinity or frequency isolation. Input preparation, compilation and
reference checking excluded; allocating variants include output allocation.
CSV: [raw samples](benchmarks/precision-lot46-local.csv)
SHA-256 `364a3c9fe76ed2801331cc164cf02e16489cc71a0b421d6dd812daaf5a40f380`.

Example shape 64×128×64 (warm median milliseconds):

| Storage / compute / acc / result | Contiguous | Transposed | Peak accounted bytes contiguous / transposed |
| --- | ---: | ---: | ---: |
| legacy F32/F32/F32/F32 | 0.039 | 0.097 | 147816 / 213496 |
| F32/F32/F64/F64 | 5.091 | 5.363 | 98520 / 98520 |
| F32/F64/F64/F64 | 6.747 | 4.874 | 98520 / 98520 |
| F64/F64/F64/F64 | 6.221 | 4.508 | 164056 / 164056 |
| F64/F64/F64/F64 into | 4.736 | 4.953 | 164056 / 164056 |

The legacy kernel is SIMD-optimized, the new reference uses scalar
compensation and a separate-product rounding barrier. These are different
arithmetic contracts, not a like-for-like ISA speedup comparison. The
reference is much slower; the mixed route reserves exactly input+output
storage and the tested F64 route avoids full transpose copies. Into
reuses output storage; its peak includes the preallocated destination.
Run on the actual VPS before choosing thresholds. Lot 47: block and
vectorize strict separate-product contractions with verified native ISA,
tails/fallback and explicit numerical error comparison; keep this scalar
reference for every optimized route.
