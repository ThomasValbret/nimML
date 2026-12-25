# Lots 46–47 — contractions matricielles typées, CPU SIMD compensé

The lot 45 primitive contracts now apply to raw GEMM and GEMV. Existing F32
GEMM and compact F32-accumulator GEMM retain their existing routes. No global
dtype settings. The ordered scalar reference is retained for every contract.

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
  keep historical arithmetic and dispatch. GEMV uses the compensated typed family; there is no legacy GEMV route here.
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
- Typed contractions are serial and deterministic across context thread counts.
  The analytic gradient identities in tests use raw matmuls; no tracked
  FP64 autograd, layer conversion, optimizer or calibrated adaptive
  selection yet.

## Lot 46 validation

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

## Lot 46 CPU baseline, not a speedup claim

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
The published VPS run [1536](https://github.com/ThomasValbret/Omnitest/blob/results/runs/run-20261224T180738-35ef30e9dbdf1352/report.md)
passed 7/7. Its warm median contiguous 64×128×64 FP64 scalar was 6.059
ms; mixed FP32 product / FP64 accumulator 5.902 ms; widened product
5.890 ms; historical FP32 0.033 ms. These are historical observations, not
an equivalent precision comparison.

## Lot 47 — ordered SIMD (no arithmetic contract change)

- New registered family `precisionTypedCpu` (enum appended, old ordinal
  values unchanged): F64×F64 product/accumulator/output F64; F32×F32
  with independently selected product F32 or F64, accumulator/output F64.
  All other contracts keep their existing scalar/legacy routes. A family
  is not a guarantee of actual SIMD execution on any shape or machine.
- C compiler vector types, isolated translation unit, AVX2 (4 lanes),
  AVX-512 (8), AArch64 NEON (2). Runtime dispatch uses the existing
  ExecutionContext/CPU feature resolver, revalidates CPU/OS once per
  eligible contraction, and never enables unsupported instructions.
  `nimmlForceScalar`, unsupported compiler/ISA, small K (<8), incomplete
  vector groups and remaining shapes use the reference. No global
  `-march=native`, no fast-math, C contraction/reassociation disabled.
  The same separate product is computed in each lane, including FP32
  product rounding before widening. Each lane maintains its own total/
  correction and processes K in the original order; no horizontal
  reassociation or FMA. Nonfinite SIMD end states are not written and
  are replayed by the existing scalar oracle (including scaling).
  IEEE final value semantics are checked; floating-point trap/exception
  flag equivalence is not part of this contract.
- Fixed conservative 8-row × 64-column tiles for contiguous RHS lanes;
  A-row lanes favored for transposed lhs/GEMV. Strided/gathered and
  negative/broadcast layouts read the original validated views. Vector
  state and small gather locals only; no packing/heap allocations and
  no full-size input copies. Tail cells scalar. Into still writes a
  preallocated destination without storage allocation. No K-panel
  partial-sum rounding. Tiling/ISA selection not yet calibrated to cache
  capacity or frequency, threading still serial.
- `lastTypedContractionStats()` is a thread-local observation, for the
  last *raw typed contraction*, of selected ISA, successful native
  cells, scalar cells (including replays) and replayed cells. Does not
  trace the historical FP32 route or assert that all cells were SIMD.
  Empty contractions have no arithmetic cells. A fallback is not a
  silent change of dtype.
- The existing primitive tests now check scalar-vs-native bitwise
  equality (NaN class rather than payload) over three contracts,
  5 backend requests, row/column vectorization, tails, accumulator
  overflow, nonfinite lanes, mixed product rounding, signed zero,
  subnormal values, negative/broadcast strides, into/add and GEMV.
  Native cell/replay counters prevent a scalar-only false pass on
  supported hardware. The independent integer oracle is retained.
  Explicit unsupported backend requests must safely fall back.
- On GCC 14.2 x86, disassembly of the C translation unit shows
  `vmulpd`/`vmulps` YMM/ZMM and no fused multiply-add, even with
  compiler default contraction enabled. Native instructions are
  compiler-generated, not hand-written ASM. AArch64 runtime qualification
  is delegated to the existing ARM CI; no ARM performance claim yet.

`bash tools/run_precision_primitives.sh matrixbench` compares identical
contracts in backendScalar and each supported native ISA, on four shapes
(including M=1 and N=1) and both layouts, with first/warmup/warm measures,
accounted memory and actual cells/ISA. It also retains the historical
FP32 (non-equivalent arithmetic) observation. No performance threshold
on shared CI runners.

### Local lot 47 results (25 December 2026)

Nim 2.4.0, GCC 14.2.0, Linux amd64 Intel Xeon Platinum 8573C, one
thread. Release, checked bounds, ASan/UBSan, forced scalar, policy and
10 planner tests passed. AVX2 and AVX-512 actually executed; 4,428
finite F64 SIMD cells and 116 scalar-replayed cells per selected native
backend across the new parity suite. For F32 storage each product
contract exercised 4,476 finite native cells and 68 replays.
Scalar-only requests report zero native cells. ARM not run locally.

[728 raw samples](benchmarks/precision-lot47-local.csv), SHA-256
`9a3ae076e90fe4a78fb6f6b34dcfdd52610eeb2bd904e52bbded00332800cf90`.
Final benchmark binary executed after the focused compiles finished,
without recompilation, on a shared host without CPU affinity or frequency
isolation. Warm medians (ms), contiguous 64×128×64, allocation included:

| Storage / compute / acc / result | Scalar | AVX2 | AVX-512 | Peak accounted bytes (all three) |
| --- | ---: | ---: | ---: | ---: |
| F32/F32/F64/F64 | 9.125 | 0.548 | 0.416 | 98520 |
| F32/F64/F64/F64 | 9.797 | 0.780 | 0.604 | 98520 |
| F64/F64/F64/F64 | 8.544 | 0.330 | 0.681 | 164056 |

All 4,096 output cells in these native rows were computed by SIMD.
For the F64 AVX2 row, 0.324–1.370 ms range, scalar 6.898–13.915 ms;
AVX-512 0.359–1.909 ms. The median advantage on this machine is about
26× AVX2 vs equivalent F64 reference. FP32 legacy median 0.035 ms,
147816 accounted bytes, different arithmetic; not directly comparable.
The F64 SIMD path is still slower than legacy FP32. AVX-512 is not
universally fastest, so retain explicit context backend overrides and
measure on the actual VPS before tuning automatic thresholds. No
performance guarantee, cross-host comparison, PyTorch superiority,
energy claim or automatic calibration is inferred from this run.

## Lot 48 — compact CPU contraction

The existing reduced linear layer / `matmulReduced` path keeps its
uncompensated, logical-K FP32 accumulation; products are separately rounded
(no FMA). The explicit typed path retains Neumaier compensation and scalar
scaling replay. Both use a shared compact kernel for F16/BF16/F32 storage
pairs with FP32 product, accumulator and output (typed path also accepts
F32/F32). No change to FP64 routes or storage selection.

- AVX2 (8 cells), AVX-512 (16), AArch64 NEON (4), hardware-validated dispatch
  once per operation. F16C conversion only when CPUID/OS state permit it;
  otherwise vector integer decode, including F16 subnormals. BF16 widening
  is integer shift, not BF16 dot-product. No half-precision arithmetic.
- Up to four rows share one decoded vector; only a 4×64 FP32 stack panel
  (1024 bytes), plus fixed SIMD states/gathers. No full-size expansion,
  heap scratch, persistent weight cache or extra output allocation.
  Row/column orientation handles GEMV, transposes, signed/broadcast strides.
- Complete lanes only; scalar for K < 8, insufficient output width, tails,
  unsupported ISA/compiler, or nonfinite lanes. K order unchanged; no
  reassociation. NaN payload may differ, classification is preserved.
- `precisionCompactCpu` denotes the non-compensated kernel family, and
  `precisionTypedCpu` the explicitly compensated family, not a promise of
  SIMD. `lastReducedContractionStats()` / `lastTypedContractionStats()`
  give actual ISA, finite native and scalar/replayed cells, F16C usage.

Qualification: exhaustive 65,536 bit patterns for each compact format per
available decoder (including the portable F16 path on F16C hardware),
mixed pairs, K panels and output tails, exceptional/scaled replay,
strided GEMM/GEMV, destination accumulation and memory accounting.
Benchmarks keep identical storage and numerical contracts when comparing
scalar and SIMD, report raw warm samples and actual native cells. ARM
execution requires native CI/campaign evidence. No universal speedup or
automatic precision demotion is implied.

Lot 49 adds an explicit tracked FP64 `mm`/`mv` wrapper over these raw
kernels, including their transposed derivatives. The raw entry points
remain untracked; see [AUTOGRAD64.md](AUTOGRAD64.md).
