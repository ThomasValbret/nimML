# Lot 44 — Precision boundary and CPU baseline

**Historical lot 44 contract and measurements.** Lot 45 extends this registry
with [direct casts and typed reductions](PRECISION_PRIMITIVES.md). The table
below records the lot 44 baseline, not the current coverage.

This additive API does **not** make FP64 training or adaptive selection
available yet. Legacy `Scalar`, tensors, layers and optimizers stay FP32.
The API describes exact requested storage, output, computation and
accumulation independently, with value semantics; no global setting or
allocation during policy resolution. Import `nimml` or the explicit leaf
`nimml/ops/precision_ops`. The latter exports the precision policy.

```nim
import nimml
let legacy = newPrecisionPolicy()
let compact = precisionSpec(dtFloat16, dtBFloat16,
                            dtFloat32, dtFloat32, dtFloat32)
let policy = withPrecisionOverride(legacy, precisionMatmul, compact)
let a = ones([2, 3]).to(Float16)
let b = ones([3, 4]).to(BFloat16)
let c = matmulPrecision(a, b, policy)  # TensorF32; compact CPU kernel
doAssert c.shape == @[2, 4] and c[0, 0] == 3'f32
let requested64 = newPrecisionPolicy(uniformPrecision(dtFloat64))
# Explicit FP64 storage, arithmetic and output; use matmulPrecisionAs.
```

The `precisionSpec` fields are exact dtypes (not cast instructions). Layer
override is a caller-supplied `Option[PrecisionSpec]`: operation override >
layer override > policy default, constrained by the allowed set. The actual
operand dtypes must match. No silent downcast, promotion, precision fallback,
or gradient detachment. `requiresSeparateProduct` forbids legacy fused
arithmetic; the typed compensated contract uses separately rounded products. Policy
resolution returns a value with requested spec, source, phase and kernel
family. It does not choose hardware ISA, predict error or perform an
allocation. Calls with tracked tensors or unsupported backward requests fail.
Layer/ExecutionContext policies, captured backward decisions and automatic
calibration are future lots; current explicit calls are raw forward only.

| Operation | Requested storage/compute/acc/output | Registered path |
|---|---|---|
| matmul | F32 + F32 / F32 / F32 / F32 | Existing `matmul`, hardware runtime dispatcher; scalar tails |
| matmul | F16/BF16/F32 operands, at least one compact, compute/acc/output F32 | `matmulReduced`, compact CPU SIMD or scalar, no full F32 expansion |
| sum/dot | F32 storage/compute/acc/output | Existing `sum`/`dot` (scalar or runtime SIMD) |
| matmul/matvec | Explicit F32/F64 compute, accumulator and output | Typed compensated contractions; SIMD for supported contracts, otherwise scalar |
| typed reductions | Explicit F32/F64 compute and supported accumulator | Typed scalar contracts |
| dense/norm/attention/optimizer; backward | all | Not registered here; historical FP32 training APIs unaffected |

The distinction is important: an unregistered capability is not proof that
no individual FP64 or classic ML function exists elsewhere. It is not
eligible for selection by this registry. CPU features are **not kernel
availability**. `detectCpuPrecisionFeatures` adds diagnostic F16C,
AVX-512 FP16, AVX-512 BF16, Linux ARM FP16/BF16, DotProd, SVE and cache
information; preserves baseline dispatch. F16C converts, not native FP16
arithmetic. Unsupported/unprobed platforms return false for new ARM flags.
Linux ARM DotProd uses HWCAP ASIMDDP bit 20, not HWCAP2 bit 4 (SVE bitperm).
CPUID leaf/subleaf checks and XCR0 guard x86 features. No global compiler ISA flag is introduced; lots 47–48 add isolated
ISA-specific contractions.

## Memory and microbenchmarks

`precisionStorageBytes` mirrors the raw aligned Storage allocation (including
alignment/pointer overhead, zero size and overflow checks);
`precisionStorageTotal` sums known reservations and optionally checks a budget.
These are not a complete operation memory model or RSS: tensor ref/metadata,
some existing raw allocations and OS/allocator bookkeeping are excluded.
The real positive `ExecutionContext.memoryLimit` remains the allocator
accounting mechanism. The new F32 allocating wrapper uses empty output because
the existing matmul initializes all elements even when K=0.

`tools/run_precision_policy.sh` runs release, bounds, sanitizer, scalar,
isa or bench. The short benchmark executes the actual registered kernels
on three fixed shapes, at one thread, across available scalar/native ISA
profiles, F32 and compact F16/BF16, ordinary and compensated contracts. Initialization, compilation and the exact dyadic FP64 scalar oracle
are outside the timed interval. Each variant has one first-call sample, two
warmups and five warm samples; first call is not a cache-flushed machine.
Raw CSV: wall ns, process CPU ns, input/peak allocator-accounted bytes,
first-call error. The dispatch_isa field is the configured runtime ISA for
legacy kernels (individual tails may be scalar); for compact and typed CPU
contractions it is the observed ISA and the CSV includes native cell counts.
No timing assertion or performance default is derived from these samples.
FP64 execution or native half arithmetic is not simulated. Compare raw samples
and dispersion on the same host; no claims about real-world error from this
dyadic baseline. With Omnitest depth 3 the runner saves CSV, CPU features,
provenance and exit status; ccache caches compiler objects, not test results.

### Local preliminary baseline (2026-12-24)

[96 actual raw samples](benchmarks/precision-lot44-local.csv), temporary
x86-64 Linux workspace, Nim 2.4.0, GCC 14.2.0, release `-O3` (portable executable with
isolated native kernels), one logical execution thread. Detected dispatch
AVX-512+FMA, F16C and AVX-512 BF16 true, AVX-512 FP16 false; cache sizes
unknown in this environment. No ARM measurement locally. CSV SHA-256: `5a77c55200bf96bf62e9846139ba7aad5576ad5d09b76417d924446ac285fc3a`. One repeat set
after compilation and tests; no CPU pinning/frequency control or cold cache
flush. Each variant's 5 warm samples on the 128×256×128 case:

| Variant | Wall median ms | Allocator-accounted peak bytes |
|---|---:|---:|
| F32 scalar | 2.2300 | 590184 |
| F32 auto | 0.1556 | 590184 |
| F16 compact scalar → F32 | 22.6594 | 196824 |
| BF16 compact scalar → F32 | 5.4656 | 196824 |

The compact path saved approximately 66.6% of accounted peak bytes here,
but was much slower than optimized F32; it did NOT execute native FP16/BF16
vector arithmetic. These results explicitly motivate vector conversion,
panel packing and microkernel work rather than selecting compact formats
for speed by default. All 12 first-call dyadic oracle comparisons had zero
absolute error; this deliberately exact-valued workload cannot demonstrate
general numerical superiority. Compile time isn't included. The Omnitest
campaign will measure the real VPS independently.

## Tests and CI scope

`tests/test_precision_policy.nim` covers invalid types, unsupported FP64/wide
accumulation/backward, immutable policy precedence, every supported operand
combination, actual kernels, strided/reversed operands, zero/tail shapes,
tracked rejection, negative/overflow budgets, storage alignment and exact
allocator lifetime accounting. Native and scalar contexts both exercised.
It is added to the four existing Nimble catalogues (portable, SIMD, bounds,
sanitizer; ARM uses the portable catalogue). Existing tests are untouched.
CI remains full for changes to shared CPU features, alloc, build, facade,
or the planner. Future changes only inside the two opt-in precision leaves
use the focused policy/reference/sentinel route while no legacy source
depends on them (conservative source scan); any consumer forces full until
its dependency scope is explicitly qualified. Main remains full.

See [precision roadmap](PRECISION_ROADMAP.md), [ISA contract](BACKEND_ISA.md),
and [mixed baseline](MIXED_PRECISION.md).

## Lot 46 update

The original capability table above is the historical lot 44 baseline.
Lot 45 added typed reductions (see [precision primitives](PRECISION_PRIMITIVES.md)).
Lot 46 adds actual typed GEMM/GEMV with F32/F64 compute, accumulator and
output independently selectable, including F64 storage. See
[precision matrix contractions](PRECISION_MATMUL.md) for the current routes,
destination contracts, qualification and measured CPU baseline.
