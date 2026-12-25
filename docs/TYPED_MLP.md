# Typed MLP training (lot 51A)

The first end-to-end typed NN vertical is opt-in. It reuses `TypedParameter`,
`TypedOptimizer` and the ordered, strided CPU contraction kernels. No new
implementation of the historical FP32 `Model`, `Layer` or `fit` hierarchy
is used. A small sequential composition of typed Dense specifications
is supported in **strict FP32 and strict FP64**, with identity, ReLU,
tanh, sigmoid, mean squared error, manual and Autograd backward, and SGD
or AdamW. Every owner must have matching storage/master/gradient/state/
compute dtype; a mixed assignment is rejected, not silently widened or
narrowed. Compact FP16/BF16 parameters and normalization/cross-entropy
are not yet wired into this vertical.

```nim
import nimml
let d = dtFloat64
let pp = parameterPrecision(d,d,d,d,d)
let w1 = newTypedParameter("mlp.0.W", fullOf[float64]([3,4], 0.1), pp)
let b1 = newTypedParameter("mlp.0.b", zerosOf[float64]([4]), pp)
let w2 = newTypedParameter("mlp.1.W", fullOf[float64]([4,2], 0.2), pp)
let b2 = newTypedParameter("mlp.1.b", zerosOf[float64]([2]), pp)
let model = newTypedMlp([typedDense(w1,b1,taTanh),typedDense(w2,b2)],float64)
let opt = newTypedOptimizer(typedAdamWConfig(),model.parameters)
let x = onesOf[float64]([8,3])
let y = zerosOf[float64]([8,2])
let result = model.trainMseStep(opt,x,y,tdmAutograd)
doAssert result.update.status == typedApplied
let prediction = model.predict(x)
```

Weights above are illustrative, not a random initializer recommendation.
`trainMseStep` validates the optimizer's exact owner identity set, refuses
existing pending gradients and does one globally checked update. Its
`batch.sumSquared / batch.elements` is the mean loss. For unequal
microbatches, call `accumulateMse` with the same explicit lossScale and
sum the accepted `batch.elements`; call `opt.step(lossScale=...,divisor=...)`
with the total element divisor. Capture of the input gradient is opt-in;
it is the scaled **sum-loss** derivative, not mean-loss derivative.
Callers must discard/recompute accumulated microbatches when their
training policy requires rejecting a whole multi-batch group.

## Numeric and lifetime contract

- Strict arithmetic in F32 or F64; Dense uses separately rounded products,
  ordered compensated accumulation and the existing per-ISA dispatch.
  Bias addition and activation in place on the allocated result. MSE uses
  a single residual, an ordered compensated sum of squares; scalar
  activation derivative uses saved output, not copied preactivations.
  Manual backward reuses the incoming adjoint where safe, retains only
  activations needed for backward. Autograd runs actual `makeOp`/backward
  callbacks for each Dense+activation and loss, sharing the same VJP
  kernels, with isolated graph metadata. It is not a relabelled call to
  the manual training loop.
- Scoped `TypedRead[F]` objects hold the owner and its generation for a
  synchronous operation. Raw canonical tensors/pointers never escape
  these readers: only matrix contraction and in-place bias on a distinct
  caller-owned output are exposed. A pinned owner prohibits optimizer
  step or direct gradient mutation; handles expire on scope exit even
  after exceptions. Scope discipline assumes exclusive access, not
  a synchronization primitive for concurrent calls from different threads.
- Public snapshot accessors and `trackedValue` still clone as before.
  The MLP's inner graph does not expose canonical parameter leaves;
  callbacks produce per-owner staged gradients. Tied owners use one
  canonical slot, frozen owners have no gradient/moment allocation.
  First gradient contribution adopts the GEMM output, further tied
  contributions accumulate in place; one staged buffer per active owner
  is intentional to preserve all-or-nothing batch accumulation.
- `commitReadGradients` checks all proposed accumulated gradients before
  mutating any supplied owner. Duplicate and already committed tokens,
  stale readers, invalid shapes/dtypes, and nonfinite contributions or
  accumulated overflow are rejected. A nonfinite preactivation is rejected
  even if a saturating nonlinearity would mask it. On allocation failure
  before commit, previous pending gradients and weights remain unchanged.
  The optimizer retains its independent global step preflight including
  moments/master/storage overflow. A skipped optimizer step leaves pending
  gradients for the caller to clear/recompute.
- Prediction returns a separate untracked output; caller input/target
  must remain unchanged during the synchronous call. No higher-order AD,
  general graph API, automatic precision selection, or automatic dynamic
  scaler. Restore the standalone typed optimizer snapshot, rebind the
  model topology using restored owners by key; the topology itself is
  not serialized by this API.

## Memory and performance verification

The historical `bufferAllocCount` counts FP32 only. This lot adds
`tensorAllocationCount` / `resetTensorAllocationCount` for all normal,
nonempty counted storage allocations without changing historical semantics.
Scratch allocations excluded by the existing flag remain accounted by
the context memory budget. Previous FP64 zero-allocation checks using
the older counter were insufficient; lot 50's optimizer tests now check
all 64 assignments for SGD/AdamW using the corrected counter.

For a two-stage MLP, prediction allocates exactly two tensor buffers,
regardless of parameter size; training allocates activations and staged
gradients but does not clone canonical weights. The optimizer allocates
no new counted tensor buffers during a step. Allocation failures are
also tested in a context too small to hold backward gradients, not
merely inferred from the counter. Context accounting is distinct from
process RSS or Python/Nim runtime heap overhead.

`tools/run_typed_mlp.sh bench` observes first/warmup/warm timings for
prediction, forward+backward and step separately; two modes, two dtypes,
three shapes, scalar/auto, 1/4 threads. Reports actual last-forward
contraction ISA/cells, normal tensor allocations and context peak/resident
memory. No new handwritten ASM, unsafe global ISA flags or fast-math.
The CI reference job runs the same native benchmark and matched PyTorch CPU
AdamW workload on the same runner, measuring public API wall times including
runtime overhead, not compilation. PyTorch uses its own native CPU backend
and Autograd; ratios for the manual Nim path are a comparison of the same
training task, not identical differentiation machinery. Three warm samples
are diagnostic, not a universal performance claim.

## Qualification

`tools/typed_mlp_oracle.py` constructs independent Decimal75 trajectories
with inputs converted from the **exact binary64** representations in the
fixture. Three cases (including shape large enough for native SIMD),
ten optimizer steps across three independent trajectories per mode/dtype, SGD momentum/coupled decay
and AdamW decoupled decay; compare predictions, loss, dX, all gradients,
updated weights, moments and counters. FP32 uses the same FP64 oracle
with a tolerance appropriate to storage/arithmetic, not a claim that every
value is correctly rounded. Real pinned PyTorch CPU trajectories are
computed in the CI job, paired fail-closed by case/dtype/mode/step/field,
and include absolute/relative/ULP differences and counts closer to oracle.
The PyTorch comparison and ARM qualification are remote, not inferred
from local Decimal matches.

Additional cases: shared weights/bias, frozen, unequal microbatches,
strided inputs/targets, stale/double-commit pin, read-pinned optimizer,
late nonfinite and combined-gradient overflow, preactivation overflow
under tanh, partial accumulation rollback under memory limits, numerical
finite difference, sub-F32 increment, typed snapshot resume with tied
owners, normal tensor allocation counts and fully released memory account.

### Local baseline (Nim 2.4.0, shared amd64 host)

All 240 raw samples: [CSV](benchmarks/precision-lot51-local.csv).
Illustrative medians of three warm samples, batch 32, dimensions
128→128→64, one thread, manual backward:

| Precision | Backend | Predict ms | Forward+backward ms | AdamW step ms |
|---|---|---:|---:|---:|
| FP32 | scalar | 9.150 | 39.019 | 2.425 |
| FP32 | auto (last forward AVX-512) | 0.670 | 1.704 | 2.180 |
| FP64 | scalar | 12.490 | 29.746 | 3.577 |
| FP64 | auto (last forward AVX-512) | 0.881 | 1.820 | 2.891 |

This is a diagnostic same-workload comparison within NimML. The scalar
optimizer is now a substantial fraction of the native training path.
The FP32 route here is the **ordered compensated** path, not the
historical fast FP32 GEMM. On this shape the manual path uses two prediction
allocations, eight forward/backward allocations, zero step allocations;
Autograd uses more intermediates (15 FP32 / 16 FP64). Accounted peak
reserved memory is roughly 647 KiB FP32 and 1291 KiB FP64 in manual mode
(raw 662056 and 1322024 bytes; not process RSS). Shared-host noise and
small sample count prohibit a general speed ranking; the paired CPU
workflow will provide actual PyTorch observations.

## Optimisations CPU suivantes

Les mesures ci-dessus constituent le reçu historique du lot 51A. Voir [lot 51-CPU](TYPED_CPU_OPTIMIZATION.md) pour le comparatif exact avant/après des optimisations de l’optimiseur et des contractions.

## Normalized classification (51B)

See [TYPED_NORM_LOGITS.md](TYPED_NORM_LOGITS.md) for the opt-in Dense → LayerNorm → activation stage, class-index logits loss and normalized SGD/AdamW vertical. Existing plain Dense/MSE calls retain their contract.
