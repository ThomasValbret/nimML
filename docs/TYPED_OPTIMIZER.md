# Typed parameter ownership and optimizer (lot 50)

This is an opt-in CPU API, exported by `nimml`. Existing FP32
`Parameter`, `Optimizer`, layers, `fit`, and checkpoints are unchanged.

```nim
import nimml
let precision = parameterPrecision(storage = dtFloat16, master = dtFloat64,
  gradient = dtFloat64, state = dtFloat32, compute = dtFloat64)
let p = newTypedParameter("encoder.W", onesOf[float64]([2, 2]), precision)
let opt = newTypedOptimizer(typedAdamWConfig(lr = 0.001), [p])
let leaf = p.trackedValue(float64)
backward(sumT(leaf.tensor * leaf.tensor), fullOf[float64]([1], 1024.0))
p.accumulateTracked(leaf)
let result = opt.step(lossScale = 1024.0)
```

- Storage: FP16, BF16, FP32 or FP64. Master, gradient accumulation, optimizer
  state, and update arithmetic: independently FP32 or FP64. All 64
  assignments are deliberate caller choices; defaults are FP32. Initial
  weights must exactly match the master dtype. No half or integer adjoints.
- The owner copies the input once using logical strides. When storage and
  master agree they share one allocation. Otherwise storage is rounded
  directly from the rounded master; F64-to-half does not transit F32.
  Frozen owners allocate neither gradients nor optimizer moments.
- `valueAs`, `masterAs`, `gradientAs`, and `momentAs` are exact-dtype
  **copies**, so callers cannot mutate canonical buffers. `trackedValue`
  is an explicit isolated FP32/64 forward leaf (widened compact value,
  not a differentiable half cast). One token can contribute once; stale,
  foreign and unbackpropagated tokens are refused. Raw `accumulateGrad`
  accepts logical-strided FP32/64 gradients, rounding each term and
  accumulating in the configured gradient dtype. Reuse one consistent loss
  scale across the microbatches, then specify the divisor explicitly.
- Tied owners are deduplicated by reference and key, independent objects
  with the same stable key are rejected. Counters belong to each optimizer
  slot and advance only for active owners. Absence of gradient differs
  from an explicitly accumulated zero gradient (which can apply decay).
  Bind one optimizer per training session; simultaneous mutation, concurrent
  steps, and changing precision/trainability in place are not supported.

## Update arithmetic and atomicity

SGD uses coupled weight decay, optional momentum with zero initial state
(no dampening or Nesterov). AdamW uses decoupled weight decay, two moments
and per-owner bias correction. The state is rounded to its declared dtype
before use in the update, not merely when saved. Computation happens in the
selected FP32/FP64 type; cast overflow is detected, not silently clamped.
The master is rounded before conversion to storage. Gradient division
is sequential: loss scale then divisor, both in the compute dtype.

Preallocate moment buffers at optimizer construction; reuse them throughout.
A step scans **all** active owners for finite gradients, proposed moments,
masters and storage conversions, then repeats the same calculation to
commit. Overflow anywhere skips the entire optimizer update: no changed
weights, moments, counters, or gradients. By default clear gradients only
after success; on skip caller may clear/recompute them and lower the loss
scale. This is intentionally two passes (constant scratch per element,
no full-size copies, zero accounted tensor allocations after warmup).
The check assumes exclusive access and a stable floating-point environment.
The typed loop is portable scalar arithmetic; no new SIMD/ASM speedup
claim. Future lot: specialized SIMD/ISA paths measured against this contract.
The existing FP32 dynamic scaler is unchanged; this API consumes an explicit
scale so callers can implement their own loss scaling schedule.

## Reprise

`typedSnapshot(opt)` returns a standalone JSON object with schema
`nimml-typed-optimizer/v1`. Its binary32/binary64 buffers and hyperparameters
use fixed-width hexadecimal encodings, including signs and pending
nonfinite gradients; master, moments, pending gradient buffers, per-owner
step counts, keys, shapes, trainability and all five precision types survive.
Storage is reconstructed from the master. `restoreTypedOptimizer` builds
a new registry and optimizer, never mutates a live one on parse/validation
failure. Use `parameters()` to retrieve the canonical restored owners (and
rebind tied graph slots by key). The snapshot does not contain model graph,
RNG, live autograd tokens, scheduler or scaler state. It is not the legacy
model checkpoint format. JSON is explicit diagnostic/restart serialization
and costs O(n) host memory; a streaming binary format and atomic on-disk
replacement remain future work.

## Qualification

Independent 75-digit Decimal trajectories (SGD and AdamW), 64 assignments
with dyadic expectations for both optimizers, mixed-state error bounds,
FP64 sub-F32 increments, frozen/tied/missing gradient owners, loss-scale
and microbatch accumulation, late compact/state/NaN overflow rollback,
strided buffers and copied accessors, real FP64 backward, stale leaf
rejection, exact serialization and resume. Release, bounds, sanitizer and
forced-scalar profiles; legacy parameter/accumulation/checkpoint tests
remain in the suite. No throughput or universal precision advantage claimed.
