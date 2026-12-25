# Lot 39 — Native 16-bit floating storage and explicit mixed precision

`Float16` (IEEE binary16) and `BFloat16` are distinct 16-bit types.
`TensorF16` / `TensorBF16` use the same aligned Storage and strided view
contracts as other TensorOf types. RNE conversions preserve signed zeros,
subnormal values and infinities; narrowing canonicalizes NaN payloads while
preserving sign. `to(Float16)`, `to(BFloat16)`, and `to(float32)` are explicit
allocating conversions. Conversion through float32 is required for other
dtypes. Low-precision tensors do not themselves support Autograd.

```nim
import nimml
let a = ones([2,4]).to(Float16)
let b = ones([4,3]).to(BFloat16)
let c = matmulReduced(a,b) # FP32 output and accumulation; compact reads

let layer = denseMixed(4,3,dpBFloat16)
let m = sequential(layer)
let opt = adam()
let scaler = lossScaler(initial=1024, growthInterval=2000)
let report = trainMixedStep(m,ones([2,4]),zeros([2,3]),
                            lossMSE(),opt,scaler,dmAutograd)
if not report.stepped: echo "Skipped step; next scale ",report.nextScale
```

## Contracts and boundaries

- `dense` remains FP32; `denseMixed` explicitly requests dpFloat16 or
  dpBFloat16. Reuses Dense's canonical Parameter, tie/freeze and optimizer
  identities. Parameters, bias, gradients, losses, moments and outputs
  remain FP32. Every forward creates compact input/weight snapshots; no
  stale weight-cache invalidation problem, and saved forward operands are
  independent across graph invocations. Mixed backward uses those operands
  and FP32 upstream gradients: straight-through (STE) derivative of rounding,
  not the mathematical derivative of the discrete quantization map.
- `matmulReduced` is a scalar portable kernel reading the 16-bit operands
  directly and using FP32 arithmetic. It supports strided input views and a
  zero contraction dimension. It does not expand all operands to FP32.
  It is an initial correctness path, **not** a hardware FP16/BF16 instruction
  implementation or a claim of acceleration; conversions plus scalar loops
  may be slower. A compact tensor payload is exactly half its FP32 payload;
  allocator overhead, FP32 master weights, gradients and optimizer state
  remain. No whole-model memory reduction claim.
- `trainMixedStep` is a separate single-batch sequential trainer, manual or
  bridged Autograd. Scales the backward seed, checks the loss and all active
  owner gradients before invoking the optimizer, unscales before clipping,
  and grows/backoffs the scale. On detected nonfinite values, it discards
  gradients and skips weight updates/moments/timestep. This is not a
  transaction over model buffers or RNG (e.g. BatchNorm/Dropout forward).
  FP32 arithmetic can still overflow inside the optimizer for otherwise
  finite extreme gradients; no promise of fully transactional optimization.
  Normal `trainStep` / `trainGraphStep` can train mixed Dense with FP32
  gradients (without dynamic scaling); accumulation with the explicit
  dynamic scaler and scaler checkpoint persistence are not implemented.
- SafeTensors F16/BF16 import reuses the same decoding routines. Existing
  FP32 checkpoint payloads still store master weights, typed v2 architecture
  records the mixed Dense policy and prebuilt load rejects precision
  mismatch. Explicit reduced-precision checkpoint export is not included.
- No autocast of arbitrary layers, no FP16 softmax or normalization,
  no mixed Transformer/CNN specialized kernels or hardware ISA dispatch
  in this lot. Do not silently convert models to low precision.

## Qualification

`tests/test_mixed_precision.nim` checks storage, strided and empty operations,
13,378 independent FP32 inputs against binary16 and BF16 reference encodings,
all non-NaN 16-bit pattern round-trips, compact GEMM, deferred cache gradients,
FP32 master updates in manual/autograd, nonfinite gradient skips, and graph
checkpoint reconstruction and mismatched precision refusal. Fixture generator
(`tools/generate_float16_oracle.py`) uses CPython struct binary16 and numerical
nearest-neighbor BF16 in double, no dependency on NimML. Generated fixture
is checked in; rerunning the generator is optional. Included early in Nimble
portable, SIMD, bounds and sanitizer suites.

```sh
bash tools/run_mixed_precision.sh release
bash tools/run_mixed_precision.sh bounds
bash tools/run_mixed_precision.sh sanitize
```

The targeted Omnitest runner publishes observations, status, fixture SHA and
source/toolchain provenance at proof depth 3. No raw private logs.

### Compact CPU GEMM (lot 48)

Reduced Linear forward/backward now share the runtime compact SIMD
contraction. FP16/BF16 storage remains 16-bit, product and ordinary
accumulation/output FP32, logical K order and independent scalar replay.
No model/optimizer precision default is changed; see
[precision contraction contracts](PRECISION_MATMUL.md) for dispatch,
scratch bounds, and the separate explicitly compensated route.
