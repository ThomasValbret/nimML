# FP64 and explicit mixed-precision autograd (lot 49)

```nim
import nimml
let x = parameterOf[float64]([2,3])
let w = parameterOf[float64]([3,4])
x.fill(0.25)
w.fill(0.5)
let y = mm(x,w)
let loss = sumT(y*y)
backward(loss)
doAssert x.grad is TensorF64

let a = parameterOf[float32]([2])
let wide = castTracked(a,float64)
let narrow = castTracked(wide*wide,float32)
backward(sumT(narrow))
```

- FP64 values and adjoints have actual binary64 storage. `Tensor` remains
  FP32. Integer/FP16/BF16 `requiresGrad=true` is still rejected.
  Parameter/optimizer generalized training is not delivered in this lot.
- `castTracked` is explicit, always copies to the requested storage, and
  propagates the adjoint converted to the source FP32/FP64 type (floating
  cast VJP/STE, not the mathematical derivative of discrete rounding).
  No implicit cross-dtype operator conversion. `to` is deliberately raw
  and untracked; `detach` is an untracked storage view. Same-type tracked
  casts are identity VJPs. Half and integer casts remain raw only.
- FP64 overloads: broadcast add/sub/mul/divide, scale, exp/log/tanh/sigmoid/
  relu, sumT/meanT/dotT, mm/mv and differentiable transpose/reshape/slice/
  broadcast/contiguous. Reductions and contractions use the existing typed,
  compensated FP64 arithmetic; derivative contractions use the same ISA
  dispatch. No full-size cast through FP32. Other operations/layers are not
  automatically promoted. Empty mean is rejected; empty sum propagates
  an empty FP64 adjoint or zero through a broadcast.
- The legacy homogeneous FP32 graph keeps its reverse-DFS order and parallel
  prepare/ordered-commit scheduler. Topological traversal is iterative.
  FP64 and mixed graphs have one global postorder including explicit
  cross-dtype edges, cycle detection and serial ordered callbacks; kernels
  can still use their own CPU paths. This conservative isolation avoids
  incorrect concurrent commits through cross-dtype branches. Same-device
  storage is retained by strong typed references, not erased raw pointers.
- Gradients are first-order; intermediate adjoints are reset each backward,
  leaf adjoints accumulate until zeroGrad. Explicit seeds must have the
  output dtype/shape. Mixed traversal validates geometry and rejects
  aliased leaf gradient storage before writes. As with existing FP32,
  callers must not mutate operands/captured values during forward/backward
  or run backward concurrently on the same graph. No transactional rollback
  if allocation/callback failure occurs midway, no higher-order AD.
- Contiguous loops and strided cursors avoid unnecessary source copies.
  Broadcast reduction is ordinary FP64 accumulation. The cross edge adds
  one reference-sized field to floating tensors plus an edge object only
  for actual cross-casts. No gradient buffer for untracked storage.

## Qualification

Two fixed non-dyadic GEMMs with broadcast bias, shared nonlinear branches
and all gradients are independently derived at 75 decimal digits, with
central differences at nine selected coordinates per case. The generator
is standard-library-only; the existing PyTorch reference workflow checks
the same frozen fixture on its pinned CPU stack. A pass of Nim's offline
test is not a claim that the PyTorch job has already run.

Tests cover scalar/native, 1/4 threads, repeated backward, explicit
cross-casts in both directions, actual FP64 values beyond FP32 precision,
views/strides, empty reductions, shape and alias rejects, mixed callback
barriers, cycle reject and a 4096-node chain. Native ARM and live PyTorch
cross-check require CI evidence. Raw forward APIs from lots 44–48 remain
raw. No FP64 optimizer, AMP or policy-based automatic autograd demotion.
