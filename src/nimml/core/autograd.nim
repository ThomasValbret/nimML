## Autograd define-by-run (PyTorch-like) — graphe dynamique + topo reverse.
import std/sets
import ./[alloc, tensor]
import ../data/rng
import ../ops/simd

# Depth counter: 0 => grad on (default), >0 => noGrad
var gNoGradDepth {.threadvar.}: int

template noGrad*(body: untyped) =
  ## Désactive temporairement le tracé (inférence / mesure).
  block:
    inc gNoGradDepth
    try:
      body
    finally:
      dec gNoGradDepth

proc isGradEnabled*(): bool {.inline.} = gNoGradDepth == 0

# Alias used throughout plan sources
template gradEnabled*: bool = isGradEnabled()

proc makeOp*(d: Tensor, parents: seq[Tensor],
             bwd: proc(g: Tensor) {.gcsafe, closure.}) =
  d.parents = parents
  d.backwardFn = bwd
  d.requiresGrad = true

proc isTracked*(t: Tensor): bool {.inline.} =
  t != nil and t.requiresGrad

proc addGrad*(t: Tensor, g: Tensor) =
  if t == nil or g == nil or t.shape != g.shape:
    raise newException(ValueError,"addGrad: incompatible gradient")
  if not t.requiresGrad: return
  let n = t.numel
  if n == 0: return
  let gc = g.contiguous
  if t.grad == nil:
    t.grad = empty(t.shape)
    t.grad.copyInto(gc)
  else:
    addPS(t.grad.basePtr, t.grad.basePtr, gc.basePtr, n)

proc zeroGrad*(t: Tensor) =
  if t != nil: t.grad = nil

proc zeroGrad*(ts: openArray[Tensor]) =
  for t in ts: zeroGrad(t)

proc backward*(loss: Tensor, seed: Tensor = nil) =
  ## Rétropropagation depuis `loss`. `seed` = gradient initial (facultatif).
  if loss == nil or not loss.requiresGrad:
    raise newException(ValueError,"backward: tensor is not tracked")
  if seed != nil and seed.shape != loss.shape:
    raise newException(ValueError,"backward: incompatible seed")
  let initial = if seed == nil: ones(loss.shape) else: seed

  var order: seq[Tensor]
  var visited = initHashSet[pointer]()
  proc dfs(t: Tensor) {.gcsafe.} =
    if t == nil: return
    let key = cast[pointer](t)
    if key in visited: return
    visited.incl(key)
    for p in t.parents: dfs(p)
    order.add(t)
  dfs(loss)
  # Fresh adjoints for every operation; only leaf gradients accumulate.
  for t in order:
    if t.backwardFn != nil: t.grad = nil
  addGrad(loss,initial)

  for i in countdown(order.len - 1, 0):
    let t = order[i]
    if t.backwardFn != nil and t.grad != nil:
      t.backwardFn(t.grad)

proc detach*(t: Tensor): Tensor =
  ## Vue sans gradient (aucun parent, même buffer).
  result = Tensor(buf: t.buf, shape: t.shape, strides: t.strides, offset: t.offset)

proc parameter*(shape: openArray[int]): Tensor =
  result = zeros(shape)
  result.requiresGrad = true

proc initParam*(shape: openArray[int], mean = 0.0, std = 1.0): Tensor =
  result = empty(shape)
  result.randomNormalInPlace(mean, std)
  result.requiresGrad = true
