## Autograd define-by-run (PyTorch-like) — graphe dynamique + topo reverse.
import std/sets
import ./[tensor, broadcast]
import ../data/rng
import ../ops/simd
import ../runtime/thread_state

# Depth counter: 0 => grad on (default), >0 => noGrad


template noGrad*(body: untyped) =
  ## Désactive temporairement le tracé (inférence / mesure).
  block:
    inc runtimeThreadState.noGradDepth
    try:
      body
    finally:
      dec runtimeThreadState.noGradDepth

proc isGradEnabled*(): bool {.inline.} = runtimeThreadState.noGradDepth == 0

# Alias used throughout plan sources
template gradEnabled*: bool = isGradEnabled()

proc makeOp*(d: Tensor, parents: seq[Tensor],
             bwd: proc(g: Tensor) {.gcsafe, closure.}) =
  attachOp(d, parents, bwd)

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

proc attachViewGrad(view, parent: Tensor; meta: ViewMeta) {.gcsafe.} =
  ## Hook enregistré sur `trackViewImpl` : vues différentiables sans copie.
  if not isGradEnabled(): return
  let p = parent
  case meta.kind
  of voReshape:
    let orig = parent.shape
    makeOp(view, @[parent], proc(g: Tensor) {.gcsafe.} =
      var gt = empty(orig)
      gt.copyInto(g)
      addGrad(p, gt))
  of voTranspose:
    makeOp(view, @[parent], proc(g: Tensor) {.gcsafe.} =
      addGrad(p, unsafeTranspose(g.contiguous).contiguous))
  of voSlice:
    let dim = meta.sliceDim
    let a = meta.sliceA
    let b = meta.sliceB
    let pshape = parent.shape
    makeOp(view, @[parent], proc(g: Tensor) {.gcsafe.} =
      var gt = zeros(pshape)
      unsafeSlice(gt, dim, a, b).copyInto(g)
      addGrad(p, gt))
  of voBroadcast:
    let pshape = parent.shape
    makeOp(view, @[parent], proc(g: Tensor) {.gcsafe.} =
      addGrad(p, unbroadcast(g, pshape)))
  of voContiguous:
    makeOp(view, @[parent], proc(g: Tensor) {.gcsafe.} =
      addGrad(p, g))

trackViewImpl = attachViewGrad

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
    let bwd = t.backwardFn
    if bwd != nil and t.grad != nil:
      bwd(t.grad)

proc detach*(t: Tensor): Tensor =
  ## Vue sans gradient (aucun parent, même buffer).
  validateGeometry(unsafeBuf(t), t.shape, t.strides, t.offset)
  result = unsafeTensor(unsafeBuf(t), t.shape, t.strides, t.offset)

proc parameter*(shape: openArray[int]): Tensor =
  result = zeros(shape)
  result.requiresGrad = true

proc initParam*(shape: openArray[int], mean = 0.0, std = 1.0): Tensor =
  result = empty(shape)
  result.randomNormalInPlace(mean, std)
  result.requiresGrad = true
