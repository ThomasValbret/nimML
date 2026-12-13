## Shared neural layer contract + optional Autograd bridge (audit E5).
##
## Differentiation contract:
## 1. Manual (default): `forward` / `backward` accumulate into `Layer.grads`.
##    Prefer `manualBackward` when a guard against mixing is desired.
## 2. Bridged: `bindAutograd` then `applyLayer` attaches one define-by-run node
##    per forward. `Tensor.backward` runs `Layer.backward` exactly once and
##    `addGrad`s into leaf parameters / inputs — no double accumulation.
## Mixing `bindAutograd` with a direct `manualBackward` outside the bridge raises.
import ../core/[alloc, tensor, autograd]
import ../ops/elementwise

type
  Layer* = ref object of RootObj
    name*: string
    training*: bool
    params*: seq[Tensor]
    grads*: seq[Tensor]
    cacheY*: Tensor
    autogradBound*: bool ## bridge owns backward; use applyLayer + Tensor.backward

var gBridgeDepth {.threadvar.}: int

method forward*(l: Layer, x: Tensor): Tensor {.base.} =
  raise newException(ValueError, "forward: unsupported layer")

method backward*(l: Layer, gy: Tensor): Tensor {.base.} =
  raise newException(ValueError, "backward: unsupported layer")

proc zeroLayerGrads*(l: Layer) =
  for g in l.grads:
    if g != nil: g.fill(0.0)
  if l.autogradBound:
    for p in l.params:
      zeroGrad(p)

proc sgdStep*(l: Layer, lr: Scalar) =
  for i in 0..<l.params.len:
    axpy(l.params[i], l.grads[i], -lr)

proc bindAutograd*(l: Layer) =
  ## Mark layer parameters as Autograd leaves and claim the bridge contract.
  l.autogradBound = true
  for p in l.params:
    if p != nil: p.requiresGrad = true

proc unbindAutograd*(l: Layer) =
  l.autogradBound = false
  for p in l.params:
    if p != nil: p.requiresGrad = false

proc layerHasTrackedParams*(l: Layer): bool =
  for p in l.params:
    if p != nil and p.requiresGrad: return true
  false

proc manualBackward*(l: Layer, gy: Tensor): Tensor =
  ## Manual path with anti-mix guard for autograd-bound layers.
  if l.autogradBound and gBridgeDepth == 0:
    raise newException(ValueError,
      "layer '" & l.name & "' is autograd-bound; use applyLayer and Tensor.backward")
  backward(l, gy)

proc applyLayer*(l: Layer, x: Tensor): Tensor =
  ## Forward; when tracing and the layer is bound (or the input is tracked),
  ## attach a single Autograd node whose backward delegates to Layer.backward.
  if layerHasTrackedParams(l) and not l.autogradBound:
    raise newException(ValueError,
      "layer '" & l.name & "': call bindAutograd before tracking parameters")
  let wantGraph = isGradEnabled() and (isTracked(x) or l.autogradBound)
  if not wantGraph:
    return forward(l, x)
  var y: Tensor
  noGrad:
    y = forward(l, x)
  result = y
  let xx = x
  let ll = l
  var parents: seq[Tensor] = @[x]
  for p in l.params:
    if p != nil and p.requiresGrad:
      parents.add(p)
  makeOp(result, parents, proc(g: Tensor) {.gcsafe.} =
    inc gBridgeDepth
    try:
      for gr in ll.grads:
        if gr != nil: gr.fill(0.0)
      var dx: Tensor
      # Layer.backward implementations are not annotated {.gcsafe.}; the bridge
      # owns the call stack for a single synchronous contribution.
      {.cast(gcsafe).}:
        dx = backward(ll, g)
      if xx.requiresGrad:
        addGrad(xx, dx)
      for i, p in ll.params:
        if p != nil and p.requiresGrad and i < ll.grads.len and ll.grads[i] != nil:
          addGrad(p, ll.grads[i])
    finally:
      dec gBridgeDepth)

proc pullAutogradGrads*(l: Layer) =
  ## Copy current Layer.grads into param.grad via addGrad (unbound workflows).
  for i, p in l.params:
    if p != nil and p.requiresGrad and i < l.grads.len and l.grads[i] != nil:
      addGrad(p, l.grads[i])

method afterTrainStep*(l: Layer) {.base.} =
  ## Hook post-optimiseur (ex. invalider les caches KV d'un LM).
  discard

proc bridgeDepth*(): int {.inline.} = gBridgeDepth
