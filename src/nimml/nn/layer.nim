## Shared neural layer contract + optional Autograd bridge (audit E5).
##
## Differentiation contract:
## 1. Manual (default): `forward` / `backward` accumulate into `Layer.grads`.
##    Prefer `manualBackward` when a guard against mixing is desired.
## 2. Bridged: `bindAutograd` then `applyLayer` attaches one define-by-run node
##    per forward. `Tensor.backward` runs `Layer.backwardCtx` once per node into
##    a contribution scratch, then **accumulates** into durable param / Layer
##    grads (`addGrad` / `axpy`) — never zeroes those buffers per contribution
##    (shared weights and a future unified Parameter.grad registry).
## Mixing `bindAutograd` with a direct `manualBackward` outside the bridge raises.
##
## Execution context (shared weights / deferred backward):
## - Parameters and accumulated grads live on the shared `Layer`.
## - Per-forward caches (inputs, masks, activations) live in a `LayerCtx`
##   produced by `forwardCtx` and consumed by `backwardCtx`.
## - `applyLayer` captures that ctx in the Autograd closure so two forwards of
##   the same layer keep independent caches.
## - High-level `forward`/`backward` keep a single ephemeral `runCtx` for the
##   sequential (non-reentrant) manual path.
## - Scratch buffers reused via `prepareOptimizations` stay on the layer for the
##   sync path and must not be captured by a deferred backward.
import ../core/[alloc, tensor, autograd]
import ../ops/elementwise

type
  LayerCtx* = ref object of RootObj
    ## Opaque per-forward execution state. Subtyped per layer.

  Layer* = ref object of RootObj
    name*: string
    training*: bool
    params*: seq[Tensor]
    grads*: seq[Tensor]
    cacheY*: Tensor ## legacy activation cache; prefer LayerCtx when migrated
    runCtx*: LayerCtx ## ephemeral ctx for simple forward/backward API
    autogradBound*: bool ## bridge owns backward; use applyLayer + Tensor.backward

var gBridgeDepth {.threadvar.}: int

method forward*(l: Layer, x: Tensor): Tensor {.base.} =
  raise newException(ValueError, "forward: unsupported layer")

method backward*(l: Layer, gy: Tensor): Tensor {.base.} =
  raise newException(ValueError, "backward: unsupported layer")

method forwardCtx*(l: Layer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] {.base.} =
  ## Legacy shim for unmigrated layers: execution state remains on `l`.
  (forward(l, x), LayerCtx())

method backwardCtx*(l: Layer, ctx: LayerCtx, gy: Tensor): Tensor {.base.} =
  ## Legacy shim: ignore ctx and use layer-stored caches.
  discard ctx
  backward(l, gy)

proc stashRunCtx*(l: Layer, ctx: LayerCtx) {.inline.} =
  l.runCtx = ctx

proc takeRunCtx*(l: Layer): LayerCtx {.inline.} =
  result = l.runCtx
  l.runCtx = nil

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
  ## attach a single Autograd node whose backward uses the per-forward ctx.
  if layerHasTrackedParams(l) and not l.autogradBound:
    raise newException(ValueError,
      "layer '" & l.name & "': call bindAutograd before tracking parameters")
  let wantGraph = isGradEnabled() and (isTracked(x) or l.autogradBound)
  if not wantGraph:
    return forward(l, x)
  var y: Tensor
  var ctx: LayerCtx
  noGrad:
    let pair = forwardCtx(l, x)
    y = pair.y
    ctx = pair.ctx
  result = y
  let xx = x
  let ll = l
  let capturedCtx = ctx
  var parents: seq[Tensor] = @[x]
  for p in l.params:
    if p != nil and p.requiresGrad:
      parents.add(p)
  makeOp(result, parents, proc(g: Tensor) {.gcsafe.} =
    inc gBridgeDepth
    try:
      # Contribution scratch: never zero durable Layer.grads / param.grad
      # (they may be the same buffer under a unified Parameter registry).
      var contrib = newSeq[Tensor](ll.grads.len)
      for i, gr in ll.grads:
        if gr != nil: contrib[i] = zeros(gr.shape)
      let prevGrads = ll.grads
      ll.grads = contrib
      var dx: Tensor
      try:
        # Layer.backwardCtx implementations are not annotated {.gcsafe.}; the bridge
        # owns the call stack for a single synchronous contribution.
        {.cast(gcsafe).}:
          dx = backwardCtx(ll, capturedCtx, g)
      finally:
        ll.grads = prevGrads
      if xx.requiresGrad:
        addGrad(xx, dx)
      for i, p in ll.params:
        if i >= contrib.len or contrib[i] == nil: continue
        var wrotePrev = false
        if p != nil and p.requiresGrad:
          addGrad(p, contrib[i])
          # If Layer.grads aliases param.grad, addGrad already accumulated there.
          if p.grad != nil and prevGrads[i] != nil and
             (p.grad == prevGrads[i] or
              (sameBuffer(p.grad, prevGrads[i]) and
               p.grad.offset == prevGrads[i].offset)):
            wrotePrev = true
        if prevGrads[i] != nil and not wrotePrev:
          axpy(prevGrads[i], contrib[i], 1.0)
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
