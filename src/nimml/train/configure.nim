## High-level model configuration: optimizer, loss, metrics, diff mode, prepare.
import ../core/tensor
import ../nn/[model, layer]
import ../optim/optimizer
import ./loss
import ./metrics

type
  DiffMode* = enum
    dmManual ## Layer.backward → Layer.grads (default fit path)
    dmAutograd ## bindAutograd + applyLayer + Tensor.backward

  ModelSetup* = ref object of RootObj
    opt*: Optimizer
    loss*: Loss
    metrics*: seq[Metric]
    diffMode*: DiffMode
    prepareOptimizations*: bool
    ## Scratch buffers reserved when prepareOptimizations is set (reusable by fit).
    scratch*: seq[Tensor]
    configured*: bool

proc getSetup*(m: Model): ModelSetup =
  if m.setup == nil: nil
  else: ModelSetup(m.setup)

proc requireSetup*(m: Model): ModelSetup =
  let s = getSetup(m)
  if s == nil or not s.configured:
    raise newException(ValueError,
      "model is not configured; call configure(model, opt, loss, ...) first")
  s

proc prepareScratch(m: Model, s: ModelSetup) =
  ## Reserve per-parameter gradient mirrors for reuse (no semantic change).
  s.scratch.setLen(0)
  if not s.prepareOptimizations: return
  for p in m.params:
    if p != nil:
      s.scratch.add(zeros(p.shape))

proc configure*(m: Model, opt: Optimizer, loss: Loss,
                metrics: openArray[Metric] = [],
                diffMode = dmManual,
                prepareOptimizations = false) =
  ## Attach training setup to a Sequential model (core public API).
  doAssert opt != nil
  # Diff mode consistency: refuse mixed layer binding vs requested mode.
  var anyBound = false
  var anyUnboundParam = false
  for l in m.layers:
    if l.autogradBound: anyBound = true
    elif l.params.len > 0: anyUnboundParam = true
  if diffMode == dmManual and anyBound:
    raise newException(ValueError,
      "configure(dmManual): unbindAutograd(model) first — layers are autograd-bound")
  if diffMode == dmAutograd and anyBound and anyUnboundParam:
    raise newException(ValueError,
      "configure(dmAutograd): mixed bound/unbound layers; bindAutograd(model) for all")

  var s = getSetup(m)
  if s == nil:
    s = ModelSetup()
    m.setup = s
  s.opt = opt
  s.loss = loss
  s.metrics = @metrics
  s.diffMode = diffMode
  s.prepareOptimizations = prepareOptimizations
  s.configured = true

  if diffMode == dmAutograd:
    bindAutograd(m)
  else:
    unbindAutograd(m)

  prepareScratch(m, s)

proc isConfigured*(m: Model): bool =
  let s = getSetup(m)
  s != nil and s.configured

proc clearConfiguration*(m: Model) =
  let s = getSetup(m)
  if s != nil:
    unbindAutograd(m)
    s.configured = false
    s.scratch.setLen(0)
    s.metrics = @[]
    s.opt = nil
