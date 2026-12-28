## Configuration haut niveau : optimiseur, perte, métriques, DiffMode, prepare.
import ../core/[alloc, tensor]
import ../nn/[model, layer]
import ../optim/optimizer
import ./loss
import ./metrics

type
  DiffMode* = enum
    dmManual ## Layer.backward → Layer.grads (chemin fit par défaut)
    dmAutograd ## bindAutograd + applyLayer + Tensor.backward

  ## Arène de buffers réutilisés par trainStep (préparée si prepareOptimizations).
  TrainArena* = ref object
    lossGrad*: Tensor
    predBuf*: Tensor
    work*: seq[Tensor]

  ModelSetup* = ref object of RootObj
    opt*: Optimizer
    loss*: Loss
    metrics*: seq[Metric]
    diffMode*: DiffMode
    prepareOptimizations*: bool
    ## Miroirs de gradients installés comme `Layer.grads` quand prepare est actif.
    scratch*: seq[Tensor]
    arena*: TrainArena
    ## Accumulation de gradients sur N micro-lots (1 = pas d'accum).
    accumSteps*: int
    configured*: bool

proc getSetup*(m: Model): ModelSetup =
  if m == nil or m.setup == nil: nil
  else: ModelSetup(m.setup)

proc requireSetup*(m: Model): ModelSetup =
  let s = getSetup(m)
  if s == nil or not s.configured:
    raise newException(ValueError,
      "modèle non configuré ; appelez configure(model, opt, loss, ...) d'abord")
  s

proc prepareScratch(m: Model, s: ModelSetup) =
  ## Reuse the durable buffers instead of replacing aliases in child layers
  ## or installing independent scratch buffers for shared Parameters.
  s.scratch.setLen(0)
  s.arena = nil
  let slots=m.trainingSlots
  if s.opt!=nil:
    bindTrainingLayout(s.opt,slots.physical,slots.ownerIndices)
  if not s.prepareOptimizations: return
  zeroModelGrads(m)
  s.scratch=m.grads
  s.arena=TrainArena(work: @[])
  if s.opt!=nil:
    warmState(s.opt,slots.values)

proc ensureArenaPred*(s: ModelSetup, shape: openArray[int]): Tensor =
  ## Réutilise / allonge predBuf de l'arène.
  if s == nil or s.arena == nil:
    return empty(@shape)
  if s.arena.predBuf == nil or s.arena.predBuf.shape != @shape:
    s.arena.predBuf = zeros(@shape)
  s.arena.predBuf

proc ensureArenaLossGrad*(s: ModelSetup, shape: openArray[int]): Tensor =
  if s == nil or s.arena == nil:
    return empty(@shape)
  if s.arena.lossGrad == nil or s.arena.lossGrad.shape != @shape:
    s.arena.lossGrad = zeros(@shape)
  s.arena.lossGrad

proc configure*(m: Model, opt: Optimizer, loss: Loss,
                metrics: openArray[Metric] = [],
                diffMode = dmManual,
                prepareOptimizations = false,
                accumSteps = 1) =
  ## Attache la configuration d'entraînement à un Sequential (API publique cœur).
  doAssert opt != nil
  doAssert accumSteps >= 1
  # Cohérence DiffMode : refuser le mélange bound/unbound vs mode demandé.
  var anyBound = false
  var anyUnboundParam = false
  for l in m.layers:
    if l.autogradBound: anyBound = true
    elif l.params.len > 0: anyUnboundParam = true
  if diffMode == dmManual and anyBound:
    raise newException(ValueError,
      "configure(dmManual): unbindAutograd(model) d'abord — couches liées à l'autograd")
  if diffMode == dmAutograd and anyBound and anyUnboundParam:
    raise newException(ValueError,
      "configure(dmAutograd): couches mixtes bound/unbound ; bindAutograd(model) pour toutes")

  var s = getSetup(m)
  if s == nil:
    s = ModelSetup()
    m.setup = s
  s.opt = opt
  s.loss = loss
  s.metrics = @metrics
  s.diffMode = diffMode
  s.prepareOptimizations = prepareOptimizations
  s.accumSteps = accumSteps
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
    s.arena = nil
    s.accumSteps = 1
    s.metrics = @[]
    s.opt = nil
    s.loss = default(Loss)
    s.prepareOptimizations = false
    s.diffMode = dmManual
