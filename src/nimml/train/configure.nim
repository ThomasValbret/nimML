## Configuration haut niveau : optimiseur, perte, métriques, DiffMode, prepare.
import ../core/tensor
import ../nn/[model, layer]
import ../optim/optimizer
import ./loss
import ./metrics

type
  DiffMode* = enum
    dmManual ## Layer.backward → Layer.grads (chemin fit par défaut)
    dmAutograd ## bindAutograd + applyLayer + Tensor.backward

  ModelSetup* = ref object of RootObj
    opt*: Optimizer
    loss*: Loss
    metrics*: seq[Metric]
    diffMode*: DiffMode
    prepareOptimizations*: bool
    ## Miroirs de gradients installés comme `Layer.grads` quand prepare est actif.
    scratch*: seq[Tensor]
    configured*: bool

proc getSetup*(m: Model): ModelSetup =
  if m.setup == nil: nil
  else: ModelSetup(m.setup)

proc requireSetup*(m: Model): ModelSetup =
  let s = getSetup(m)
  if s == nil or not s.configured:
    raise newException(ValueError,
      "modèle non configuré ; appelez configure(model, opt, loss, ...) d'abord")
  s

proc installScratchAsGrads(m: Model, s: ModelSetup) =
  ## Branche les miroirs préparés sur chaque `Layer.grads` (réemploi par trainStep).
  var i = 0
  for l in m.layers:
    for j in 0..<l.grads.len:
      if i >= s.scratch.len: return
      if s.scratch[i] != nil:
        l.grads[j] = s.scratch[i]
      inc i

proc prepareScratch(m: Model, s: ModelSetup) =
  ## Réserve des miroirs de gradients alignés sur `m.params`, les installe comme
  ## `Layer.grads`, et préchauffe l'état optimiseur (moments) — sans changer
  ## la sémantique numérique de l'entraînement.
  s.scratch.setLen(0)
  if not s.prepareOptimizations: return
  let ps = m.params
  s.scratch = newSeq[Tensor](ps.len)
  for i, p in ps:
    if p != nil:
      s.scratch[i] = zeros(p.shape)
  installScratchAsGrads(m, s)
  if s.opt != nil:
    warmState(s.opt, ps)

proc configure*(m: Model, opt: Optimizer, loss: Loss,
                metrics: openArray[Metric] = [],
                diffMode = dmManual,
                prepareOptimizations = false) =
  ## Attache la configuration d'entraînement à un Sequential (API publique cœur).
  doAssert opt != nil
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
    s.loss = default(Loss)
    s.prepareOptimizations = false
    s.diffMode = dmManual
