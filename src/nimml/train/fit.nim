## Boucle d'entraînement haut niveau.
##
## Contrat DiffMode:
## - `dmManual` (défaut): `forward` → `computeGrad` → `Model.backward` →
##   `Layer.grads` → `optimizer.step`. Aucune couche ne doit être `autogradBound`.
## - `dmAutograd`: `bindAutograd` + `forward` (`applyLayer`) → `computeLossTensor`
##   → `Tensor.backward` → accumulation dans `Parameter.grad` (= `Layer.grads` pour
##   couches migrées) → `optimizer.step`. Legacy non migré : scratch + `param.grad`.
## Un seul mode par run; couches mixtes → `assertUniformDiffMode` / `configure` lèvent.
import std/[math, times, monotimes, strformat, strutils]
import ../core/[alloc, tensor, autograd]
import ../optim/[optimizer, schedulers]
import ../data/dataloader
import ../nn/model
import ../nn/layer
import ./metrics
import ./loss
import ./configure
import ./callbacks

export loss

type
  History* = object
    trainLoss*: seq[float32]
    valLoss*: seq[float32]
    valAcc*: seq[float32]
    wallSec*: seq[float32]
    metricHistory*: seq[seq[(string, float32)]]

  EvalResult* = object
    loss*: float32
    acc*: float32
    metrics*: seq[(string, float32)]

proc defaultMetrics(): seq[Metric] = @[Metric(metricAccuracy())]

proc sameLossConfig(a, b: Loss): bool =
  a.kind == b.kind and a.gamma == b.gamma and a.alpha == b.alpha and
    a.ignoreId == b.ignoreId

proc evaluate*(model: Model, dl: DataLoader, loss: Loss,
               metrics: openArray[Metric] = []): EvalResult =
  let wasTraining = model.isTraining
  eval(model)
  var sumL: float64
  var seen = 0
  var mets = @metrics
  if mets.len == 0: mets = defaultMetrics()
  resetAll(mets)
  try:
    if dl.prefetchDepth > 0:
      startPrefetch(dl)
    try:
      for k in 0..<dl.numBatches:
        let (xb, yb) = takeBatch(dl, k)
        var pred: Tensor
        noGrad:
          pred = forward(model, xb)
        let n = xb.shape[0]
        sumL += float64(computeValue(loss, pred, yb)) * float64(n)
        for m in mets: update(m, pred, yb, n)
        seen += n
    finally:
      stopPrefetch(dl)
    if seen == 0: raise newException(ValueError, "evaluate: jeu de données vide")
    result.loss = float32(sumL / float64(seen))
    result.metrics = results(mets)
    result.acc = 0.0'f32
    for (n, v) in result.metrics:
      if n == "accuracy":
        result.acc = v
        break
  finally:
    if wasTraining: train(model)

proc predict*(model: Model, x: Tensor): Tensor =
  let prev = model.isTraining
  eval(model)
  try:
    noGrad:
      result = forward(model, x)
  finally:
    if prev: train(model)

proc accumStepsOf(model: Model): int =
  let s = getSetup(model)
  if s != nil and s.accumSteps > 1: s.accumSteps else: 1

proc stepModelParameters*(model: Model;opt:Optimizer;clipMax=0.0'f32;scale=1.0'f32) =
  ## Optimize each physical owner once, preserving historical moment indices.
  let slots=model.trainingSlots
  bindTrainingLayout(opt,slots.physical,slots.ownerIndices)
  var active=false
  for i,w in slots.values:
    if w==nil or w.numel==0: continue
    active=true
    let param=slots.canonical[i]
    if param!=nil and param.version==high(uint64):
      raise newException(ValueError,"parameter version overflow")
  if active:
    validateStep(opt,slots.values,slots.grads)
    if scale>0.0'f32 and scale!=1.0'f32: scaleGrads(slots.grads,scale)
    fusedStep(opt,slots.values,slots.grads,clipMax,zeroAfter=true)
    for i,w in slots.values:
      if w!=nil and w.numel>0: bumpVersion(slots.canonical[i])
    var seen:seq[Layer]
    for l in model.layers:
      if l notin seen:
        seen.add(l)
        afterTrainStep(l)
  # Also clear frozen and legacy non-owner gradients without changing moments.
  zeroModelGrads(model)

proc trainStep*(model: Model, xb, yb: Tensor, loss: Loss, opt: Optimizer,
                mode: DiffMode, clipMax: Scalar,
                accumIndex = 0, doStep = true,
                accumScale = 0.0'f32): float32 =
  ## Une étape d'entraînement. `accumIndex` / `doStep` : micro-lots
  ## (zéro au premier, fusedStep au dernier si doStep).
  ## `accumScale` : facteur appliqué aux grads avant step (0 → 1/N config).
  assertUniformDiffMode(model)
  if loss.kind == lMaskedToken and mode == dmAutograd:
    raise newException(ValueError,
      "trainStep: lossMaskedToken exige dmManual (pas de graphe softmax jetons)")
  let initialSlots=model.trainingSlots
  bindTrainingLayout(opt,initialSlots.physical,initialSlots.ownerIndices)
  let accumN = accumStepsOf(model)
  if accumIndex == 0:
    zeroModelGrads(model)
  case mode
  of dmManual:
    if model.hasAutogradBound:
      raise newException(ValueError,
        "fit(dmManual): le modèle a des couches liées à l'autograd")
    let pred = forward(model, xb)
    result = computeValue(loss, pred, yb)
    let lg = computeGrad(loss, pred, yb)
    discard backward(model, lg)
    if doStep:
      var sc = accumScale
      if sc == 0.0'f32 and accumN > 1:
        sc = 1.0'f32 / Scalar(accumIndex + 1)
      stepModelParameters(model,opt,clipMax,sc)
  of dmAutograd:
    if not model.hasAutogradBound:
      bindAutograd(model)
    let pred = forward(model, xb)
    let lossT = computeLossTensor(loss, pred, yb)
    result = lossT.basePtr[0]
    backward(lossT)
    if doStep:
      var sc = accumScale
      if sc == 0.0'f32 and accumN > 1:
        sc = 1.0'f32 / Scalar(accumIndex + 1)
      stepModelParameters(model,opt,clipMax,sc)

proc ensureCallbacks(cbs: var seq[Callback], valDl: DataLoader,
                     earlyStopPatience: int, earlyStopMinDelta: float32,
                     sched: Scheduler, verbose: bool) =
  if earlyStopPatience > 0 and not valDl.isNil:
    var hasEarly = false
    for c in cbs:
      if c of EarlyStopping: hasEarly = true
    if not hasEarly:
      cbs.add(Callback(earlyStopping(earlyStopPatience, earlyStopMinDelta)))
  if sched != nil:
    var hasSched = false
    for c in cbs:
      if c of SchedulerCallback: hasSched = true
    if not hasSched: cbs.add(Callback(schedulerCallback()))
  if verbose:
    var hasLog = false
    for c in cbs:
      if c of LogCallback: hasLog = true
    if not hasLog: cbs.add(Callback(logCallback(true)))

proc fit*(model: Model,
          trainDl: DataLoader,
          loss: Loss,
          opt: Optimizer,
          epochs: int,
          valDl: DataLoader = nil,
          sched: Scheduler = nil,
          clipMax: Scalar = 0.0'f32,
          earlyStopPatience: int = 0,
          earlyStopMinDelta: float32 = 0.0'f32,
          verbose: bool = true,
          callbacks: seq[Callback] = @[],
          metrics: seq[Metric] = @[],
          diffMode = dmManual): History =
  ## Entraînement haut niveau. Préférer `configure` puis `fit(model, dl, epochs)` ;
  ## cette surcharge garde loss/opt explicites pour les appelants existants.
  doAssert epochs >= 1
  doAssert opt != nil
  assertUniformDiffMode(model)

  var mode = diffMode
  let s = getSetup(model)
  if s != nil and s.configured:
    # M-API2 : ne pas mélanger silencieusement loss/opt de configure avec des args.
    if not sameLossConfig(loss, s.loss) or opt != s.opt:
      raise newException(ValueError,
        "fit: modèle déjà configuré — utilisez fit(model, dl, epochs) " &
        "ou passez la même loss/opt que configure")
    mode = s.diffMode

  if mode == dmAutograd:
    bindAutograd(model)
  elif model.hasAutogradBound:
    raise newException(ValueError,
      "fit(dmManual): unbindAutograd(model) ou configure(..., dmAutograd)")

  var cbs = callbacks
  ensureCallbacks(cbs, valDl, earlyStopPatience, earlyStopMinDelta, sched, verbose)

  var mets = metrics
  if mets.len == 0 and s != nil and s.configured and s.metrics.len > 0:
    mets = s.metrics
  if mets.len == 0: mets = defaultMetrics()

  train(model)
  result.trainLoss = newSeq[float32](epochs)
  if not valDl.isNil:
    result.valLoss = newSeq[float32](epochs)
    result.valAcc = newSeq[float32](epochs)
  result.wallSec = newSeq[float32](epochs)
  result.metricHistory = newSeq[seq[(string, float32)]](epochs)

  var ctx = TrainContext(
    model: model, opt: opt, sched: sched,
    epochs: epochs, bestVal: Inf, valLoss: Inf)

  fireTrainBegin(cbs, ctx)

  var completed = 0
  for epoch in 0..<epochs:
    ctx.epoch = epoch
    ctx.stopTraining = false
    fireEpochBegin(cbs, ctx)

    let t0 = getMonoTime()
    prepareEpoch(trainDl)

    var sumLoss: float64 = 0
    var seen = 0
    ctx.batches = trainDl.numBatches
    let accumN = accumStepsOf(model)
    var accumIdx = 0
    try:
      for k in 0..<trainDl.numBatches:
        ctx.batch = k
        fireBatchBegin(cbs, ctx)
        let (xb, yb) = takeBatch(trainDl, k)
        let isLastBatch = k + 1 == trainDl.numBatches
        let doOpt = (accumIdx + 1 >= accumN) or isLastBatch
        let sc =
          if doOpt and accumN > 1: 1.0'f32 / Scalar(accumIdx + 1)
          else: 0.0'f32
        let batchLoss = trainStep(model, xb, yb, loss, opt, mode, clipMax,
                                  accumIdx, doOpt, sc)
        if doOpt: accumIdx = 0
        else: inc accumIdx
        let n = xb.shape[0]
        sumLoss += float64(batchLoss) * float64(n)
        seen += n
        fireBatchEnd(cbs, ctx)
    finally:
      stopPrefetch(trainDl)

    if seen == 0: raise newException(ValueError, "fit: jeu de données vide")
    result.trainLoss[epoch] = float32(sumLoss / float64(seen))
    result.wallSec[epoch] = float32((getMonoTime() - t0).inNanoseconds) / 1e9
    completed = epoch + 1
    ctx.trainLoss = result.trainLoss[epoch]

    if not valDl.isNil:
      let ev = evaluate(model, valDl, loss, mets)
      result.valLoss[epoch] = ev.loss
      result.valAcc[epoch] = ev.acc
      result.metricHistory[epoch] = ev.metrics
      ctx.valLoss = ev.loss
      ctx.valAcc = ev.acc
      ctx.metricValues = ev.metrics
    else:
      ctx.valLoss = Inf
      ctx.valAcc = 0
      ctx.metricValues = @[]

    fireEpochEnd(cbs, ctx)
    if ctx.stopTraining:
      result.trainLoss.setLen(completed)
      if not valDl.isNil:
        result.valLoss.setLen(completed)
        result.valAcc.setLen(completed)
      result.wallSec.setLen(completed)
      result.metricHistory.setLen(completed)
      break

  fireTrainEnd(cbs, ctx)

proc fit*(model: Model, trainDl: DataLoader, epochs: int,
          valDl: DataLoader = nil,
          sched: Scheduler = nil,
          clipMax: Scalar = 0.0'f32,
          earlyStopPatience: int = 0,
          earlyStopMinDelta: float32 = 0.0'f32,
          verbose: bool = true,
          callbacks: seq[Callback] = @[]): History =
  ## Utilise optimiseur / perte / métriques / DiffMode issus de `configure`.
  let s = requireSetup(model)
  fit(model, trainDl, s.loss, s.opt, epochs, valDl, sched, clipMax,
      earlyStopPatience, earlyStopMinDelta, verbose, callbacks, s.metrics,
      s.diffMode)

proc plotHistory*(h: History) =
  for i, v in h.trainLoss:
    let bar = int(min(60.0, float64(v) * 100.0))
    var line = &"e{i:3d} {v:.4f} " & repeat("#", bar)
    if i < h.valLoss.len:
      line &= &"  val={h.valLoss[i]:.4f}"
    if i < h.valAcc.len:
      line &= &"  acc={h.valAcc[i]:.4f}"
    echo line
