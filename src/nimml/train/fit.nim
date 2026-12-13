## Boucle d'entraînement haut niveau.
##
## Contrat DiffMode:
## - `dmManual` (défaut): `forward` → `computeGrad` → `Model.backward` →
##   `Layer.grads` → `optimizer.step`. Aucune couche ne doit être `autogradBound`.
## - `dmAutograd`: `bindAutograd` + `forward` (`applyLayer`) → `computeLossTensor`
##   → `Tensor.backward` → grads sur `Layer.grads` / `param.grad` → `optimizer.step`.
## Un seul mode par run; couches mixtes → `assertUniformDiffMode` / `configure` lèvent.
import std/[math, times, monotimes, strformat, strutils]
import ../core/[alloc, tensor, autograd]
import ../optim/[optimizer, schedulers]
import ../data/dataloader
import ../nn/model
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
    for k in 0..<dl.numBatches:
      let (xb, yb) = makeBatch(dl, k)
      var pred: Tensor
      noGrad:
        pred = forward(model, xb)
      let n = xb.shape[0]
      sumL += float64(computeValue(loss, pred, yb)) * float64(n)
      for m in mets: update(m, pred, yb, n)
      seen += n
    if seen == 0: raise newException(ValueError, "evaluate: dataset vide")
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

proc trainStep(model: Model, xb, yb: Tensor, loss: Loss, opt: Optimizer,
               mode: DiffMode, clipMax: Scalar): float32 =
  assertUniformDiffMode(model)
  zeroModelGrads(model)
  case mode
  of dmManual:
    if model.hasAutogradBound:
      raise newException(ValueError,
        "fit(dmManual): model has autograd-bound layers")
    let pred = forward(model, xb)
    result = computeValue(loss, pred, yb)
    let lg = computeGrad(loss, pred, yb)
    discard backward(model, lg)
    if clipMax > 0.0'f32:
      discard clipGradNorm(model.params, model.grads, clipMax)
    step(opt, model.params, model.grads)
  of dmAutograd:
    if not model.hasAutogradBound:
      bindAutograd(model)
    let pred = forward(model, xb)
    let lossT = computeLossTensor(loss, pred, yb)
    result = lossT.basePtr[0]
    backward(lossT)
    if clipMax > 0.0'f32:
      discard clipGradNorm(model.params, model.grads, clipMax)
    step(opt, model.params, model.grads)

proc ensureCallbacks(cbs: var seq[Callback], valDl: DataLoader,
                     earlyStopPatience: int, earlyStopMinDelta: float32,
                     sched: Scheduler, verbose: bool) =
  if earlyStopPatience > 0 and not valDl.isNil:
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
  ## High-level training. Prefer `configure` then `fit(model, dl, epochs)`;
  ## this overload keeps explicit loss/opt for existing callers.
  doAssert epochs >= 1
  doAssert opt != nil
  assertUniformDiffMode(model)

  var mode = diffMode
  let s = getSetup(model)
  if s != nil and s.configured:
    mode = s.diffMode

  if mode == dmAutograd:
    bindAutograd(model)
  elif model.hasAutogradBound:
    raise newException(ValueError,
      "fit(dmManual): unbindAutograd(model) or configure(..., dmAutograd)")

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
    for k in 0..<trainDl.numBatches:
      ctx.batch = k
      fireBatchBegin(cbs, ctx)
      let (xb, yb) = makeBatch(trainDl, k)
      let batchLoss = trainStep(model, xb, yb, loss, opt, mode, clipMax)
      let n = xb.shape[0]
      sumLoss += float64(batchLoss) * float64(n)
      seen += n
      fireBatchEnd(cbs, ctx)

    if seen == 0: raise newException(ValueError, "fit: dataset vide")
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
  ## Uses optimizer/loss/metrics/diffMode from `configure`.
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
