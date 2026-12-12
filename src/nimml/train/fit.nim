## Boucle d'entraînement. Vectorisé sur les batchs, manuel sur la rétroprop.
import std/[math, times, monotimes, strformat, strutils]
import ../core/[alloc, tensor, autograd]
import ../ops/losses
import ../optim/[optimizer, schedulers]
import ../data/dataloader
import ../nn/model
import ./metrics

type
  LossKind* = enum
    lMSE, lBCE, lBCElogits, lCCE, lFocal

  Loss* = object
    kind*: LossKind
    gamma*: Scalar
    alpha*: Scalar

  History* = object
    trainLoss*: seq[float32]
    valLoss*: seq[float32]
    valAcc*: seq[float32]
    wallSec*: seq[float32]

  EvalResult* = object
    loss*: float32
    acc*: float32

# ------------------------------------------------- construction
proc lossMSE*(): Loss = Loss(kind: lMSE)
proc lossBCE*(): Loss = Loss(kind: lBCE)
proc lossBCElogits*(): Loss = Loss(kind: lBCElogits)
proc lossCCE*(): Loss = Loss(kind: lCCE)
proc lossFocal*(gamma = 2.0'f32, alpha = 1.0'f32): Loss =
  Loss(kind: lFocal, gamma: gamma, alpha: alpha)

# ------------------------------------------------- forward/backward scalaires
proc computeValue*(loss: Loss, pred, yb: Tensor): float32 =
  var v: float32
  noGrad:
    case loss.kind
    of lMSE: v = mseLoss(pred, yb).basePtr[0]
    of lBCE: v = bceLoss(pred, yb).basePtr[0]
    of lBCElogits: v = bceLogitsLoss(pred, yb).basePtr[0]
    of lCCE:
      let lab = extractLabels(yb, pred.shape[0])
      v = cceLoss(pred, lab).basePtr[0]
    of lFocal:
      let lab = extractLabels(yb, pred.shape[0])
      v = focalLoss(pred, lab, loss.gamma, loss.alpha).basePtr[0]
  v

proc computeGrad*(loss: Loss, pred, yb: Tensor): Tensor =
  case loss.kind
  of lMSE: mseGrad(pred, yb)
  of lBCE: bceGrad(pred, yb)
  of lBCElogits: bceLogitsGrad(pred, yb)
  of lCCE:
    let lab = extractLabels(yb, pred.shape[0])
    cceGrad(pred, lab)
  of lFocal:
    let lab = extractLabels(yb, pred.shape[0])
    focalGrad(pred, lab, loss.gamma, loss.alpha)

# ------------------------------------------------- évaluation
proc evaluate*(model: Model, dl: DataLoader, loss: Loss): EvalResult =
  let wasTraining = model.isTraining
  eval(model)
  var sumL, sumA: float64
  var seen = 0
  try:
    for k in 0..<dl.numBatches:
      let (xb, yb) = makeBatch(dl, k)
      var pred: Tensor
      noGrad:
        pred = forward(model, xb)
      let n = xb.shape[0]
      sumL += float64(computeValue(loss, pred, yb)) * float64(n)
      sumA += float64(accuracy(pred, yb)) * float64(n)
      seen += n
    if seen == 0: raise newException(ValueError, "evaluate: dataset vide")
    result.loss = float32(sumL / float64(seen))
    result.acc = float32(sumA / float64(seen))
  finally:
    if wasTraining: train(model)

# ------------------------------------------------- prédiction
proc predict*(model: Model, x: Tensor): Tensor =
  let prev = model.isTraining
  eval(model)
  try:
    noGrad:
      result = forward(model, x)
  finally:
    if prev: train(model)

proc snapshotParams(model: Model): seq[Tensor] =
  result = newSeq[Tensor](model.params.len)
  for i, p in model.params:
    result[i] = empty(p.shape)
    result[i].copyInto(p)

proc restoreParams(model: Model, snap: openArray[Tensor]) =
  doAssert snap.len == model.params.len
  for i, p in model.params:
    p.copyInto(snap[i])

# ------------------------------------------------- fit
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
          verbose: bool = true): History =
  doAssert epochs >= 1
  train(model)
  result.trainLoss = newSeq[float32](epochs)
  if not valDl.isNil:
    result.valLoss = newSeq[float32](epochs)
    result.valAcc = newSeq[float32](epochs)
  result.wallSec = newSeq[float32](epochs)

  var bestVal: float32 = Inf
  var patience = 0
  var completed = 0
  var bestParams: seq[Tensor] = @[]
  let trackBest = earlyStopPatience > 0 and not valDl.isNil

  for epoch in 0..<epochs:
    # M2: apply schedule for this epoch *before* batches (warmup epoch 0 = lrAt(0)).
    if not sched.isNil:
      opt.lr = lrAt(sched, epoch)
      sched.lastStep = epoch + 1

    let t0 = getMonoTime()

    prepareEpoch(trainDl)

    var sumLoss: float64 = 0
    var seen = 0
    for k in 0..<trainDl.numBatches:
      let (xb, yb) = makeBatch(trainDl, k)
      zeroModelGrads(model)
      let pred = forward(model, xb)
      let n = xb.shape[0]
      sumLoss += float64(computeValue(loss, pred, yb)) * float64(n)
      seen += n
      let lg = computeGrad(loss, pred, yb)
      discard backward(model, lg)
      if clipMax > 0.0'f32:
        discard clipGradNorm(model.params, model.grads, clipMax)
      step(opt, model.params, model.grads)

    if seen == 0: raise newException(ValueError, "fit: dataset vide")
    result.trainLoss[epoch] = float32(sumLoss / float64(seen))
    result.wallSec[epoch] = float32((getMonoTime() - t0).inNanoseconds) / 1e9
    completed = epoch + 1

    if not valDl.isNil:
      let ev = evaluate(model, valDl, loss)
      result.valLoss[epoch] = ev.loss
      result.valAcc[epoch] = ev.acc
      if verbose:
        echo &"epoch {epoch:3d}  train={result.trainLoss[epoch]:.4f}  " &
             &"val={ev.loss:.4f}  acc={ev.acc:.4f}  lr={opt.lr:.5f}  " &
             &"({result.wallSec[epoch]*1000:.0f} ms)"
      if trackBest:
        if ev.loss < bestVal - earlyStopMinDelta:
          bestVal = ev.loss
          patience = 0
          bestParams = snapshotParams(model)
        else:
          inc patience
          if patience >= earlyStopPatience:
            if verbose: echo &"→ early stop à l'époque {epoch}"
            result.trainLoss.setLen(completed)
            result.valLoss.setLen(completed)
            result.valAcc.setLen(completed)
            result.wallSec.setLen(completed)
            break
    elif verbose:
      echo &"epoch {epoch:3d}  train={result.trainLoss[epoch]:.4f}  " &
           &"lr={opt.lr:.5f}  ({result.wallSec[epoch]*1000:.0f} ms)"

  # M1: restore best validation weights whenever early-stop tracking was enabled.
  if trackBest and bestParams.len > 0:
    restoreParams(model, bestParams)

# ------------------------------------------------- visualization légère
proc plotHistory*(h: History) =
  for i, v in h.trainLoss:
    let bar = int(min(60.0, float64(v) * 100.0))
    var line = &"e{i:3d} {v:.4f} " & repeat("#", bar)
    if i < h.valLoss.len:
      line &= &"  val={h.valLoss[i]:.4f}"
    if i < h.valAcc.len:
      line &= &"  acc={h.valAcc[i]:.4f}"
    echo line
