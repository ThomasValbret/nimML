## Callbacks d'entraînement (hooks époque / batch) pour la boucle fit.
import std/[os, strformat]
import ../core/tensor
import ../nn/model
import ../optim/[optimizer, schedulers]
import ../io/checkpoint

type
  TrainContext* = ref object
    model*: Model
    opt*: Optimizer
    sched*: Scheduler
    epoch*: int
    epochs*: int
    batch*: int
    batches*: int
    trainLoss*: float32
    valLoss*: float32
    valAcc*: float32
    metricValues*: seq[(string, float32)]
    stopTraining*: bool
    ## Instantané des meilleurs poids quand un callback suit le meilleur val.
    bestParams*: seq[Tensor]
    bestVal*: float32

  Callback* = ref object of RootObj

method onTrainBegin*(cb: Callback, ctx: TrainContext) {.base.} = discard
method onTrainEnd*(cb: Callback, ctx: TrainContext) {.base.} = discard
method onEpochBegin*(cb: Callback, ctx: TrainContext) {.base.} = discard
method onEpochEnd*(cb: Callback, ctx: TrainContext) {.base.} = discard
method onBatchBegin*(cb: Callback, ctx: TrainContext) {.base.} = discard
method onBatchEnd*(cb: Callback, ctx: TrainContext) {.base.} = discard

proc fireTrainBegin*(cbs: openArray[Callback], ctx: TrainContext) =
  for cb in cbs: onTrainBegin(cb, ctx)

proc fireTrainEnd*(cbs: openArray[Callback], ctx: TrainContext) =
  for cb in cbs: onTrainEnd(cb, ctx)

proc fireEpochBegin*(cbs: openArray[Callback], ctx: TrainContext) =
  for cb in cbs: onEpochBegin(cb, ctx)

proc fireEpochEnd*(cbs: openArray[Callback], ctx: TrainContext) =
  for cb in cbs:
    onEpochEnd(cb, ctx)
    if ctx.stopTraining: return

proc fireBatchBegin*(cbs: openArray[Callback], ctx: TrainContext) =
  for cb in cbs: onBatchBegin(cb, ctx)

proc fireBatchEnd*(cbs: openArray[Callback], ctx: TrainContext) =
  for cb in cbs: onBatchEnd(cb, ctx)

# ------------------------------------------------- Arrêt anticipé
type
  EarlyStopping* = ref object of Callback
    patience*: int
    minDelta*: float32
    wait: int
    restoreBest*: bool
    ## Si vrai (défaut) : `resetState(opt)` après restore des meilleurs poids.
    ## Si faux : restaure aussi l'instantané optimiseur pris au meilleur val.
    resetOptOnRestore*: bool
    bestOptSnap: OptStateSnap
    haveBestOpt: bool

proc earlyStopping*(patience: int, minDelta = 0.0'f32,
                    restoreBest = true,
                    resetOptOnRestore = true): EarlyStopping =
  doAssert patience > 0
  EarlyStopping(patience: patience, minDelta: minDelta,
                restoreBest: restoreBest,
                resetOptOnRestore: resetOptOnRestore)

method onTrainBegin*(cb: EarlyStopping, ctx: TrainContext) =
  cb.wait = 0
  cb.haveBestOpt = false
  ctx.bestVal = Inf
  ctx.bestParams = @[]

method onEpochEnd*(cb: EarlyStopping, ctx: TrainContext) =
  if ctx.valLoss != ctx.valLoss: return # garde NaN
  # Pertinent seulement si une validation a tourné (valLoss fini).
  if ctx.valLoss >= Inf: return
  if ctx.valLoss < ctx.bestVal - cb.minDelta:
    ctx.bestVal = ctx.valLoss
    cb.wait = 0
    if cb.restoreBest:
      ctx.bestParams = snapshotModelParams(ctx.model)
      if not cb.resetOptOnRestore and ctx.opt != nil:
        cb.bestOptSnap = snapshotState(ctx.opt)
        cb.haveBestOpt = true
  else:
    inc cb.wait
    if cb.wait >= cb.patience:
      ctx.stopTraining = true

method onTrainEnd*(cb: EarlyStopping, ctx: TrainContext) =
  if cb.restoreBest and ctx.bestParams.len > 0:
    restoreModelParams(ctx.model, ctx.bestParams)
    if ctx.opt != nil:
      if cb.resetOptOnRestore:
        resetState(ctx.opt)
      elif cb.haveBestOpt:
        restoreState(ctx.opt, cb.bestOptSnap)

# ------------------------------------------------- Journalisation
type
  LogCallback* = ref object of Callback
    verbose*: bool

proc logCallback*(verbose = true): LogCallback =
  LogCallback(verbose: verbose)

method onEpochEnd*(cb: LogCallback, ctx: TrainContext) =
  if not cb.verbose: return
  var line = &"epoch {ctx.epoch:3d}  train={ctx.trainLoss:.4f}"
  if ctx.valLoss < Inf:
    line &= &"  val={ctx.valLoss:.4f}  acc={ctx.valAcc:.4f}"
  if ctx.opt != nil:
    line &= &"  lr={ctx.opt.lr:.5f}"
  for (n, v) in ctx.metricValues:
    if n != "accuracy":
      line &= &"  {n}={v:.4f}"
  echo line

# ------------------------------------------------- Callback ordonnanceur
type
  SchedulerCallback* = ref object of Callback
    ## Applique `lrAt(sched, epoch)` en début d'époque (même contrat que les kwargs fit).

proc schedulerCallback*(): SchedulerCallback = SchedulerCallback()

method onEpochBegin*(cb: SchedulerCallback, ctx: TrainContext) =
  if ctx.sched != nil and ctx.opt != nil:
    ctx.opt.lr = lrAt(ctx.sched, ctx.epoch)
    ctx.sched.lastStep = ctx.epoch + 1

# ------------------------------------------------- Checkpoint
type
  CheckpointCallback* = ref object of Callback
    dir*: string
    every*: int
    saveBest*: bool
    best: float32
    prefix*: string

proc checkpointCallback*(dir: string, every = 0, saveBest = true,
                         prefix = "model"): CheckpointCallback =
  CheckpointCallback(dir: dir, every: max(0, every), saveBest: saveBest,
                     best: Inf, prefix: prefix)

method onTrainBegin*(cb: CheckpointCallback, ctx: TrainContext) =
  if cb.dir.len > 0:
    createDir(cb.dir)
  cb.best = Inf

method onEpochEnd*(cb: CheckpointCallback, ctx: TrainContext) =
  if cb.dir.len == 0: return
  if cb.every > 0 and (ctx.epoch + 1) mod cb.every == 0:
    let path = cb.dir / &"{cb.prefix}_epoch{ctx.epoch}.safetensors"
    saveModel(ctx.model, path)
  # Garde NaN / Inf — même filtre que EarlyStopping.
  if ctx.valLoss != ctx.valLoss: return
  if ctx.valLoss >= Inf: return
  if cb.saveBest and ctx.valLoss < cb.best:
    cb.best = ctx.valLoss
    let path = cb.dir / &"{cb.prefix}_best.safetensors"
    saveModel(ctx.model, path)
