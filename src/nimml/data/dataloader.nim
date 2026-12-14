## DataLoader : itérateur de (xb, yb) avec shuffle optionnel.
## Prefetch (M6r) : thread producteur, file bornée, arrêt propre,
## propagation d'erreurs. `prefetchDepth == 0` = synchrone (défaut).
## `fillBatch` remplit les buffers préalloués (chemin sync 0-alloc batch) ;
## `makeBatch` alloue un batch frais (prefetch / API legacy).
import std/locks
import ../core/tensor
import ./[rng, dataset]

type
  PrefetchMsg = object
    x, y: Tensor
    err: string
    eof: bool

  DataLoader* = ref object
    ds*: Dataset
    batchSize*: int
    shuffle*: bool
    dropLast*: bool
    rng*: Rng
    numBatches*: int
    lastBatchN*: int
    xShape*, yShape*: seq[int]
    xb*, yb*: Tensor
    xb2*, yb2*: Tensor
    indices*: seq[int]
    epoch*: int
    ## Index de batch pour reprise mid-epoch (checkpoints v2).
    cursor*: int
    prefetchDepth*: int
    fillSlot*: int ## alterne xb/xb2 pour fillBatch
    # État prefetch (initialisé seulement si prefetchDepth > 0).
    pfLock: Lock
    pfCanPush, pfCanPop: Cond
    pfQueue: seq[PrefetchMsg]
    pfAlive: bool
    pfStop: bool
    pfReady: bool
    pfThreadActive: bool
    pfThread: Thread[pointer]
    pfConsume: int

proc inferShapes(dl: DataLoader) =
  let (x0, y0) = dl.ds.get(0)
  dl.xShape = @[dl.batchSize] & x0.shape
  dl.yShape = @[dl.batchSize] & y0.shape
  dl.xb = zeros(dl.xShape)
  dl.yb = zeros(dl.yShape)
  dl.xb2 = zeros(dl.xShape)
  dl.yb2 = zeros(dl.yShape)

proc ensurePrefetchSync(dl: DataLoader) =
  if dl.pfReady: return
  initLock(dl.pfLock)
  initCond(dl.pfCanPush)
  initCond(dl.pfCanPop)
  dl.pfReady = true

proc makeBatch*(dl: DataLoader, k: int): tuple[x, y: Tensor] =
  ## Construit un batch frais (tensors propres) à partir de dl.indices.
  doAssert k >= 0 and k < dl.numBatches
  let start = k * dl.batchSize
  let stop = min(start + dl.batchSize, dl.ds.len)
  let n = stop - start
  let (x0, y0) = dl.ds.get(dl.indices[start])
  result.x = empty(@[n] & x0.shape)
  result.y = empty(@[n] & y0.shape)
  result.x.slice(0, 0, 1).copyInto(x0)
  result.y.slice(0, 0, 1).copyInto(y0)
  for i in 1..<n:
    let (x, y) = dl.ds.get(dl.indices[start + i])
    result.x.slice(0, i, i + 1).copyInto(x)
    result.y.slice(0, i, i + 1).copyInto(y)

proc fillBatch*(dl: DataLoader, k: int): tuple[x, y: Tensor] =
  ## Remplit un buffer préalloué (xb/yb ou xb2/yb2) — sans allouer le batch.
  ## Retourne une vue [n, …] (n ≤ batchSize) sur ce buffer.
  doAssert k >= 0 and k < dl.numBatches
  let start = k * dl.batchSize
  let stop = min(start + dl.batchSize, dl.ds.len)
  let n = stop - start
  let slot = dl.fillSlot and 1
  dl.fillSlot = 1 - slot
  let xb = if slot == 0: dl.xb else: dl.xb2
  let yb = if slot == 0: dl.yb else: dl.yb2
  for i in 0..<n:
    copySampleInto(dl.ds, dl.indices[start + i],
                   xb.slice(0, i, i + 1), yb.slice(0, i, i + 1))
  if n == dl.batchSize:
    (xb, yb)
  else:
    (xb.slice(0, 0, n), yb.slice(0, 0, n))

proc pfPush(dl: DataLoader, msg: PrefetchMsg) =
  acquire(dl.pfLock)
  while dl.pfQueue.len >= dl.prefetchDepth and not dl.pfStop:
    wait(dl.pfCanPush, dl.pfLock)
  if not dl.pfStop:
    dl.pfQueue.add(msg)
    signal(dl.pfCanPop)
  release(dl.pfLock)

proc pfPop(dl: DataLoader): PrefetchMsg =
  acquire(dl.pfLock)
  while dl.pfQueue.len == 0 and dl.pfAlive and not dl.pfStop:
    wait(dl.pfCanPop, dl.pfLock)
  if dl.pfQueue.len > 0:
    result = dl.pfQueue[0]
    dl.pfQueue.delete(0)
    signal(dl.pfCanPush)
  else:
    result = PrefetchMsg(eof: true)
  release(dl.pfLock)

proc producerMain(p: pointer) {.thread.} =
  let dl = cast[DataLoader](p)
  {.cast(gcsafe).}:
    var sentEof = false
    try:
      for k in 0..<dl.numBatches:
        acquire(dl.pfLock)
        let stop = dl.pfStop
        release(dl.pfLock)
        if stop: break
        let (x, y) = makeBatch(dl, k)
        pfPush(dl, PrefetchMsg(x: x, y: y))
      pfPush(dl, PrefetchMsg(eof: true))
      sentEof = true
    except CatchableError as e:
      if not sentEof:
        pfPush(dl, PrefetchMsg(err: e.msg, eof: true))
        sentEof = true
    finally:
      acquire(dl.pfLock)
      dl.pfAlive = false
      if not sentEof:
        # Arrêt demandé avant eof : réveiller le consommateur.
        signal(dl.pfCanPop)
      broadcast(dl.pfCanPop)
      broadcast(dl.pfCanPush)
      release(dl.pfLock)

proc stopPrefetch*(dl: DataLoader) =
  ## Arrêt propre du producteur (drain + join). Idempotent.
  if dl.prefetchDepth <= 0 or not dl.pfReady or not dl.pfThreadActive:
    return
  acquire(dl.pfLock)
  dl.pfStop = true
  broadcast(dl.pfCanPush)
  broadcast(dl.pfCanPop)
  release(dl.pfLock)
  # Drain pour débloquer un push éventuel, puis join.
  while true:
    acquire(dl.pfLock)
    let alive = dl.pfAlive
    if dl.pfQueue.len > 0:
      discard dl.pfQueue.pop()
      signal(dl.pfCanPush)
      release(dl.pfLock)
      continue
    release(dl.pfLock)
    if not alive: break
  joinThread(dl.pfThread)
  acquire(dl.pfLock)
  dl.pfQueue.setLen(0)
  dl.pfAlive = false
  dl.pfStop = false
  dl.pfThreadActive = false
  release(dl.pfLock)

proc startPrefetch*(dl: DataLoader) =
  ## Démarre le producteur sur les indices courants (sans reshuffle).
  if dl.prefetchDepth <= 0: return
  stopPrefetch(dl)
  ensurePrefetchSync(dl)
  acquire(dl.pfLock)
  dl.pfQueue.setLen(0)
  dl.pfStop = false
  dl.pfAlive = true
  dl.pfConsume = 0
  release(dl.pfLock)
  createThread(dl.pfThread, producerMain, cast[pointer](dl))
  dl.pfThreadActive = true

proc takeBatch*(dl: DataLoader, k: int): tuple[x, y: Tensor] =
  ## Prochain batch de l'époque : file prefetch si active, sinon `fillBatch`.
  if dl.prefetchDepth <= 0:
    return fillBatch(dl, k)
  doAssert k == dl.pfConsume, "takeBatch: ordre prefetch violé"
  let msg = pfPop(dl)
  if msg.err.len > 0:
    stopPrefetch(dl)
    raise newException(ValueError, "prefetch producer: " & msg.err)
  if msg.eof:
    stopPrefetch(dl)
    raise newException(ValueError, "prefetch: fin inattendue avant le dernier batch")
  inc dl.pfConsume
  if dl.pfConsume == dl.numBatches:
    # Consommer l'eof et joindre.
    let endMsg = pfPop(dl)
    if endMsg.err.len > 0:
      stopPrefetch(dl)
      raise newException(ValueError, "prefetch producer: " & endMsg.err)
    stopPrefetch(dl)
  (msg.x, msg.y)

proc dataLoader*(ds: Dataset, batchSize: int, shuffle = true,
                 dropLast = false, rng: Rng = nil,
                 prefetchDepth = 0): DataLoader =
  doAssert batchSize >= 1
  doAssert ds.len > 0
  if prefetchDepth < 0:
    raise newException(ValueError, "prefetchDepth must be >= 0")
  if prefetchDepth > 64:
    raise newException(ValueError, "prefetchDepth must be <= 64")
  result = DataLoader(ds: ds, batchSize: batchSize, shuffle: shuffle,
                      dropLast: dropLast,
                      rng: (if not rng.isNil: rng else: newRng(0xDEADBEEF'u64)),
                      prefetchDepth: prefetchDepth,
                      indices: newSeq[int](ds.len))
  for i in 0..<ds.len: result.indices[i] = i
  result.inferShapes()
  result.numBatches = ds.len div batchSize
  if not dropLast and ds.len mod batchSize != 0: inc result.numBatches
  result.lastBatchN = ds.len mod batchSize
  if result.lastBatchN == 0: result.lastBatchN = batchSize

proc prepareEpoch*(dl: DataLoader) =
  ## Remet les indices, mélange si demandé, démarre le prefetch le cas échéant.
  stopPrefetch(dl)
  for i in 0..<dl.indices.len: dl.indices[i] = i
  if dl.shuffle:
    shuffle(dl.rng, dl.indices)
  inc dl.epoch
  dl.pfConsume = 0
  dl.cursor = 0
  if dl.prefetchDepth > 0:
    startPrefetch(dl)

iterator batches*(dl: DataLoader): tuple[x, y: Tensor] =
  ## Chaque époque, mélange l'ordre puis yield les batchs.
  prepareEpoch(dl)
  try:
    for k in 0..<dl.numBatches:
      yield takeBatch(dl, k)
  finally:
    stopPrefetch(dl)
