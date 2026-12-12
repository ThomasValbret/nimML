## DataLoader : itérateur de (xb, yb) avec shuffle optionnel.
## Prefetch multi-thread non implémenté : `prefetchDepth` doit rester 0 (M6).
## `makeBatch` alloue un batch frais (safe pour fit).
import ../core/tensor
import ./[rng, dataset]

type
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
    prefetchDepth*: int

proc inferShapes(dl: DataLoader) =
  let (x0, y0) = dl.ds.get(0)
  dl.xShape = @[dl.batchSize] & x0.shape
  dl.yShape = @[dl.batchSize] & y0.shape
  dl.xb = zeros(dl.xShape)
  dl.yb = zeros(dl.yShape)
  dl.xb2 = zeros(dl.xShape)
  dl.yb2 = zeros(dl.yShape)

proc dataLoader*(ds: Dataset, batchSize: int, shuffle = true,
                 dropLast = false, rng: Rng = nil,
                 prefetchDepth = 0): DataLoader =
  doAssert batchSize >= 1
  doAssert ds.len > 0
  if prefetchDepth != 0:
    raise newException(ValueError,
      "prefetchDepth != 0 is unsupported; pass 0 until a prefetch worker is qualified")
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

proc prepareEpoch*(dl: DataLoader) =
  ## Remet les indices et mélange si demandé.
  for i in 0..<dl.indices.len: dl.indices[i] = i
  if dl.shuffle:
    shuffle(dl.rng, dl.indices)
  inc dl.epoch

iterator batches*(dl: DataLoader): tuple[x, y: Tensor] =
  ## Chaque époque, mélange l'ordre puis yield les batchs.
  prepareEpoch(dl)
  for k in 0..<dl.numBatches:
    yield makeBatch(dl, k)
