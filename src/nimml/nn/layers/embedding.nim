## Classic embedding table for integer indices carried as float32 Scalar ids.
## Prefer `token_embedding` for sequence models; this covers Dense-style tables.
import std/math
import ../../core/[alloc, tensor]
import ../../data/rng
import ../layer

type
  EmbeddingCtx* = ref object of LayerCtx
    savedIds*: seq[int]
    savedShape*: seq[int]

  EmbeddingLayer* = ref object of Layer
    numEmbeddings*, embeddingDim*: int
    padId*: int

proc embedding*(numEmbeddings, embeddingDim: int, padId = -1,
                name = "embedding"): EmbeddingLayer =
  if numEmbeddings <= 0 or numEmbeddings > 16_777_216 or embeddingDim <= 0:
    raise newException(ValueError, "embedding dimensions")
  if padId < -1 or padId >= numEmbeddings:
    raise newException(ValueError, "padding id")
  result = EmbeddingLayer(name: name, training: true,
    numEmbeddings: numEmbeddings, embeddingDim: embeddingDim, padId: padId)
  result.params = @[empty([numEmbeddings, embeddingDim])]
  result.params[0].randomNormalInPlace(0.0, 0.02)
  result.grads = @[zeros([numEmbeddings, embeddingDim])]
  if padId >= 0:
    for j in 0..<embeddingDim:
      result.params[0].basePtr[padId * embeddingDim + j] = 0

proc checkedId(v: Scalar, n: int): int =
  if not (v >= 0 and float64(v) < float64(n) and floor(float64(v)) == float64(v)):
    raise newException(ValueError, "invalid embedding id")
  int(v)

proc forwardEmbeddingCtx(l: EmbeddingLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  doAssert x.shape.len in {1, 2} and x.numel > 0
  let xc = x.contiguous
  var y: Tensor
  if x.shape.len == 1:
    y = zeros([x.shape[0], l.embeddingDim])
  else:
    y = zeros([x.shape[0], x.shape[1], l.embeddingDim])
  var savedIds: seq[int]
  var savedShape: seq[int]
  for i in 0..<x.numel:
    let id = checkedId(xc.basePtr[i], l.numEmbeddings)
    if l.training: savedIds.add(id)
    if id != l.padId:
      for j in 0..<l.embeddingDim:
        y.basePtr[i * l.embeddingDim + j] =
          l.params[0].basePtr[id * l.embeddingDim + j]
  if l.training: savedShape = x.shape
  (y, LayerCtx(EmbeddingCtx(savedIds: savedIds, savedShape: savedShape)))

proc backwardEmbeddingCtx(l: EmbeddingLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  let c = EmbeddingCtx(ctx)
  let expect = if c.savedShape.len == 1:
                 @[c.savedShape[0], l.embeddingDim]
               else:
                 @[c.savedShape[0], c.savedShape[1], l.embeddingDim]
  doAssert c.savedShape.len in {1, 2} and gy.shape == expect
  let gc = gy.contiguous
  for i, id in c.savedIds:
    if id != l.padId:
      for j in 0..<l.embeddingDim:
        l.grads[0].basePtr[id * l.embeddingDim + j] +=
          gc.basePtr[i * l.embeddingDim + j]
  result = zeros(c.savedShape)

method forwardCtx*(l: EmbeddingLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardEmbeddingCtx(l, x)

method backwardCtx*(l: EmbeddingLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardEmbeddingCtx(l, ctx, gy)

method forward*(l: EmbeddingLayer, x: Tensor): Tensor =
  let pair = forwardEmbeddingCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: EmbeddingLayer, gy: Tensor): Tensor =
  backwardEmbeddingCtx(l, takeRunCtx(l), gy)
