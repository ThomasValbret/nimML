## Classic embedding table for integer indices carried as float32 Scalar ids.
## Prefer `token_embedding` for sequence models; this covers Dense-style tables.
import std/math
import ../../core/[alloc, tensor]
import ../../data/rng
import ../layer

type
  EmbeddingLayer* = ref object of Layer
    numEmbeddings*, embeddingDim*: int
    padId*: int
    savedIds: seq[int]
    savedShape: seq[int]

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

method forward*(l: EmbeddingLayer, x: Tensor): Tensor =
  doAssert x.shape.len in {1, 2} and x.numel > 0
  let xc = x.contiguous
  if x.shape.len == 1:
    result = zeros([x.shape[0], l.embeddingDim])
  else:
    result = zeros([x.shape[0], x.shape[1], l.embeddingDim])
  l.savedIds.setLen(0)
  l.savedShape = @[]
  for i in 0..<x.numel:
    let id = checkedId(xc.basePtr[i], l.numEmbeddings)
    if l.training: l.savedIds.add(id)
    if id != l.padId:
      for j in 0..<l.embeddingDim:
        result.basePtr[i * l.embeddingDim + j] =
          l.params[0].basePtr[id * l.embeddingDim + j]
  if l.training: l.savedShape = x.shape

method backward*(l: EmbeddingLayer, gy: Tensor): Tensor =
  let expect = if l.savedShape.len == 1:
                 @[l.savedShape[0], l.embeddingDim]
               else:
                 @[l.savedShape[0], l.savedShape[1], l.embeddingDim]
  doAssert l.savedShape.len in {1, 2} and gy.shape == expect
  let gc = gy.contiguous
  for i, id in l.savedIds:
    if id != l.padId:
      for j in 0..<l.embeddingDim:
        l.grads[0].basePtr[id * l.embeddingDim + j] +=
          gc.basePtr[i * l.embeddingDim + j]
  result = zeros(l.savedShape)
  l.savedIds.setLen(0)
  l.savedShape = @[]
