import std/math
import ../../core/[alloc,tensor]
import ../../ops/gemm
import ../../data/rng
import ../layer
import ./sequence_common

type TokenEmbeddingLayer* = ref object of Layer
  vocab*, d*: int
  padId*: int
  savedIds: seq[int]
  savedShape: seq[int]

proc tokenEmbedding*(vocab,d: int, padId = -1): TokenEmbeddingLayer =
  # Tensor float32 encodes integers exactly only up to 2^24.
  trCheck(vocab > 0 and vocab <= 16777216 and d > 0, "embedding dimensions")
  trCheck(padId >= -1 and padId < vocab, "padding id")
  result = TokenEmbeddingLayer(name: "tokenEmbedding", training: true,
                               vocab: vocab, d: d, padId: padId)
  result.params = @[initWeight([vocab,d],vocab,d)]
  result.grads = @[zeros([vocab,d])]
  if padId >= 0:
    for j in 0..<d: result.params[0].basePtr[padId*d+j] = 0

proc checkedToken*(v: Scalar, vocab: int): int =
  trCheck(v >= 0 and float64(v) < float64(vocab) and floor(float64(v)) == float64(v),
          "invalid token id")
  int(v)

method forward*(l: TokenEmbeddingLayer, x: Tensor): Tensor =
  trCheck(x.shape.len == 2 and x.numel > 0, "token ids [B,T]")
  let xc = x.contiguous
  result = zeros([x.shape[0],x.shape[1],l.d])
  l.savedIds.setLen(0)
  l.savedShape = @[]
  for i in 0..<x.numel:
    let id = checkedToken(xc.basePtr[i],l.vocab)
    if l.training: l.savedIds.add(id)
    if id != l.padId:
      for j in 0..<l.d:
        result.basePtr[i*l.d+j] = l.params[0].basePtr[id*l.d+j]
  if l.training: l.savedShape = x.shape

method backward*(l: TokenEmbeddingLayer, gy: Tensor): Tensor =
  trCheck(l.savedShape.len == 2 and gy.shape == @[l.savedShape[0],l.savedShape[1],l.d],
          "embedding gradient/cache")
  let gc = gy.contiguous
  for i,id in l.savedIds:
    if id != l.padId:
      for j in 0..<l.d:
        l.grads[0].basePtr[id*l.d+j] += gc.basePtr[i*l.d+j]
  result = zeros(l.savedShape) # discrete indices have no derivative
  l.savedIds.setLen(0)
  l.savedShape = @[]

