import std/math
import ../../core/[alloc, tensor, token_ids]
import ../../ops/gemm
import ../../data/rng
import ../layer
import ./sequence_common

type TokenEmbeddingLayer* = ref object of Layer
  vocab*, d*: int
  padId*: int
  savedIds: seq[int]
  savedShape: seq[int]

proc tokenEmbedding*(vocab, d: int, padId = -1): TokenEmbeddingLayer =
  trCheck(vocab > 0 and vocab <= MaxTokenVocab and d > 0, "embedding dimensions")
  trCheck(padId >= -1 and padId < vocab, "padding id")
  result = TokenEmbeddingLayer(name: "tokenEmbedding", training: true,
                               vocab: vocab, d: d, padId: padId)
  result.params = @[initWeight([vocab, d], vocab, d)]
  result.grads = @[zeros([vocab, d])]
  if padId >= 0:
    for j in 0..<d: result.params[0].basePtr[padId * d + j] = 0

proc checkedToken*(v: Scalar, vocab: int): int =
  ## Compatibility helper for Scalar / Tensor ids (exact float integers only).
  int(fromFloatToken(v, vocab))

proc checkedToken*(id: TokenId, vocab: int): int =
  checkedTokenId(id, vocab)

proc embedTokens*(l: TokenEmbeddingLayer, ids: TokenIds): Tensor =
  ## Canonical integer-id path — vocab may exceed the float32 exact range.
  trCheck(ids.shape.len == 2 and ids.numel > 0, "token ids [B,T]")
  trCheck(ids.data.len == ids.shape[0] * ids.shape[1], "token ids length")
  result = zeros([ids.shape[0], ids.shape[1], l.d])
  l.savedIds.setLen(0)
  l.savedShape = @[]
  for i in 0..<ids.numel:
    let id = checkedTokenId(ids.data[i], l.vocab)
    if l.training: l.savedIds.add(id)
    if id != l.padId:
      for j in 0..<l.d:
        result.basePtr[i * l.d + j] = l.params[0].basePtr[id * l.d + j]
  if l.training: l.savedShape = ids.shape

method forward*(l: TokenEmbeddingLayer, x: Tensor): Tensor =
  ## Layer contract bridge: decode exact Scalar integers into `TokenIds`.
  trCheck(x.shape.len == 2 and x.numel > 0, "token ids [B,T]")
  embedTokens(l, tokenIdsFromTensor(x, l.vocab))

method backward*(l: TokenEmbeddingLayer, gy: Tensor): Tensor =
  trCheck(l.savedShape.len == 2 and gy.shape == @[l.savedShape[0], l.savedShape[1], l.d],
          "embedding gradient/cache")
  let gc = gy.contiguous
  for i, id in l.savedIds:
    if id != l.padId:
      for j in 0..<l.d:
        l.grads[0].basePtr[id * l.d + j] += gc.basePtr[i * l.d + j]
  result = zeros(l.savedShape) # discrete indices have no derivative
  l.savedIds.setLen(0)
  l.savedShape = @[]
