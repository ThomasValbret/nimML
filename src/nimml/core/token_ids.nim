## Integer token identifiers — exact IDs beyond the float32 mantissa (2^24).
import std/math
import ./[alloc, tensor]

type
  TokenId* = int32
  TokenIds* = object
    shape*: seq[int]
    data*: seq[TokenId]

const
  ## Largest vocabulary accepted on the integer path (TokenId = int32).
  MaxTokenVocab* = int(high(int32))
  ## Exact integer range representable in float32 / Scalar tensors.
  ExactFloatTokenLimit* = 16_777_216

proc tokenNumel*(shape: openArray[int]): int =
  result = 1
  for d in shape:
    if d < 0: raise newException(ValueError, "token shape negative")
    if d != 0 and result > high(int) div d:
      raise newException(ValueError, "token shape excessive")
    result *= d

proc numel*(ids: TokenIds): int = ids.data.len

proc checkedTokenId*(id: int, vocab: int): int =
  if vocab <= 0 or vocab > MaxTokenVocab:
    raise newException(ValueError, "invalid vocabulary size")
  if id < 0 or id >= vocab:
    raise newException(ValueError, "invalid token id")
  id

proc checkedTokenId*(id: TokenId, vocab: int): int =
  checkedTokenId(int(id), vocab)

proc tokenIds*(shape: openArray[int], values: openArray[int]): TokenIds =
  let n = tokenNumel(shape)
  if values.len != n:
    raise newException(ValueError, "token ids length mismatch")
  result.shape = @shape
  result.data = newSeq[TokenId](n)
  for i, v in values:
    if v < low(TokenId) or v > high(TokenId):
      raise newException(ValueError, "token id out of int32 range")
    result.data[i] = TokenId(v)

proc tokenIds*(values: openArray[int]): TokenIds =
  ## Row vector shape `[1, T]` for a single sequence.
  tokenIds([1, values.len], values)

proc tokenIdsBatched*(rows: openArray[seq[int]]): TokenIds =
  if rows.len == 0:
    raise newException(ValueError, "empty token batch")
  let t = rows[0].len
  var flat = newSeq[int](rows.len * t)
  for b, row in rows:
    if row.len != t:
      raise newException(ValueError, "ragged token batch")
    for i, id in row:
      flat[b * t + i] = id
  tokenIds([rows.len, t], flat)

proc fromFloatToken*(v: Scalar, vocab: int): TokenId =
  ## Decode a Scalar-held id. Only exact integers in `[0, vocab)` are accepted;
  ## values beyond `ExactFloatTokenLimit` cannot be represented faithfully.
  if vocab <= 0 or vocab > MaxTokenVocab:
    raise newException(ValueError, "invalid vocabulary size")
  let x = float64(v)
  if not (x >= 0 and x < float64(vocab) and floor(x) == x):
    raise newException(ValueError, "invalid token id")
  if vocab > ExactFloatTokenLimit and x >= float64(ExactFloatTokenLimit):
    raise newException(ValueError,
      "token id exceeds float32 exact integer range; use TokenIds")
  TokenId(int(x))

proc tokenIdsFromTensor*(t: Tensor, vocab = -1): TokenIds =
  if t == nil or t.shape.len == 0 or t.numel == 0:
    raise newException(ValueError, "empty token tensor")
  let tc = t.contiguous
  result.shape = t.shape
  result.data = newSeq[TokenId](t.numel)
  let lim = if vocab > 0: vocab else: ExactFloatTokenLimit
  for i in 0..<t.numel:
    result.data[i] = fromFloatToken(tc.basePtr[i], lim)

proc toTensor*(ids: TokenIds): Tensor =
  ## Bridge to the float32 Layer API. Rejects ids that float32 cannot store exactly.
  if ids.data.len != tokenNumel(ids.shape):
    raise newException(ValueError, "token ids corrupt")
  result = empty(ids.shape)
  for i, id in ids.data:
    if int(id) >= ExactFloatTokenLimit:
      raise newException(ValueError,
        "token id exceeds float32 exact integer range; keep TokenIds")
    result.basePtr[i] = Scalar(id)

proc `[]`*(ids: TokenIds, i: int): TokenId {.inline.} = ids.data[i]

proc `[]=`*(ids: var TokenIds, i: int, v: TokenId) {.inline.} = ids.data[i] = v
