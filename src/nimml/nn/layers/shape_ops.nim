## Couches de forme pour import/export ONNX : Reshape, Transpose.
## API publique Tensor uniquement (pas de `.buf`).
import ../../core/tensor
import ../layer

type
  ReshapeLayer* = ref object of Layer
    target*: seq[int] ## forme fixe (un -1 max, résolu au premier forward)
    inShape: seq[int]

  TransposeLayer* = ref object of Layer
    perm*: seq[int]
    inShape: seq[int]

proc reshapeLayer*(shape: openArray[int]; name = ""): ReshapeLayer =
  if shape.len == 0:
    raise newException(ValueError, "reshapeLayer: empty shape")
  var neg = 0
  for d in shape:
    if d == -1: inc neg
    elif d < 0:
      raise newException(ValueError, "reshapeLayer: invalid dim " & $d)
  if neg > 1:
    raise newException(ValueError, "reshapeLayer: at most one -1")
  ReshapeLayer(name: name, training: true, target: @shape)

proc resolveShape(target: seq[int]; n: int): seq[int] =
  result = target
  var known = 1
  var negIdx = -1
  for i, d in result:
    if d == -1:
      negIdx = i
    else:
      if d != 0 and known > high(int) div d:
        raise newException(ValueError, "reshapeLayer: shape overflow")
      known *= d
  if negIdx >= 0:
    if known <= 0 or n mod known != 0:
      raise newException(ValueError, "reshapeLayer: cannot resolve -1")
    result[negIdx] = n div known
  elif known != n:
    raise newException(ValueError, "reshapeLayer: numel mismatch " & $known &
                       " vs " & $n)

method forward*(l: ReshapeLayer; x: Tensor): Tensor =
  l.inShape = x.shape
  let sh = resolveShape(l.target, x.numel)
  result = empty(sh)
  result.copyInto(x.contiguous)

method backward*(l: ReshapeLayer; gy: Tensor): Tensor =
  result = empty(l.inShape)
  result.copyInto(gy.contiguous)

proc transposeLayer*(perm: openArray[int]; name = ""): TransposeLayer =
  if perm.len == 0:
    raise newException(ValueError, "transposeLayer: empty perm")
  var seen = newSeq[bool](perm.len)
  for p in perm:
    if p < 0 or p >= perm.len or seen[p]:
      raise newException(ValueError, "transposeLayer: invalid perm " & $perm)
    seen[p] = true
  TransposeLayer(name: name, training: true, perm: @perm)

proc transposeLayer*(name = ""): TransposeLayer =
  ## Default: swap last two axes resolved at forward (rank 2 → [1,0]).
  TransposeLayer(name: name, training: true, perm: @[])

proc applyPerm(x: Tensor; perm: seq[int]): Tensor =
  let rank = x.shape.len
  if perm.len != rank:
    raise newException(ValueError, "transpose: perm rank mismatch")
  var outShape = newSeq[int](rank)
  for i, p in perm:
    outShape[i] = x.shape[p]
  result = empty(outShape)
  let src = x.contiguous
  let ps = src.basePtr
  let pr = result.basePtr
  var srcStride = newSeq[int](rank)
  var s = 1
  for i in countdown(rank - 1, 0):
    srcStride[i] = s
    s *= src.shape[i]
  for lin in 0..<src.numel:
    var t = lin
    var outCoords = newSeq[int](rank)
    for i in countdown(rank - 1, 0):
      outCoords[i] = t mod outShape[i]
      t = t div outShape[i]
    var srcOff = 0
    for i, a in perm:
      srcOff += outCoords[i] * srcStride[a]
    pr[lin] = ps[srcOff]

method forward*(l: TransposeLayer; x: Tensor): Tensor =
  l.inShape = x.shape
  var perm = l.perm
  if perm.len == 0:
    if x.shape.len != 2:
      raise newException(ValueError, "transposeLayer: default perm needs rank 2")
    perm = @[1, 0]
  if x.shape.len == 2 and perm == @[1, 0]:
    result = empty([x.shape[1], x.shape[0]])
    # use public transpose then copy into contiguous buffer
    let v = x.transpose
    result.copyInto(v.contiguous)
  else:
    result = applyPerm(x, perm)

method backward*(l: TransposeLayer; gy: Tensor): Tensor =
  var perm = l.perm
  if perm.len == 0:
    perm = @[1, 0]
  # Inverse permutation
  var inv = newSeq[int](perm.len)
  for o, a in perm:
    inv[a] = o
  result = applyPerm(gy, inv)
