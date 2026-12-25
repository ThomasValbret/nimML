## Broadcasting NumPy-like + unbroadcast pour rétropropagation.
import ./tensor

proc broadcastShapes*(sa, sb: openArray[int]): seq[int] =
  let n = max(sa.len, sb.len)
  result = newSeq[int](n)
  for i in 0..<n:
    let ai = sa.len - n + i
    let bi = sb.len - n + i
    let a = if ai >= 0: sa[ai] else: 1
    let b = if bi >= 0: sb[bi] else: 1
    doAssert a == b or a == 1 or b == 1, "broadcastShapes: incompatible"
    result[i] = if a == 1: b else: a

proc broadcasted*(t: Tensor, outShape: openArray[int]): Tensor =
  ## Matérialise une vue diffusable en tenseur contigu.
  if t.shape == @outShape and t.isContiguous: return t
  t.broadcastTo(outShape).contiguous

proc unbroadcast*[T](g: TensorOf[T], target: openArray[int]): TensorOf[T] =
  ## Somme `g` sur les dimensions diffusées pour retrouver shape `target`.
  if g.shape == @target: return g.contiguous
  # Reject overflowing target products the same way `numel` / strides do.
  discard numel(target)
  let gc = g.contiguous
  result = zerosOf[T](target)
  let n = gc.shape.len
  let pad = n - target.len
  if pad < 0:
    raise newException(ValueError, "unbroadcast: target rank exceeds gradient")
  var tstrides = newSeq[int](target.len)
  var s = 1
  for i in countdown(target.len - 1, 0):
    tstrides[i] = s
    if target[i] < 0 or (target[i] != 0 and s > high(int) div target[i]):
      raise newException(ValueError, "unbroadcast: stride overflow")
    s *= target[i]
  var bstrides = newSeq[int](n)
  for i in 0..<n:
    let j = i - pad
    bstrides[i] = if j < 0: 0 else: (if target[j] == 1: 0 else: tstrides[j])
  let pg = gc.basePtr
  let pr = result.basePtr
  var idx = newSeq[int](n)
  for lin in 0..<gc.numel:
    var off = 0
    for i in 0..<n: off += idx[i] * bstrides[i]
    pr[off] += pg[lin]
    var k = n - 1
    while k >= 0:
      inc idx[k]
      if idx[k] < gc.shape[k]: break
      idx[k] = 0
      dec k
    if k < 0: break
