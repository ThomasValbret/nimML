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
    if a < 0 or b < 0 or not (a == b or a == 1 or b == 1):
      raise newException(TensorError, "broadcastShapes: incompatible dimensions")
    result[i] = if a == 1: b else: a

proc broadcasted*(t: Tensor, outShape: openArray[int]): Tensor =
  ## Matérialise une vue diffusable en tenseur contigu.
  if t.shape == @outShape and t.isContiguous: return t
  t.broadcastTo(outShape).contiguous

proc unbroadcast*[T](g: TensorOf[T], target: openArray[int]): TensorOf[T] =
  ## Somme `g` sur les dimensions diffusées pour retrouver shape `target`.
  ## The target must have been broadcastable to exactly g.shape.
  if g == nil:
    raise newException(TensorError, "unbroadcast: nil gradient")
  let n = g.shape.len
  let pad = n - target.len
  if pad < 0:
    raise newException(TensorError, "unbroadcast: target rank exceeds gradient")
  # Reject incompatible axes before materializing g or allocating the output.
  # In particular, a zero target axis cannot receive a nonempty gradient.
  for j in 0..<target.len:
    let d = target[j]
    if d < 0 or not (d == 1 or d == g.shape[pad + j]):
      raise newException(TensorError, "unbroadcast: incompatible target dimension")
  if g.shape == @target: return g.contiguous
  let gc = g.contiguous
  result = zerosOf[T](target)
  if gc.numel == 0: return
  let tstrides = result.strides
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
