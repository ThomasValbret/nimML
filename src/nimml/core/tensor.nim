## Tensor float32 — vues NumPy-like, buffers alignés.
## Remplissage aléatoire via `data/rng` (PCG32 thread-local), pas `std/random`.
import std/math
import ./alloc

type
  Tensor* = ref object
    buf*: Buffer
    shape*: seq[int]
    strides*: seq[int]
    offset*: int
    # ---- autograd (nil/false when not tracing) ----
    requiresGrad*: bool
    grad*: Tensor
    parents*: seq[Tensor]
    backwardFn*: proc(g: Tensor) {.gcsafe, closure.}

proc computeStrides(shape: openArray[int]): seq[int] =
  result = newSeq[int](shape.len)
  var s = 1
  for i in countdown(shape.len - 1, 0):
    result[i] = s
    if shape[i] < 0 or (shape[i] != 0 and s > high(int) div shape[i]):
      raise newException(ValueError, "stride excessive ou dimension negative")
    s *= shape[i]

proc numel*(shape: openArray[int]): int =
  result = 1
  for d in shape:
    if d < 0: raise newException(ValueError, "dimension negative")
    if d != 0 and result > high(int) div d:
      raise newException(ValueError, "taille excessive")
    result *= d

proc numel*(t: Tensor): int =
  numel(t.shape)

proc isContiguous*(t: Tensor): bool =
  if t.shape.len == 0 or t.numel == 0: return true
  var expected = 1
  for i in countdown(t.shape.len - 1, 0):
    if t.shape[i] == 0: return true
    if t.strides[i] != expected: return false
    if expected > high(int) div t.shape[i]: return false
    expected *= t.shape[i]
  true

proc basePtr*(t: Tensor): ptr UncheckedArray[Scalar] {.inline.} =
  ## Pointeur sur `t[0]` (offset inclus).
  if t.buf == nil or t.buf.data == nil: return nil
  if t.offset == 0: t.buf.data
  else: cast[ptr UncheckedArray[Scalar]](
          cast[uint](t.buf.data) + uint(t.offset * sizeof(Scalar)))

proc offsetPtr*(p: ptr UncheckedArray[Scalar], i: int): ptr UncheckedArray[Scalar] {.inline.} =
  cast[ptr UncheckedArray[Scalar]](cast[uint](p) + uint(i * sizeof(Scalar)))

proc newTensor*(shape: openArray[int], alignment: int = DefaultAlign,
               zeroed: bool = true): Tensor =
  let strides = computeStrides(shape)
  Tensor(buf: newBuffer(numel(shape), alignment, zeroed),
         shape: @shape, strides: strides, offset: 0)

proc zeros*(shape: openArray[int]): Tensor = newTensor(shape, zeroed = true)
proc empty*(shape: openArray[int]): Tensor = newTensor(shape, zeroed = false)
proc zerosLike*(t: Tensor): Tensor = newTensor(t.shape)

proc fill*(t: Tensor, v: Scalar) =
  if t.numel == 0: return
  for i,s in t.strides:
    if s == 0 and t.shape[i] > 1:
      raise newException(ValueError,"vue diffusee en lecture seule")
  if t.isContiguous:
    let n = t.numel
    let p = t.basePtr
    for i in 0..<n: p[i] = v
  else:
    var idx = newSeq[int](t.shape.len)
    while true:
      var off = t.offset
      for d in 0..<t.shape.len: off += idx[d] * t.strides[d]
      t.buf.data[off] = v
      var k = t.shape.len - 1
      while k >= 0:
        inc idx[k]
        if idx[k] < t.shape[k]: break
        idx[k] = 0; dec k
      if k < 0: break

proc ones*(shape: openArray[int]): Tensor =
  result = empty(shape)
  result.fill(1.0)

proc full*(shape: openArray[int], v: Scalar): Tensor =
  result = empty(shape)
  result.fill(v)

proc eye*(n: int): Tensor =
  result = zeros([n, n])
  for i in 0..<n: result.buf.data[i * n + i] = 1.0

proc arange*(n: int): Tensor =
  result = newTensor([n])
  for i in 0..<n: result.buf.data[i] = Scalar(i)

proc `[]`*(t: Tensor, idx: varargs[int]): Scalar =
  doAssert idx.len == t.shape.len
  var off = t.offset
  for i in 0..<idx.len:
    doAssert idx[i] >= 0 and idx[i] < t.shape[i]
    off += idx[i] * t.strides[i]
  t.buf.data[off]

proc `[]=`*(t: Tensor, idx: varargs[int], v: Scalar) =
  if idx.len != t.shape.len: raise newException(ValueError, "rang invalide")
  var off = t.offset
  for i in 0..<idx.len:
    if idx[i] < 0 or idx[i] >= t.shape[i]:
      raise newException(IndexDefect, "indice invalide")
    if t.strides[i] == 0 and t.shape[i] > 1:
      raise newException(ValueError, "vue diffusee en lecture seule")
    off += idx[i] * t.strides[i]
  t.buf.data[off] = v

proc reshape*(t: Tensor, shape: openArray[int]): Tensor =
  doAssert t.isContiguous and numel(shape) == t.numel
  Tensor(buf: t.buf, shape: @shape, strides: computeStrides(shape), offset: t.offset)

proc transpose*(t: Tensor): Tensor =
  doAssert t.shape.len == 2
  Tensor(buf: t.buf, shape: @[t.shape[1], t.shape[0]],
         strides: @[t.strides[1], t.strides[0]], offset: t.offset)

proc slice*(t: Tensor, dim, a, b: int): Tensor =
  doAssert a >= 0 and b <= t.shape[dim] and a < b
  var sh = t.shape
  sh[dim] = b - a
  var off = t.offset + a * t.strides[dim]
  Tensor(buf: t.buf, shape: sh, strides: t.strides, offset: off)

proc contiguous*(t: Tensor): Tensor =
  ## Matérialise une copie C-contiguë si nécessaire.
  if t.isContiguous: return t
  result = newTensor(t.shape)
  if t.numel == 0: return
  var idx = newSeq[int](t.shape.len)
  var lin = 0
  while true:
    var off = t.offset
    for d in 0..<t.shape.len: off += idx[d] * t.strides[d]
    result.buf.data[lin] = t.buf.data[off]; inc lin
    var k = t.shape.len - 1
    while k >= 0:
      inc idx[k]
      if idx[k] < t.shape[k]: break
      idx[k] = 0; dec k
    if k < 0: break

proc copyInto*(dst, src: Tensor) =
  ## Copie logique src -> dst. Les vues diffusées ne sont pas des sorties valides.
  doAssert dst.numel == src.numel
  let n = dst.numel
  if n == 0: return
  for i, stride in dst.strides:
    if stride == 0 and dst.shape[i] > 1:
      raise newException(ValueError, "copyInto: destination diffusee")
  var s = src.contiguous
  if dst.buf == s.buf:
    var snapshot = empty(src.shape)
    copyMem(snapshot.basePtr, s.basePtr, n * sizeof(Scalar))
    s = snapshot
  if dst.isContiguous:
    copyMem(dst.basePtr, s.basePtr, n * sizeof(Scalar))
  else:
    var idx = newSeq[int](dst.shape.len)
    var lin = 0
    while true:
      var off = dst.offset
      for d in 0..<dst.shape.len: off += idx[d] * dst.strides[d]
      dst.buf.data[off] = s.buf.data[s.offset + lin]; inc lin
      var k = dst.shape.len - 1
      while k >= 0:
        inc idx[k]
        if idx[k] < dst.shape[k]: break
        idx[k] = 0; dec k
      if k < 0: break

proc broadcastTo*(t: Tensor, shape: openArray[int]): Tensor =
  ## Vue strided avec strides=0 sur les dimensions diffusées.
  discard numel(shape)
  let extra = shape.len - t.shape.len
  doAssert extra >= 0
  for i in 0..<t.shape.len:
    doAssert t.shape[i] == shape[i + extra] or t.shape[i] == 1
  var st = newSeq[int](shape.len)
  for i in 0..<extra: st[i] = 0
  for i in 0..<t.shape.len:
    st[extra + i] = if t.shape[i] == 1: 0 else: t.strides[i]
  Tensor(buf: t.buf, shape: @shape, strides: st, offset: t.offset)
