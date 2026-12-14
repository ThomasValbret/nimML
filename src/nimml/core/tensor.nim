## Tensor float32 — vues NumPy-like, buffers alignés.
## Remplissage aléatoire via `data/rng` (PCG32 thread-local), pas `std/random`.
## Validation géométrique aux frontières publiques ; pas dans les boucles chaudes.
import std/math
import ./alloc

type
  TensorError* = object of ValueError
  Tensor* = ref object
    ## Champs non exportés : accès lecture via getters ; écriture Autograd
    ## via `attachOp` / setters ; géométrie brute via `tensor_unsafe`.
    buf: Buffer
    shape: seq[int]
    strides: seq[int]
    offset: int
    # ---- autograd (nil/false when not tracing) ----
    requiresGrad: bool
    grad: Tensor
    parents: seq[Tensor]
    backwardFn: proc(g: Tensor) {.gcsafe, closure.}

  ViewOpKind* = enum
    voReshape
    voTranspose
    voSlice
    voBroadcast
    voContiguous

  ViewMeta* = object
    kind*: ViewOpKind
    sliceDim*: int
    sliceA*: int
    sliceB*: int

  TrackViewFn* = proc(view, parent: Tensor; meta: ViewMeta) {.gcsafe.}

## Enregistré par `autograd` au chargement du module (évite le cycle d'import).
var trackViewImpl*: TrackViewFn

# ---- Accesseurs publics (lecture) / setters Autograd ----

proc shape*(t: Tensor): lent seq[int] {.inline.} = t.shape
proc strides*(t: Tensor): lent seq[int] {.inline.} = t.strides
proc offset*(t: Tensor): int {.inline.} = t.offset
proc requiresGrad*(t: Tensor): bool {.inline.} = t.requiresGrad
proc `requiresGrad=`*(t: Tensor; v: bool) {.inline.} = t.requiresGrad = v
proc grad*(t: Tensor): Tensor {.inline.} = t.grad
proc `grad=`*(t: Tensor; g: Tensor) {.inline.} = t.grad = g
proc parents*(t: Tensor): lent seq[Tensor] {.inline.} = t.parents
proc backwardFn*(t: Tensor): proc(g: Tensor) {.gcsafe, closure.} {.inline.} =
  t.backwardFn

proc attachOp*(d: Tensor; parents: seq[Tensor];
              bwd: proc(g: Tensor) {.gcsafe, closure.}) {.inline.} =
  ## Écriture centralisée parents/backwardFn/requiresGrad (ex-makeOp).
  d.parents = parents
  d.backwardFn = bwd
  d.requiresGrad = true

proc sameBuffer*(a, b: Tensor): bool {.inline.} =
  a != nil and b != nil and a.buf != nil and a.buf == b.buf

proc computeStrides*(shape: openArray[int]): seq[int] =
  result = newSeq[int](shape.len)
  var s = 1
  for i in countdown(shape.len - 1, 0):
    result[i] = s
    if shape[i] < 0 or (shape[i] != 0 and s > high(int) div shape[i]):
      raise newException(TensorError, "stride excessive ou dimension negative")
    s *= shape[i]

proc numel*(shape: openArray[int]): int =
  result = 1
  for d in shape:
    if d < 0: raise newException(TensorError, "dimension negative")
    if d != 0 and result > high(int) div d:
      raise newException(TensorError, "taille excessive")
    result *= d

proc numel*(t: Tensor): int =
  numel(t.shape)

proc reachableIndexRange*(shape, strides: openArray[int], offset: int): tuple[minI, maxI: int] =
  ## Indices extrêmes atteignables dans le buffer (numel > 0).
  if shape.len != strides.len:
    raise newException(TensorError, "shape/strides de rangs différents")
  var minI = offset
  var maxI = offset
  for i in 0..<shape.len:
    if shape[i] < 0:
      raise newException(TensorError, "dimension negative")
    if shape[i] == 0:
      return (0, -1)  # tenseur vide : aucun accès
    let last = shape[i] - 1
    if strides[i] > 0:
      maxI += last * strides[i]
    elif strides[i] < 0:
      minI += last * strides[i]
  (minI, maxI)

proc validateGeometry*(buf: Buffer; shape, strides: openArray[int]; offset: int) =
  ## Invariants de vue : rangs, offset, span ⊆ buffer.
  if shape.len != strides.len:
    raise newException(TensorError, "shape/strides de rangs différents")
  if offset < 0:
    raise newException(TensorError, "offset negatif")
  for d in shape:
    if d < 0: raise newException(TensorError, "dimension negative")
  let n = numel(shape)
  if n == 0: return
  if buf == nil or buf.data == nil or buf.len <= 0:
    raise newException(TensorError, "buffer manquant pour tenseur non vide")
  let (minI, maxI) = reachableIndexRange(shape, strides, offset)
  if minI < 0 or maxI >= buf.len:
    raise newException(TensorError,
      "vue hors buffer (min=" & $minI & " max=" & $maxI & " len=" & $buf.len & ")")

proc checkTensor*(t: Tensor) =
  ## Valide la géométrie d'un tenseur existant (frontière / debug).
  if t == nil:
    raise newException(TensorError, "tenseur nil")
  validateGeometry(t.buf, t.shape, t.strides, t.offset)
  if t.grad != nil and t.grad.shape != t.shape:
    raise newException(TensorError, "grad.shape != tensor.shape")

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

proc unsafeBuf*(t: Tensor): Buffer {.inline.} = t.buf
proc unsafeData*(t: Tensor): ptr UncheckedArray[Scalar] {.inline.} =
  if t.buf.isNil: nil else: t.buf.data
proc unsafeOffset*(t: Tensor): int {.inline.} = t.offset
proc unsafeStrides*(t: Tensor): seq[int] {.inline.} = t.strides
proc unsafeShape*(t: Tensor): seq[int] {.inline.} = t.shape
proc unsafeBasePtr*(t: Tensor): ptr UncheckedArray[Scalar] {.inline.} = t.basePtr

proc newTensor*(shape: openArray[int], alignment: int = DefaultAlign,
               zeroed: bool = true): Tensor =
  let strides = computeStrides(shape)
  result = Tensor(buf: newBuffer(numel(shape), alignment, zeroed),
                  shape: @shape, strides: strides, offset: 0)
  validateGeometry(result.buf, result.shape, result.strides, result.offset)

proc zeros*(shape: openArray[int]): Tensor = newTensor(shape, zeroed = true)
proc empty*(shape: openArray[int]): Tensor = newTensor(shape, zeroed = false)
proc zerosLike*(t: Tensor): Tensor = newTensor(t.shape)

proc fill*(t: Tensor, v: Scalar) =
  if t.numel == 0: return
  for i,s in t.strides:
    if s == 0 and t.shape[i] > 1:
      raise newException(TensorError, "vue diffusee en lecture seule")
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
  if idx.len != t.shape.len:
    raise newException(TensorError, "rang invalide")
  var off = t.offset
  for i in 0..<idx.len:
    if idx[i] < 0 or idx[i] >= t.shape[i]:
      raise newException(IndexDefect, "indice invalide")
    off += idx[i] * t.strides[i]
  if t.buf == nil or t.buf.data == nil or off < 0 or off >= t.buf.len:
    raise newException(TensorError, "lecture hors buffer")
  t.buf.data[off]

proc `[]=`*(t: Tensor, idx: varargs[int], v: Scalar) =
  if idx.len != t.shape.len: raise newException(TensorError, "rang invalide")
  var off = t.offset
  for i in 0..<idx.len:
    if idx[i] < 0 or idx[i] >= t.shape[i]:
      raise newException(IndexDefect, "indice invalide")
    if t.strides[i] == 0 and t.shape[i] > 1:
      raise newException(TensorError, "vue diffusee en lecture seule")
    off += idx[i] * t.strides[i]
  if t.buf == nil or t.buf.data == nil or off < 0 or off >= t.buf.len:
    raise newException(TensorError, "ecriture hors buffer")
  t.buf.data[off] = v

proc maybeTrackView(view, parent: Tensor; meta: ViewMeta) {.inline, gcsafe.} =
  ## `trackViewImpl` est un global enregistré par autograd ; cast gcsafe
  ## volontaire (même modèle que les closures `makeOp` existantes).
  if parent == nil or not parent.requiresGrad: return
  {.cast(gcsafe).}:
    let fn = trackViewImpl
    if fn != nil: fn(view, parent, meta)

# ---------------------------------------------------------------------------
# Vues géométriques sans Autograd (contrat expert : géométrie déjà valide)
# ---------------------------------------------------------------------------

proc unsafeReshape*(t: Tensor, shape: openArray[int]): Tensor =
  ## Vue reshape sans validation ni Autograd.
  Tensor(buf: t.buf, shape: @shape, strides: computeStrides(shape), offset: t.offset)

proc unsafeTranspose*(t: Tensor): Tensor =
  ## Vue transpose 2D sans validation ni Autograd.
  Tensor(buf: t.buf, shape: @[t.shape[1], t.shape[0]],
         strides: @[t.strides[1], t.strides[0]], offset: t.offset)

proc unsafeSlice*(t: Tensor, dim, a, b: int): Tensor =
  ## Vue slice sans validation ni Autograd.
  var sh = t.shape
  sh[dim] = b - a
  Tensor(buf: t.buf, shape: sh, strides: t.strides,
         offset: t.offset + a * t.strides[dim])

proc unsafeBroadcastTo*(t: Tensor, shape: openArray[int]): Tensor =
  ## Vue broadcast sans validation ni Autograd.
  let extra = shape.len - t.shape.len
  var st = newSeq[int](shape.len)
  for i in 0..<extra: st[i] = 0
  for i in 0..<t.shape.len:
    st[extra + i] = if t.shape[i] == 1: 0 else: t.strides[i]
  Tensor(buf: t.buf, shape: @shape, strides: st, offset: t.offset)

proc unsafeTensor*(buf: Buffer; shape, strides: openArray[int]; offset: int): Tensor =
  ## Construction brute sans validation (API experte).
  Tensor(buf: buf, shape: @shape, strides: @strides, offset: offset)

# ---------------------------------------------------------------------------
# API publique : validation + Autograd via hook
# ---------------------------------------------------------------------------

proc reshape*(t: Tensor, shape: openArray[int]): Tensor =
  if not t.isContiguous:
    raise newException(TensorError, "reshape: tenseur non contigu")
  if numel(shape) != t.numel:
    raise newException(TensorError, "reshape: numel incompatible")
  let strides = computeStrides(shape)
  validateGeometry(t.buf, shape, strides, t.offset)
  result = Tensor(buf: t.buf, shape: @shape, strides: strides, offset: t.offset)
  maybeTrackView(result, t, ViewMeta(kind: voReshape))

proc transpose*(t: Tensor): Tensor =
  if t.shape.len != 2:
    raise newException(TensorError, "transpose: rang != 2")
  let sh = [t.shape[1], t.shape[0]]
  let st = [t.strides[1], t.strides[0]]
  validateGeometry(t.buf, sh, st, t.offset)
  result = Tensor(buf: t.buf, shape: @sh, strides: @st, offset: t.offset)
  maybeTrackView(result, t, ViewMeta(kind: voTranspose))

proc slice*(t: Tensor, dim, a, b: int): Tensor =
  if dim < 0 or dim >= t.shape.len:
    raise newException(TensorError, "slice: dimension invalide")
  if a < 0 or b > t.shape[dim] or a >= b:
    raise newException(TensorError, "slice: bornes invalides")
  var sh = t.shape
  sh[dim] = b - a
  let off = t.offset + a * t.strides[dim]
  validateGeometry(t.buf, sh, t.strides, off)
  result = Tensor(buf: t.buf, shape: sh, strides: t.strides, offset: off)
  maybeTrackView(result, t, ViewMeta(kind: voSlice, sliceDim: dim, sliceA: a, sliceB: b))

proc contiguous*(t: Tensor): Tensor =
  ## Matérialise une copie C-contiguë si nécessaire.
  if t.isContiguous: return t
  result = newTensor(t.shape)
  if t.numel == 0:
    maybeTrackView(result, t, ViewMeta(kind: voContiguous))
    return
  var idx = newSeq[int](t.shape.len)
  var lin = 0
  while true:
    var off = t.offset
    for d in 0..<t.shape.len: off += idx[d] * t.strides[d]
    if off < 0 or t.buf == nil or off >= t.buf.len:
      raise newException(TensorError, "contiguous: lecture hors buffer")
    result.buf.data[lin] = t.buf.data[off]; inc lin
    var k = t.shape.len - 1
    while k >= 0:
      inc idx[k]
      if idx[k] < t.shape[k]: break
      idx[k] = 0; dec k
    if k < 0: break
  maybeTrackView(result, t, ViewMeta(kind: voContiguous))

proc copyInto*(dst, src: Tensor) =
  ## Copie logique src -> dst. Les vues diffusées ne sont pas des sorties valides.
  if dst.numel != src.numel:
    raise newException(TensorError, "copyInto: numel incompatible")
  let n = dst.numel
  if n == 0: return
  for i, stride in dst.strides:
    if stride == 0 and dst.shape[i] > 1:
      raise newException(TensorError, "copyInto: destination diffusee")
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
      if off < 0 or dst.buf == nil or off >= dst.buf.len:
        raise newException(TensorError, "copyInto: ecriture hors buffer")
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
  if extra < 0:
    raise newException(TensorError, "broadcastTo: rang cible trop petit")
  for i in 0..<t.shape.len:
    if not (t.shape[i] == shape[i + extra] or t.shape[i] == 1):
      raise newException(TensorError, "broadcastTo: dimensions incompatibles")
  var st = newSeq[int](shape.len)
  for i in 0..<extra: st[i] = 0
  for i in 0..<t.shape.len:
    st[extra + i] = if t.shape[i] == 1: 0 else: t.strides[i]
  validateGeometry(t.buf, shape, st, t.offset)
  result = Tensor(buf: t.buf, shape: @shape, strides: st, offset: t.offset)
  maybeTrackView(result, t, ViewMeta(kind: voBroadcast))
