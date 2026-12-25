## `TensorOf[T]` générique ; `Tensor` = alias Float32 (API publique inchangée).
## Remplissage aléatoire via `data/rng` (PCG32 thread-local), pas `std/random`.
## Validation géométrique aux frontières publiques ; pas dans les boucles chaudes.
import std/math
import ./[alloc, dtype]

type
  TensorError* = object of ValueError
  BackwardCommit* = proc() {.gcsafe, closure.}
  BackwardFootprint*[T] = object
    safe*: bool
    reads*, writes*: seq[TensorOf[T]]
    owner*: pointer ## exclusive mutable compute state (nil for pure ops)
    work*: float64
  CrossParentLink = ref object of RootObj
  TensorOf*[T] = ref object
    ## Champs non exportés : accès lecture via getters ; écriture Autograd
    ## via `attachOp` / setters ; géométrie brute via `tensor_unsafe`.
    storage: Storage[T]
    shape: seq[int]
    strides: seq[int]
    offset: int
    device: Device
    # ---- autograd (nil/false when not tracing; FP32/FP64) ----
    requiresGrad: bool
    grad: TensorOf[T]
    parents: seq[TensorOf[T]]
    backwardFn: proc(g: TensorOf[T]) {.gcsafe, closure.}
    prepareFn: proc(g: TensorOf[T]): BackwardCommit {.gcsafe, closure.}
    footprintFn: proc(): BackwardFootprint[T] {.gcsafe, closure.}
    when T is float32 or T is float64:
      crossLink: CrossParentLink

  TypedCrossParent[T] = ref object of CrossParentLink
    value: TensorOf[T]

  Tensor* = TensorOf[float32]
  TensorF32* = TensorOf[float32]
  TensorF64* = TensorOf[float64]
  TensorF16* = TensorOf[Float16]
  TensorBF16* = TensorOf[BFloat16]
  TensorI32* = TensorOf[int32]
  TensorI64* = TensorOf[int64]
  TensorBool* = TensorOf[bool]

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
  TrackView64Fn* = proc(view, parent: TensorF64; meta: ViewMeta) {.gcsafe.}

## Enregistré par `autograd` au chargement du module (évite le cycle d'import).
var trackViewImpl*: TrackViewFn
var trackView64Impl*: TrackView64Fn

# ---- Accesseurs publics (lecture) / setters Autograd ----

proc shape*[T](t: TensorOf[T]): lent seq[int] {.inline.} = t.shape
proc strides*[T](t: TensorOf[T]): lent seq[int] {.inline.} = t.strides
proc offset*[T](t: TensorOf[T]): int {.inline.} = t.offset
proc device*[T](t: TensorOf[T]): Device {.inline.} = t.device
proc layout*[T](t: TensorOf[T]): TensorLayout {.inline.} =
  layoutOf(t.shape, t.strides, t.offset)
proc requiresGrad*[T](t: TensorOf[T]): bool {.inline.} = t.requiresGrad
proc `requiresGrad=`*[T](t: TensorOf[T]; v: bool) {.inline.} =
  when T is float32 or T is float64:
    t.requiresGrad = v
  else:
    if v:
      raise newException(TensorError, "requiresGrad: Autograd is supported only for Float32/Float64")
    t.requiresGrad = false
proc grad*[T](t: TensorOf[T]): TensorOf[T] {.inline.} = t.grad
proc `grad=`*[T](t: TensorOf[T]; g: TensorOf[T]) {.inline.} = t.grad = g
proc parents*[T](t: TensorOf[T]): lent seq[TensorOf[T]] {.inline.} = t.parents
proc backwardFn*[T](t: TensorOf[T]): proc(g: TensorOf[T]) {.gcsafe, closure.} {.inline.} =
  t.backwardFn

proc attachOp*[T](d: TensorOf[T]; parents: seq[TensorOf[T]];
              bwd: proc(g: TensorOf[T]) {.gcsafe, closure.}) {.inline.} =
  ## Typed same-precision edge. Reduced storage remains untracked.
  when not (T is float32 or T is float64):
    {.error: "attachOp supports FP32/FP64 only".}
  d.crossLink = nil
  d.parents = parents
  d.backwardFn = bwd
  d.prepareFn = nil
  d.footprintFn = nil
  d.requiresGrad = true

proc attachCastOp*[T,U](d: TensorOf[T]; parent: TensorOf[U];
    bwd: proc(g: TensorOf[T]) {.gcsafe, closure.}) =
  ## A strong, type-checked cross-precision parent, never an erased raw pointer.
  when not ((T is float32 and U is float64) or (T is float64 and U is float32)):
    {.error: "attachCastOp requires distinct FP32/FP64 types".}
  if d == nil or parent == nil or bwd == nil:
    raise newException(TensorError,"invalid cast edge")
  attachOp(d,newSeq[TensorOf[T]](),bwd)
  d.crossLink = TypedCrossParent[U](value:parent)

proc crossParent*(t: Tensor): TensorF64 {.inline.} =
  if t.crossLink != nil: TypedCrossParent[float64](t.crossLink).value
  else: nil

proc crossParent*(t: TensorF64): Tensor {.inline.} =
  if t.crossLink != nil: TypedCrossParent[float32](t.crossLink).value
  else: nil

proc prepareBackwardFn*(t: Tensor): proc(g: Tensor): BackwardCommit {.gcsafe, closure.} {.inline.} =
  t.prepareFn

proc backwardFootprint*(t: Tensor): BackwardFootprint[Scalar] {.inline.} =
  if t.footprintFn != nil: t.footprintFn() else: BackwardFootprint[Scalar]()

proc attachPreparedOp*(d: Tensor; parents: seq[Tensor];
                       bwd: proc(g: Tensor) {.gcsafe, closure.};
                       prepare: proc(g: Tensor): BackwardCommit {.gcsafe, closure.};
                       footprint: proc(): BackwardFootprint[Scalar] {.gcsafe, closure.}) =
  ## The prepare callback must not write any durable gradient. It may return
  ## a commit callback for the caller to execute in original reverse DFS order.
  attachOp(d, parents, bwd)
  d.prepareFn = prepare
  d.footprintFn = footprint

proc sameBuffer*[T](a, b: TensorOf[T]): bool {.inline.} =
  a != nil and b != nil and a.storage != nil and a.storage == b.storage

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

proc numel*[T](t: TensorOf[T]): int =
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
    if last == 0: continue
    let stride = strides[i]
    if stride > 0:
      if last > high(int) div stride:
        raise newException(TensorError, "view span overflow")
      let delta = last * stride
      if maxI > high(int) - delta:
        raise newException(TensorError, "view span overflow")
      maxI += delta
    elif stride < 0:
      if stride < low(int) div last:
        raise newException(TensorError, "view span overflow")
      let delta = last * stride
      if minI < low(int) - delta:
        raise newException(TensorError, "view span overflow")
      minI += delta
  (minI, maxI)

proc validateGeometry*[T](buf: Storage[T]; shape, strides: openArray[int]; offset: int) =
  ## Invariants de vue : rangs, offset, span ⊆ storage.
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

proc checkTensor*[T](t: TensorOf[T]) =
  ## Valide la géométrie d'un tenseur existant (frontière / debug).
  if t == nil:
    raise newException(TensorError, "tenseur nil")
  validateGeometry(t.storage, t.shape, t.strides, t.offset)
  if t.grad != nil and t.grad.shape != t.shape:
    raise newException(TensorError, "grad.shape != tensor.shape")

proc isContiguous*[T](t: TensorOf[T]): bool =
  if t.shape.len == 0 or t.numel == 0: return true
  var expected = 1
  for i in countdown(t.shape.len - 1, 0):
    if t.shape[i] == 0: return true
    if t.strides[i] != expected: return false
    if expected > high(int) div t.shape[i]: return false
    expected *= t.shape[i]
  true

proc basePtr*[T](t: TensorOf[T]): ptr UncheckedArray[T] {.inline.} =
  ## Pointeur sur `t[0]` (offset inclus).
  if t.storage == nil or t.storage.data == nil: return nil
  if t.offset == 0: t.storage.data
  else: cast[ptr UncheckedArray[T]](
          cast[uint](t.storage.data) + uint(t.offset * sizeof(T)))

proc offsetPtr*[T](p: ptr UncheckedArray[T], i: int): ptr UncheckedArray[T] {.inline.} =
  cast[ptr UncheckedArray[T]](cast[uint](p) + uint(i * sizeof(T)))

proc unsafeBuf*(t: Tensor): Buffer {.inline.} = t.storage
proc unsafeStorage*[T](t: TensorOf[T]): Storage[T] {.inline.} = t.storage
proc unsafeData*[T](t: TensorOf[T]): ptr UncheckedArray[T] {.inline.} =
  if t.storage.isNil: nil else: t.storage.data
proc unsafeOffset*[T](t: TensorOf[T]): int {.inline.} = t.offset
proc unsafeStrides*[T](t: TensorOf[T]): seq[int] {.inline.} = t.strides
proc unsafeShape*[T](t: TensorOf[T]): seq[int] {.inline.} = t.shape
proc unsafeBasePtr*[T](t: TensorOf[T]): ptr UncheckedArray[T] {.inline.} = t.basePtr

proc newTensorOf*[T](shape: openArray[int], alignment: int = DefaultAlign,
                     zeroed: bool = true; device = defaultCpu): TensorOf[T] =
  let strides = computeStrides(shape)
  result = TensorOf[T](storage: newStorage[T](numel(shape), alignment, zeroed),
                       shape: @shape, strides: strides, offset: 0, device: device)
  validateGeometry(result.storage, result.shape, result.strides, result.offset)

proc newTensor*(shape: openArray[int], alignment: int = DefaultAlign,
               zeroed: bool = true): Tensor =
  newTensorOf[float32](shape, alignment, zeroed)

proc zerosOf*[T](shape: openArray[int]): TensorOf[T] =
  newTensorOf[T](shape, zeroed = true)
proc emptyOf*[T](shape: openArray[int]): TensorOf[T] =
  newTensorOf[T](shape, zeroed = false)
proc onesOf*[T](shape: openArray[int]): TensorOf[T] =
  result = emptyOf[T](shape)
  if result.numel == 0: return
  let p = result.basePtr
  let n = result.numel
  for i in 0..<n:
    when T is Float16: p[i] = toFloat16(1.0'f32)
    elif T is BFloat16: p[i] = toBFloat16(1.0'f32)
    else: p[i] = T(1)

proc zeros*(shape: openArray[int]): Tensor = zerosOf[float32](shape)
proc empty*(shape: openArray[int]): Tensor = emptyOf[float32](shape)
proc zerosLike*[T](t: TensorOf[T]): TensorOf[T] = zerosOf[T](t.shape)

proc fill*[T](t: TensorOf[T], v: T) =
  if t.numel == 0: return
  for i, s in t.strides:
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
      t.storage.data[off] = v
      var k = t.shape.len - 1
      while k >= 0:
        inc idx[k]
        if idx[k] < t.shape[k]: break
        idx[k] = 0; dec k
      if k < 0: break

proc fill*(t: Tensor, v: Scalar) {.inline.} =
  ## Surcharge F32 : littéraux float64 convertis en Scalar.
  fill[float32](t, v)

proc ones*(shape: openArray[int]): Tensor =
  onesOf[float32](shape)

proc fullOf*[T](shape: openArray[int], v: T): TensorOf[T] =
  result = emptyOf[T](shape)
  result.fill(v)

proc full*(shape: openArray[int], v: Scalar): Tensor =
  ## API F32 inchangée : accepte aussi les littéraux float64 (conversion).
  fullOf[float32](shape, v)

proc eye*(n: int): Tensor =
  result = zeros([n, n])
  for i in 0..<n: result.storage.data[i * n + i] = 1.0

proc arange*(n: int): Tensor =
  result = newTensor([n])
  for i in 0..<n: result.storage.data[i] = Scalar(i)

proc `[]`*[T](t: TensorOf[T], idx: varargs[int]): T =
  if idx.len != t.shape.len:
    raise newException(TensorError, "rang invalide")
  var off = t.offset
  for i in 0..<idx.len:
    if idx[i] < 0 or idx[i] >= t.shape[i]:
      raise newException(IndexDefect, "indice invalide")
    off += idx[i] * t.strides[i]
  if t.storage == nil or t.storage.data == nil or off < 0 or off >= t.storage.len:
    raise newException(TensorError, "lecture hors buffer")
  t.storage.data[off]

proc `[]=`*[T](t: TensorOf[T], idx: varargs[int], v: T) =
  if idx.len != t.shape.len: raise newException(TensorError, "rang invalide")
  var off = t.offset
  for i in 0..<idx.len:
    if idx[i] < 0 or idx[i] >= t.shape[i]:
      raise newException(IndexDefect, "indice invalide")
    if t.strides[i] == 0 and t.shape[i] > 1:
      raise newException(TensorError, "vue diffusee en lecture seule")
    off += idx[i] * t.strides[i]
  if t.storage == nil or t.storage.data == nil or off < 0 or off >= t.storage.len:
    raise newException(TensorError, "ecriture hors buffer")
  t.storage.data[off] = v

proc maybeTrackView[T](view, parent: TensorOf[T]; meta: ViewMeta) {.inline, gcsafe.} =
  ## `trackViewImpl` est un global enregistré par autograd ; cast gcsafe
  ## volontaire (même modèle que les closures `makeOp` existantes).
  if parent == nil or not parent.requiresGrad: return
  {.cast(gcsafe).}:
    when T is float32:
      let fn = trackViewImpl
      if fn != nil: fn(view, parent, meta)
    elif T is float64:
      let fn = trackView64Impl
      if fn != nil: fn(view, parent, meta)

# ---------------------------------------------------------------------------
# Vues géométriques sans Autograd (contrat expert : géométrie déjà valide)
# ---------------------------------------------------------------------------

proc unsafeReshape*[T](t: TensorOf[T], shape: openArray[int]): TensorOf[T] =
  ## Vue reshape sans validation ni Autograd.
  TensorOf[T](storage: t.storage, shape: @shape, strides: computeStrides(shape),
              offset: t.offset, device: t.device)

proc unsafeTranspose*[T](t: TensorOf[T]): TensorOf[T] =
  ## Vue transpose 2D sans validation ni Autograd.
  TensorOf[T](storage: t.storage, shape: @[t.shape[1], t.shape[0]],
              strides: @[t.strides[1], t.strides[0]], offset: t.offset,
              device: t.device)

proc unsafeSlice*[T](t: TensorOf[T], dim, a, b: int): TensorOf[T] =
  ## Vue slice sans validation ni Autograd.
  var sh = t.shape
  sh[dim] = b - a
  TensorOf[T](storage: t.storage, shape: sh, strides: t.strides,
              offset: t.offset + a * t.strides[dim], device: t.device)

proc unsafeBroadcastTo*[T](t: TensorOf[T], shape: openArray[int]): TensorOf[T] =
  ## Vue broadcast sans validation ni Autograd.
  let extra = shape.len - t.shape.len
  var st = newSeq[int](shape.len)
  for i in 0..<extra: st[i] = 0
  for i in 0..<t.shape.len:
    st[extra + i] = if t.shape[i] == 1: 0 else: t.strides[i]
  TensorOf[T](storage: t.storage, shape: @shape, strides: st, offset: t.offset,
              device: t.device)

proc unsafeTensorOf*[T](storage: Storage[T]; shape, strides: openArray[int];
                        offset: int; device = defaultCpu): TensorOf[T] =
  ## Construction brute sans validation (API experte).
  TensorOf[T](storage: storage, shape: @shape, strides: @strides, offset: offset,
              device: device)

proc unsafeTensor*(buf: Buffer; shape, strides: openArray[int]; offset: int): Tensor =
  ## Construction brute F32 sans validation (API experte).
  unsafeTensorOf[float32](buf, shape, strides, offset)

# ---------------------------------------------------------------------------
# API publique : validation + Autograd via hook (F32/F64 tracked)
# ---------------------------------------------------------------------------

proc reshape*[T](t: TensorOf[T], shape: openArray[int]): TensorOf[T] =
  if not t.isContiguous:
    raise newException(TensorError, "reshape: tenseur non contigu")
  if numel(shape) != t.numel:
    raise newException(TensorError, "reshape: numel incompatible")
  let strides = computeStrides(shape)
  validateGeometry(t.storage, shape, strides, t.offset)
  result = TensorOf[T](storage: t.storage, shape: @shape, strides: strides,
                       offset: t.offset, device: t.device)
  when T is float32 or T is float64:
    maybeTrackView(result, t, ViewMeta(kind: voReshape))

proc transpose*[T](t: TensorOf[T]): TensorOf[T] =
  if t.shape.len != 2:
    raise newException(TensorError, "transpose: rang != 2")
  let sh = [t.shape[1], t.shape[0]]
  let st = [t.strides[1], t.strides[0]]
  validateGeometry(t.storage, sh, st, t.offset)
  result = TensorOf[T](storage: t.storage, shape: @sh, strides: @st,
                       offset: t.offset, device: t.device)
  when T is float32 or T is float64:
    maybeTrackView(result, t, ViewMeta(kind: voTranspose))

proc slice*[T](t: TensorOf[T], dim, a, b: int): TensorOf[T] =
  if dim < 0 or dim >= t.shape.len:
    raise newException(TensorError, "slice: dimension invalide")
  if a < 0 or b > t.shape[dim] or a >= b:
    raise newException(TensorError, "slice: bornes invalides")
  var sh = t.shape
  sh[dim] = b - a
  let off = t.offset + a * t.strides[dim]
  validateGeometry(t.storage, sh, t.strides, off)
  result = TensorOf[T](storage: t.storage, shape: sh, strides: t.strides,
                       offset: off, device: t.device)
  when T is float32 or T is float64:
    maybeTrackView(result, t, ViewMeta(kind: voSlice, sliceDim: dim, sliceA: a, sliceB: b))

proc contiguous*[T](t: TensorOf[T]): TensorOf[T] =
  ## Matérialise une copie C-contiguë si nécessaire.
  if t.isContiguous: return t
  result = newTensorOf[T](t.shape)
  if t.numel == 0:
    when T is float32 or T is float64:
      maybeTrackView(result, t, ViewMeta(kind: voContiguous))
    return
  var idx = newSeq[int](t.shape.len)
  var lin = 0
  while true:
    var off = t.offset
    for d in 0..<t.shape.len: off += idx[d] * t.strides[d]
    if off < 0 or t.storage == nil or off >= t.storage.len:
      raise newException(TensorError, "contiguous: lecture hors buffer")
    result.storage.data[lin] = t.storage.data[off]; inc lin
    var k = t.shape.len - 1
    while k >= 0:
      inc idx[k]
      if idx[k] < t.shape[k]: break
      idx[k] = 0; dec k
    if k < 0: break
  when T is float32 or T is float64:
    maybeTrackView(result, t, ViewMeta(kind: voContiguous))

proc copyInto*[T](dst, src: TensorOf[T]) =
  ## Copie logique src -> dst. Les vues diffusées ne sont pas des sorties valides.
  if dst.numel != src.numel:
    raise newException(TensorError, "copyInto: numel incompatible")
  let n = dst.numel
  if n == 0: return
  for i, stride in dst.strides:
    if stride == 0 and dst.shape[i] > 1:
      raise newException(TensorError, "copyInto: destination diffusee")
  var s = src.contiguous
  if dst.storage == s.storage:
    var snapshot = emptyOf[T](src.shape)
    copyMem(snapshot.basePtr, s.basePtr, n * sizeof(T))
    s = snapshot
  if dst.isContiguous:
    copyMem(dst.basePtr, s.basePtr, n * sizeof(T))
  else:
    var idx = newSeq[int](dst.shape.len)
    var lin = 0
    while true:
      var off = dst.offset
      for d in 0..<dst.shape.len: off += idx[d] * dst.strides[d]
      if off < 0 or dst.storage == nil or off >= dst.storage.len:
        raise newException(TensorError, "copyInto: ecriture hors buffer")
      dst.storage.data[off] = s.storage.data[s.offset + lin]; inc lin
      var k = dst.shape.len - 1
      while k >= 0:
        inc idx[k]
        if idx[k] < dst.shape[k]: break
        idx[k] = 0; dec k
      if k < 0: break

proc broadcastTo*[T](t: TensorOf[T], shape: openArray[int]): TensorOf[T] =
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
  validateGeometry(t.storage, shape, st, t.offset)
  result = TensorOf[T](storage: t.storage, shape: @shape, strides: st,
                       offset: t.offset, device: t.device)
  when T is float32 or T is float64:
    maybeTrackView(result, t, ViewMeta(kind: voBroadcast))

type TensorReadCursor*[T] = object
  ## Internal read-only logical traversal. The retained tensor owns the data.
  ## Geometry must not be changed through unsafe APIs during traversal.
  view: TensorOf[T]
  remaining, position: int
  linear: bool
  inlineIndices: array[8,int]
  extraIndices: seq[int] # only used at ranks > 8, O(rank)

proc newTensorReadCursor*[T](t: TensorOf[T]): TensorReadCursor[T] =
  checkTensor(t)
  result.view = t
  result.remaining = t.numel
  result.position = t.offset
  result.linear = t.isContiguous
  if not result.linear and t.shape.len > result.inlineIndices.len:
    result.extraIndices = newSeq[int](t.shape.len)

proc nextTensorValue*[T](cursor: var TensorReadCursor[T]): T {.inline.} =
  if cursor.remaining <= 0:
    raise newException(TensorError, "read cursor exhausted")
  result = cursor.view.storage.data[cursor.position]
  dec cursor.remaining
  if cursor.remaining == 0: return
  if cursor.linear:
    inc cursor.position
    return
  let t = cursor.view
  # Each carry resets within the already validated reachable span; never
  # temporarily walk one element past a dimension (important for negative strides).
  for d in countdown(t.shape.len-1,0):
    template indexAt: untyped =
      (if t.shape.len <= cursor.inlineIndices.len:
        cursor.inlineIndices[d] else: cursor.extraIndices[d])
    let index = indexAt
    if index + 1 < t.shape[d]:
      if t.shape.len <= cursor.inlineIndices.len: cursor.inlineIndices[d] = index + 1
      else: cursor.extraIndices[d] = index + 1
      cursor.position += t.strides[d]
      break
    cursor.position -= index * t.strides[d]
    if t.shape.len <= cursor.inlineIndices.len: cursor.inlineIndices[d] = 0
    else: cursor.extraIndices[d] = 0

template convertElement(T,U: typedesc; value: untyped): untyped =
  when T is U: value
  elif (T is Float16 or T is BFloat16 or T is float32 or T is float64) and
       (U is Float16 or U is BFloat16 or U is float32 or U is float64):
    floatingCast(value,U)
  elif U is Float16 or U is BFloat16 or T is Float16 or T is BFloat16:
    {.error: "convert explicitly through float32 between integer and half".}
  else: U(value)

proc to*[T, U](t: TensorOf[T]; _: typedesc[U]): TensorOf[U] =
  ## Explicit raw cast (deliberately untracked; use castTracked for autograd). Contiguous fast path,
  ## logical view traversal otherwise; no full-size source materialization.
  ## Existing integer conversion rules retained.
  checkTensor(t)
  result = emptyOf[U](t.shape)
  let n = t.numel
  if n == 0: return
  let pd = result.basePtr
  if t.isContiguous:
    let ps = t.basePtr
    when T is U:
      copyMem(pd,ps,n*sizeof(T))
    else:
      for i in 0..<n: pd[i] = convertElement(T,U,ps[i])
  else:
    var cursor = newTensorReadCursor(t)
    for i in 0..<n:
      pd[i] = convertElement(T,U,nextTensorValue(cursor))
