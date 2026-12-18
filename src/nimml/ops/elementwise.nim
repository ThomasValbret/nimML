## Opérateurs élément-par-élément — Into/InPlace + versions tracées avec broadcast.
import ../core/[alloc, tensor, autograd, broadcast]
import ../parallel/pool
import ./simd

proc addInto*(d, a, b: Tensor) =
  if d.shape != a.shape or a.shape != b.shape:
    raise newException(ValueError, "formes incompatibles")
  if not (d.isContiguous and a.isContiguous and b.isContiguous):
    raise newException(ValueError, "kernel Into: tenseurs contigus requis")
  if (sameBuffer(d, a) and d.offset != a.offset) or (sameBuffer(d, b) and d.offset != b.offset):
    raise newException(ValueError, "recouvrement partiel interdit")
  let n = a.numel
  let pa = a.basePtr; let pb = b.basePtr; let pd = d.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    addPS(offsetPtr(pd, t0), offsetPtr(pa, t0), offsetPtr(pb, t0), t1 - t0))

proc subInto*(d, a, b: Tensor) =
  if d.shape != a.shape or a.shape != b.shape:
    raise newException(ValueError, "formes incompatibles")
  if not (d.isContiguous and a.isContiguous and b.isContiguous):
    raise newException(ValueError, "kernel Into: tenseurs contigus requis")
  if (sameBuffer(d, a) and d.offset != a.offset) or (sameBuffer(d, b) and d.offset != b.offset):
    raise newException(ValueError, "recouvrement partiel interdit")
  let n = a.numel
  let pa = a.basePtr; let pb = b.basePtr; let pd = d.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    subPS(offsetPtr(pd, t0), offsetPtr(pa, t0), offsetPtr(pb, t0), t1 - t0))

proc mulInto*(d, a, b: Tensor) =
  if d.shape != a.shape or a.shape != b.shape:
    raise newException(ValueError, "formes incompatibles")
  if not (d.isContiguous and a.isContiguous and b.isContiguous):
    raise newException(ValueError, "kernel Into: tenseurs contigus requis")
  if (sameBuffer(d, a) and d.offset != a.offset) or (sameBuffer(d, b) and d.offset != b.offset):
    raise newException(ValueError, "recouvrement partiel interdit")
  let n = a.numel
  let pa = a.basePtr; let pb = b.basePtr; let pd = d.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    mulPS(offsetPtr(pd, t0), offsetPtr(pa, t0), offsetPtr(pb, t0), t1 - t0))

proc scaleInto*(d, a: Tensor, s: Scalar) =
  ## d = a * s
  if d.shape != a.shape or not (d.isContiguous and a.isContiguous):
    raise newException(ValueError, "scaleInto: formes identiques et contiguites requises")
  if sameBuffer(d, a) and d.offset != a.offset:
    raise newException(ValueError, "recouvrement partiel")
  let n = a.numel
  let pa = a.basePtr; let pd = d.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    scalePS(offsetPtr(pd, t0), offsetPtr(pa, t0), s, t1 - t0))

proc scaleInPlace*(d, a: Tensor, s: Scalar) {.inline.} = scaleInto(d, a, s)
proc scaleInPlace*(d: Tensor, s: Scalar) {.inline.} = scaleInto(d, d, s)

# Compat T1–T3 name
proc scale*(d, a: Tensor, s: Scalar) {.inline.} = scaleInto(d, a, s)

proc axpy*(y, x: Tensor, a: Scalar) =
  if y.shape != x.shape or not (y.isContiguous and x.isContiguous):
    raise newException(ValueError, "axpy: formes identiques et contiguites requises")
  if sameBuffer(y, x) and y.offset != x.offset:
    raise newException(ValueError, "recouvrement partiel")
  let n = y.numel
  let py = y.basePtr; let px = x.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    axpyPS(offsetPtr(py, t0), offsetPtr(px, t0), a, t1 - t0))

proc expInPlace*(x: Tensor) =
  if not x.isContiguous: raise newException(ValueError, "kernel InPlace: tenseur contigu requis")
  let n = x.numel; let p = x.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    expPS(offsetPtr(p, t0), offsetPtr(p, t0), t1 - t0))

proc logInPlace*(x: Tensor) =
  if not x.isContiguous: raise newException(ValueError, "kernel InPlace: tenseur contigu requis")
  let n = x.numel; let p = x.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    logPS(offsetPtr(p, t0), offsetPtr(p, t0), t1 - t0))

proc sigmoidInPlace*(x: Tensor) =
  if not x.isContiguous: raise newException(ValueError, "kernel InPlace: tenseur contigu requis")
  let n = x.numel; let p = x.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    sigmoidPS(offsetPtr(p, t0), offsetPtr(p, t0), t1 - t0))

proc tanhInPlace*(x: Tensor) =
  if not x.isContiguous: raise newException(ValueError, "kernel InPlace: tenseur contigu requis")
  let n = x.numel; let p = x.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    tanhPS(offsetPtr(p, t0), offsetPtr(p, t0), t1 - t0))

proc reluInPlace*(x: Tensor) =
  if not x.isContiguous: raise newException(ValueError, "kernel InPlace: tenseur contigu requis")
  let n = x.numel; let p = x.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    reluPS(offsetPtr(p, t0), offsetPtr(p, t0), t1 - t0))

# ---------- traced + broadcast ----------
proc add*(a, b: Tensor): Tensor =
  let outShape = broadcastShapes(a.shape, b.shape)
  let aa = broadcasted(a, outShape)
  let bb = broadcasted(b, outShape)
  result = empty(outShape)
  result.addInto(aa, bb)
  if isGradEnabled() and (a.requiresGrad or b.requiresGrad):
    let pa = a; let pb = b
    makeParallelOp(result, @[a, b], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      if pa.requiresGrad: emit(pa, unbroadcast(g, pa.shape))
      if pb.requiresGrad: emit(pb, unbroadcast(g, pb.shape)))

proc sub*(a, b: Tensor): Tensor =
  let outShape = broadcastShapes(a.shape, b.shape)
  let aa = broadcasted(a, outShape)
  let bb = broadcasted(b, outShape)
  result = empty(outShape)
  result.subInto(aa, bb)
  if isGradEnabled() and (a.requiresGrad or b.requiresGrad):
    let pa = a; let pb = b
    makeParallelOp(result, @[a, b], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      if pa.requiresGrad: emit(pa, unbroadcast(g, pa.shape))
      if pb.requiresGrad:
        var neg = empty(g.shape)
        neg.scaleInto(g, -1.0)
        emit(pb, unbroadcast(neg, pb.shape)))

proc mul*(a, b: Tensor): Tensor =
  let outShape = broadcastShapes(a.shape, b.shape)
  let aa = broadcasted(a, outShape)
  let bb = broadcasted(b, outShape)
  result = empty(outShape)
  result.mulInto(aa, bb)
  if isGradEnabled() and (a.requiresGrad or b.requiresGrad):
    let pa = a; let pb = b; let osh = outShape
    makeParallelOp(result, @[a, b], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      if pa.requiresGrad:
        var ga = empty(osh); ga.mulInto(g, bb); emit(pa, unbroadcast(ga, pa.shape))
      if pb.requiresGrad:
        var gb = empty(osh); gb.mulInto(g, aa); emit(pb, unbroadcast(gb, pb.shape)))

proc scale*(a: Tensor, s: Scalar): Tensor =
  result = empty(a.shape)
  result.scaleInto(a, s)
  if isGradEnabled() and a.requiresGrad:
    let pa = a; let ss = s
    makeParallelOp(result, @[a], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var dx = empty(g.shape)
      dx.scaleInto(g, ss)
      emit(pa, dx))

proc `+`*(a, b: Tensor): Tensor {.inline.} = add(a, b)
proc `-`*(a, b: Tensor): Tensor {.inline.} = sub(a, b)
proc `*`*(a, b: Tensor): Tensor {.inline.} = mul(a, b)
proc `*`*(a: Tensor, s: Scalar): Tensor {.inline.} = scale(a, s)
proc `+`*(a: Tensor, s: Scalar): Tensor =
  result = empty(a.shape)
  let n = a.numel
  let pa = a.basePtr; let pd = result.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    for i in t0..<t1: pd[i] = pa[i] + s)
  if isGradEnabled() and a.requiresGrad:
    let pa2 = a
    makeParallelOp(result, @[a], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      emit(pa2, g))
