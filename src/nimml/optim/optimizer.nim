## Optimiseurs : SGD(+momentum), RMSProp, Adam, AdamW.
## L'état momentané est indexé par l'identité (`pointer`) du tenseur paramètre :
## remplacer un paramètre sans `resetState` laisse une entrée orpheline.
import std/[tables, math]
import ../core/[alloc, tensor]
import ../ops/[simd, elementwise, reduce]

type
  OptKind* = enum
    oSGD, oRMSProp, oAdam, oAdamW

  Optimizer* = ref object
    kind*: OptKind
    lr*: Scalar
    momentum*: Scalar
    beta1*, beta2*: Scalar
    eps*: Scalar
    wd*: Scalar
    t*: int
    stateM*: Table[pointer, Tensor]
    stateV*: Table[pointer, Tensor]

proc sgd*(lr = 1e-2'f32, momentum = 0.0'f32, wd = 0.0'f32): Optimizer =
  Optimizer(kind: oSGD, lr: lr, momentum: momentum, wd: wd,
            stateM: initTable[pointer, Tensor](), stateV: initTable[pointer, Tensor]())

proc rmsprop*(lr = 1e-3'f32, beta2 = 0.99'f32, eps = 1e-8'f32,
              wd = 0.0'f32): Optimizer =
  Optimizer(kind: oRMSProp, lr: lr, beta2: beta2, eps: eps, wd: wd,
            stateM: initTable[pointer, Tensor](), stateV: initTable[pointer, Tensor]())

proc adam*(lr = 1e-3'f32, beta1 = 0.9'f32, beta2 = 0.999'f32,
           eps = 1e-8'f32, wd = 0.0'f32): Optimizer =
  Optimizer(kind: oAdam, lr: lr, beta1: beta1, beta2: beta2, eps: eps, wd: wd,
            stateM: initTable[pointer, Tensor](), stateV: initTable[pointer, Tensor]())

proc adamw*(lr = 1e-3'f32, beta1 = 0.9'f32, beta2 = 0.999'f32,
            eps = 1e-8'f32, wd = 1e-2'f32): Optimizer =
  Optimizer(kind: oAdamW, lr: lr, beta1: beta1, beta2: beta2, eps: eps, wd: wd,
            stateM: initTable[pointer, Tensor](), stateV: initTable[pointer, Tensor]())

proc resetState*(o: Optimizer) =
  o.stateM.clear(); o.stateV.clear(); o.t = 0

proc step*(o: Optimizer, params, grads: openArray[Tensor]) =
  doAssert params.len == grads.len, "step: params/grads de tailles différentes"
  inc o.t
  let bc1 = Scalar(1.0 - pow(float64(o.beta1), float64(o.t)))
  let bc2 = Scalar(1.0 - pow(float64(o.beta2), float64(o.t)))

  for k in 0..<params.len:
    let p = params[k]
    let g = grads[k]
    if p == nil or g == nil: continue
    if p.shape != g.shape or not p.isContiguous or not g.isContiguous:
      raise newException(ValueError, "step: param/grad de tailles différentes")
    let n = p.numel
    if n == 0: continue
    case o.kind
    of oSGD:
      if o.momentum == 0.0'f32:
        if o.wd != 0.0'f32:
          scaleInPlace(p, Scalar(1.0 - float64(o.lr) * float64(o.wd)))
        axpy(p, g, -o.lr)
      else:
        let key = cast[pointer](p)
        if not o.stateM.hasKey(key): o.stateM[key] = zeros(p.shape)
        sgdMomPS(p.basePtr, g.basePtr, o.stateM[key].basePtr, n,
                 o.lr, o.momentum, o.wd)
    of oRMSProp:
      let key = cast[pointer](p)
      if not o.stateV.hasKey(key): o.stateV[key] = zeros(p.shape)
      rmspropPS(p.basePtr, g.basePtr, o.stateV[key].basePtr, n,
                o.lr, o.beta2, o.eps, o.wd)
    of oAdam, oAdamW:
      let key = cast[pointer](p)
      if not o.stateM.hasKey(key):
        o.stateM[key] = zeros(p.shape)
        o.stateV[key] = zeros(p.shape)
      adamPS(p.basePtr, g.basePtr, o.stateM[key].basePtr, o.stateV[key].basePtr,
             n, o.lr, o.beta1, o.beta2, o.eps, bc1, bc2, o.wd,
             o.kind == oAdamW)

proc gradNorm*(params, grads: openArray[Tensor]): Scalar =
  var total: float64 = 0
  for k in 0..<params.len:
    if grads[k] == nil: continue
    total += float64(dot(grads[k], grads[k]))
  Scalar(sqrt(total))

proc clipGradNorm*(params, grads: openArray[Tensor], maxNorm: Scalar): Scalar =
  result = gradNorm(params, grads)
  if result > maxNorm:
    let s = maxNorm / (result + 1e-6'f32)
    for g in grads:
      if g != nil: g.scaleInPlace(g, s)

proc clipGradValue*(grads: openArray[Tensor], lo, hi: Scalar) =
  for g in grads:
    if g == nil: continue
    let p = g.basePtr
    for i in 0..<g.numel:
      if p[i] < lo: p[i] = lo
      elif p[i] > hi: p[i] = hi
