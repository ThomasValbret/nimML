import ../../core/[tensor, float16]
import ../../ops/[gemm,linalg,simd,mixed_matmul]
import ../layer

type
  DensePrecision* = enum
    dpFloat32, dpFloat16, dpBFloat16

  DenseCtx* = ref object of LayerCtx
    cacheX*: Tensor
    precision: DensePrecision
    x16, w16: TensorF16
    xb16, wb16: TensorBF16

  DenseLayer* = ref object of Layer
    W*, b*: Tensor
    pW*, pB*: Parameter
    precision: DensePrecision

# ============================================================ Dense
proc dense*(inF, outF: int, name = ""): DenseLayer =
  result = DenseLayer(name: name, training: true)
  result.pW = makeParameter([inF, outF], "he")
  result.pB = makeParameterZeros([outF])
  result.W = result.pW.value
  result.b = result.pB.value
  installParameterSlots(result, [result.pW, result.pB])
  # Provisional unique keys; `assignModelStableKeys` rewrites to architecture paths.
  let prefix = "anon." & $uint64(result.pW.id)
  setStableKey(result.pW, paramStableKey(prefix, "W"))
  setStableKey(result.pB, paramStableKey(prefix, "b"))

proc densePrecision*(l: DenseLayer): DensePrecision = l.precision

proc denseMixed*(inF, outF: int; precision = dpBFloat16; name = ""): DenseLayer =
  ## Compact per-forward operands; canonical master weights and gradients stay FP32.
  if inF <= 0 or outF <= 0:
    raise newException(ValueError, "denseMixed: invalid dimensions")
  result = dense(inF,outF,name)
  result.precision = precision

proc tieDenseWeight*(target,source: DenseLayer) =
  ## Explicit shared Parameter; call before configure or creating forward graphs.
  if target==nil or source==nil or target.pW==nil or source.pW==nil or
      target.pB==nil or target.W.shape!=source.W.shape or
      target.autogradBound or source.autogradBound:
    raise newException(ValueError,"incompatible or bound Dense weight tie")
  target.pW=source.pW
  target.W=source.pW.value
  installParameterSlots(target,[target.pW,target.pB])

proc forwardDenseCtx(l: DenseLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  if l.precision != dpFloat32:
    checkTensor(x)
    checkTensor(l.W)
    checkTensor(l.b)
    if x.shape.len != 2 or l.W.shape.len != 2 or
        x.shape[1] != l.W.shape[0] or l.b.shape != @[l.W.shape[1]]:
      raise newException(ValueError, "denseMixed: incompatible input/weight/bias")
    let ctx = DenseCtx(precision: l.precision)
    var y: Tensor
    case l.precision
    of dpFloat16:
      ctx.x16 = x.to(Float16)
      ctx.w16 = l.W.to(Float16)
      y = matmulReduced(ctx.x16,ctx.w16)
    of dpBFloat16:
      ctx.xb16 = x.to(BFloat16)
      ctx.wb16 = l.W.to(BFloat16)
      y = matmulReduced(ctx.xb16,ctx.wb16)
    of dpFloat32: discard
    if y.numel > 0: addBiasRows(y,l.b)
    return (y,LayerCtx(ctx))
  let ctx = DenseCtx(cacheX: x)
  # y = xW + b  (manuel : pas de graphe autograd sur params)
  var y = empty([x.shape[0], l.W.shape[1]])
  matmul(y, x, l.W)
  addBiasRows(y, l.b)
  (y, LayerCtx(ctx))

proc backwardDenseCtx(l: DenseLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  if ctx == nil or not (ctx of DenseCtx):
    raise newException(ValueError,"Dense: missing forward context")
  let c = DenseCtx(ctx)
  if c.precision != dpFloat32:
    checkTensor(gy)
    let batch = if c.precision == dpFloat16: c.x16.shape[0] else: c.xb16.shape[0]
    let width = if c.precision == dpFloat16: c.w16.shape[1] else: c.wb16.shape[1]
    if gy.shape != @[batch,width]:
      raise newException(ValueError,"denseMixed: invalid output gradient")
    var dw: Tensor
    var dx: Tensor
    case c.precision
    of dpFloat16:
      if l.pW.trainable: dw = matmulReduced(c.x16.transpose,gy)
      dx = matmulReduced(gy,c.w16.transpose)
    of dpBFloat16:
      if l.pW.trainable: dw = matmulReduced(c.xb16.transpose,gy)
      dx = matmulReduced(gy,c.wb16.transpose)
    of dpFloat32: discard
    if dw != nil:
      let dst = l.grads[0].basePtr
      let src = dw.basePtr
      for i in 0..<dw.numel: dst[i] += src[i]
    if l.pB.trainable and gy.numel > 0:
      let gc = gy.contiguous
      addBiasRowsGradPS(l.grads[1].basePtr,gc.basePtr,batch,width)
    return dx
  let x = c.cacheX
  checkTensor(gy)
  if gy.shape != @[x.shape[0], l.W.shape[1]]:
    raise newException(ValueError,"Dense: invalid output gradient")
  # Bias reduction needs logical contiguous rows as well as GEMM.
  let gc = gy.contiguous
  if l.pW.trainable: matmulAccumAT(l.grads[0], x, gc)
  if l.pB.trainable and gc.numel > 0:
    addBiasRowsGradPS(l.grads[1].basePtr, gc.basePtr, gc.shape[0], gc.shape[1])
  # gemm initializes the output; do not zero the allocation a second time.
  var gx = empty([x.shape[0], l.W.shape[0]])
  matmulBA(gx, gc, l.W)
  gx

method parallelGraphSafe*(l: DenseLayer):bool =
  l.params.len==2 and l.W==l.params[0] and l.b==l.params[1]

method parallelAutogradSafe*(l: DenseLayer): bool =
  l.parallelGraphSafe() and l.params.len==2 and l.grads.len==2 and
    l.params[0]!=nil and l.params[1]!=nil and l.grads[0]!=nil and l.grads[1]!=nil

method forwardCtx*(l: DenseLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardDenseCtx(l, x)

method backwardCtx*(l: DenseLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardDenseCtx(l, ctx, gy)

method forward*(l: DenseLayer, x: Tensor): Tensor =
  discard takeRunCtx(l)
  let pair = forwardDenseCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: DenseLayer, gy: Tensor): Tensor =
  backwardDenseCtx(l, takeRunCtx(l), gy)

proc clearDenseTrainState*(l: DenseLayer) =
  ## Libère W/b et grads (après remplacement par QuantLinear compact).
  if l == nil: return
  l.W = nil
  l.b = nil
  l.pW = nil
  l.pB = nil
  l.parameters = @[]
  l.params = @[]
  l.grads = @[]
