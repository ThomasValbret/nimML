import ../../core/tensor
import ../../ops/[gemm,linalg,simd]
import ../layer

type
  DenseCtx* = ref object of LayerCtx
    cacheX*: Tensor

  DenseLayer* = ref object of Layer
    W*, b*: Tensor
    pW*, pB*: Parameter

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
  let ctx = DenseCtx(cacheX: x)
  # y = xW + b  (manuel : pas de graphe autograd sur params)
  var y = zeros([x.shape[0], l.W.shape[1]])
  matmul(y, x, l.W)
  addBiasRows(y, l.b)
  (y, LayerCtx(ctx))

proc backwardDenseCtx(l: DenseLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  let c = DenseCtx(ctx)
  let x = c.cacheX
  var xT = empty([x.shape[1], x.shape[0]])
  transpose2D(xT, x)
  if l.pW.trainable: matmulAccum(l.grads[0], xT, gy)
  if l.pB.trainable:
    addBiasRowsGradPS(l.grads[1].basePtr, gy.basePtr, gy.shape[0], gy.shape[1])
  # gx dim = inF = W.shape[0] (correctif revue)
  var gx = zeros([x.shape[0], l.W.shape[0]])
  matmulBA(gx, gy, l.W)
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

