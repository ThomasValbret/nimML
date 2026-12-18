## Dense fusionné : linear + biais + activation (avant / arrière).
## Un seul buffer pré-activation ; biais et activation in-place (SIMD).
## Buffers de scratch réutilisés (xT, gx, pré, gPre) une fois le batch connu.
## Scratch reste sur la couche (chemin sync) ; le ctx possède des copies des
## caches nécessaires au backward différé (jamais de pointeurs scratch).
import ../../core/[alloc, tensor]
import ../../ops/[gemm, simd, linalg]
import ../layer
import ./initialization

type
  DenseAct* = enum
    daNone, daRelu, daSigmoid, daTanh

  DenseFusedCtx* = ref object of LayerCtx
    cacheX*, cacheY*: Tensor ## owned copies / results, not layer scratch

  DenseFusedLayer* = ref object of Layer
    W*, b*: Tensor
    act*: DenseAct
    ## Scratch réutilisé (sync path only; not captured by deferred backward).
    preBuf: Tensor
    gPreBuf: Tensor
    xTBuf: Tensor
    gxBuf: Tensor
    WTBuf: Tensor
    lastB: int

proc denseFused*(inF, outF: int, act = daRelu, name = ""): DenseFusedLayer =
  doAssert inF > 0 and outF > 0
  result = DenseFusedLayer(name: name, training: true, act: act, lastB: 0)
  result.W = paramInit([inF, outF], "he")
  result.b = zeros([outF])
  result.params = @[result.W, result.b]
  result.grads = @[zeros([inF, outF]), zeros([outF])]

proc ensureScratch(l: DenseFusedLayer, B, inF, outF: int) =
  if l.lastB == B and l.preBuf != nil: return
  l.preBuf = zeros([B, outF])
  l.gPreBuf = zeros([B, outF])
  l.xTBuf = zeros([inF, B])
  l.gxBuf = zeros([B, inF])
  l.WTBuf = zeros([outF, inF])
  l.lastB = B

proc applyActInPlace(act: DenseAct; y: ptr UncheckedArray[Scalar]; n: int) =
  case act
  of daNone: discard
  of daRelu: reluPS(y, y, n)
  of daSigmoid: sigmoidPS(y, y, n)
  of daTanh: tanhPS(y, y, n)

proc actBackward(act: DenseAct; gy, y, gPre: ptr UncheckedArray[Scalar]; n: int) =
  case act
  of daNone:
    copyMem(gPre, gy, n * sizeof(Scalar))
  of daRelu:
    for i in 0..<n:
      gPre[i] = if y[i] > 0.0'f32: gy[i] else: 0.0'f32
  of daSigmoid:
    for i in 0..<n:
      let v = y[i]
      gPre[i] = gy[i] * v * (1.0'f32 - v)
  of daTanh:
    for i in 0..<n:
      let v = y[i]
      gPre[i] = gy[i] * (1.0'f32 - v * v)

proc forwardFusedCtx(l: DenseFusedLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  doAssert x.shape.len == 2 and x.shape[1] == l.W.shape[0]
  let B = x.shape[0]
  let inF = l.W.shape[0]
  let outF = l.W.shape[1]
  let xc = if x.isContiguous: x else: x.contiguous
  ensureScratch(l, B, inF, outF)
  matmul(l.preBuf, xc, l.W)
  addBiasRows(l.preBuf, l.b)
  applyActInPlace(l.act, l.preBuf.basePtr, B * outF)
  var y = empty([B, outF])
  copyMem(y.basePtr, l.preBuf.basePtr, B * outF * sizeof(Scalar))
  # `y` is a fresh buffer (not preBuf scratch) — safe to capture for deferred bwd.
  let ctx =
    if l.training: LayerCtx(DenseFusedCtx(cacheX: xc, cacheY: y))
    else: LayerCtx(DenseFusedCtx(cacheX: nil, cacheY: nil))
  (y, ctx)

proc backwardFusedCtx(l: DenseFusedLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  let c = DenseFusedCtx(ctx)
  doAssert c.cacheX != nil and c.cacheY != nil
  let x = c.cacheX
  let B = x.shape[0]
  let inF = l.W.shape[0]
  let outF = l.W.shape[1]
  doAssert gy.shape == @[B, outF]
  ensureScratch(l, B, inF, outF)
  actBackward(l.act, gy.basePtr, c.cacheY.basePtr, l.gPreBuf.basePtr, B * outF)
  transpose2D(l.xTBuf, x)
  matmulAccum(l.grads[0], l.xTBuf, l.gPreBuf)
  addBiasRowsGradPS(l.grads[1].basePtr, l.gPreBuf.basePtr, B, outF)
  transpose2D(l.WTBuf, l.W)
  matmul(l.gxBuf, l.gPreBuf, l.WTBuf)
  result = empty([B, inF])
  copyMem(result.basePtr, l.gxBuf.basePtr, B * inF * sizeof(Scalar))

method parallelGraphSafe*(l: DenseFusedLayer):bool =
  l.params.len==2 and l.W==l.params[0] and l.b==l.params[1]

method parallelAutogradSafe*(l: DenseFusedLayer): bool =
  l.parallelGraphSafe() and l.params.len==2 and l.grads.len==2 and
    l.params[0]!=nil and l.params[1]!=nil and l.grads[0]!=nil and l.grads[1]!=nil

method forwardCtx*(l: DenseFusedLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardFusedCtx(l, x)

method backwardCtx*(l: DenseFusedLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardFusedCtx(l, ctx, gy)

method forward*(l: DenseFusedLayer, x: Tensor): Tensor =
  let pair = forwardFusedCtx(l, x)
  stashRunCtx(l, pair.ctx)
  if pair.ctx of DenseFusedCtx:
    l.cacheY = DenseFusedCtx(pair.ctx).cacheY
  pair.y

method backward*(l: DenseFusedLayer, gy: Tensor): Tensor =
  result = backwardFusedCtx(l, takeRunCtx(l), gy)
  l.cacheY = nil
