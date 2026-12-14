import std/math
import ../../core/[alloc, tensor]
import ../layer

type
  LayerNormCtx* = ref object of LayerCtx
    cacheXhat*, cacheInvStd*: Tensor

  LayerNormLayer* = ref object of Layer
    d*: int
    eps*: float32
    gamma*, beta*: Tensor

# ============================================================ LayerNorm
proc layerNorm*(d: int, eps = 1e-5, name = ""): LayerNormLayer =
  result = LayerNormLayer(name: name, training: true, d: d, eps: float32(eps))
  result.gamma = ones([d])
  result.beta = zeros([d])
  result.params = @[result.gamma, result.beta]
  result.grads = @[zeros([d]), zeros([d])]

proc forwardLayerNormCtx(l: LayerNormLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  doAssert x.shape[^1] == l.d
  let N = x.numel div l.d
  var y = empty(x.shape)
  let cacheXhat = empty(x.shape)
  let cacheInvStd = empty([N])
  let px = x.basePtr
  let pr = y.basePtr
  let pxh = cacheXhat.basePtr
  let piv = cacheInvStd.basePtr
  for n in 0..<N:
    let base = n * l.d
    var m: Scalar = 0
    for j in 0..<l.d: m += px[base + j]
    m /= Scalar(l.d)
    var v: Scalar = 0
    for j in 0..<l.d:
      let d = px[base + j] - m
      v += d * d
    v /= Scalar(l.d)
    let inv = 1.0 / sqrt(v + l.eps)
    piv[n] = inv
    for j in 0..<l.d:
      let xh = (px[base + j] - m) * inv
      pxh[base + j] = xh
      pr[base + j] = xh * l.gamma.basePtr[j] + l.beta.basePtr[j]
  (y, LayerCtx(LayerNormCtx(cacheXhat: cacheXhat, cacheInvStd: cacheInvStd)))

proc backwardLayerNormCtx(l: LayerNormLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  ## Gamma-weighted sums (correctif revue déc. 2026).
  let c = LayerNormCtx(ctx)
  doAssert gy.shape[^1] == l.d
  let N = gy.numel div l.d
  result = empty(gy.shape)
  let gc = gy.contiguous
  let pg = gc.basePtr
  let pgam = l.grads[0].basePtr
  let pbet = l.grads[1].basePtr
  let gamma = l.gamma.basePtr
  let pxh = c.cacheXhat.basePtr
  let inv = c.cacheInvStd.basePtr
  let pdx = result.basePtr
  for n in 0..<N:
    let base = n * l.d
    var sumH: Scalar = 0
    var sumHX: Scalar = 0
    for j in 0..<l.d:
      let g = pg[base + j]
      let xh = pxh[base + j]
      let h = g * gamma[j]
      sumH += h
      sumHX += h * xh
      pgam[j] += g * xh
      pbet[j] += g
    for j in 0..<l.d:
      let h = pg[base + j] * gamma[j]
      pdx[base + j] = inv[n] *
        (h - sumH / Scalar(l.d) - pxh[base + j] * sumHX / Scalar(l.d))

method forwardCtx*(l: LayerNormLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardLayerNormCtx(l, x)

method backwardCtx*(l: LayerNormLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardLayerNormCtx(l, ctx, gy)

method forward*(l: LayerNormLayer, x: Tensor): Tensor =
  let pair = forwardLayerNormCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: LayerNormLayer, gy: Tensor): Tensor =
  backwardLayerNormCtx(l, takeRunCtx(l), gy)
