## Couches Conv1D / Conv2D — dispatch de noyaux spécialisés (NimML cœur).
##
## Noyaux (`ConvKernel`) :
## - `ckIm2col` : référence historique (im2col + GEMM + NHWC), pour parité.
## - `ckDirect` : convolution directe tuilée NCHW (1×1 / 3×3 spécialisés).
## - `ckFused` : im2col fusionné par tuiles sans matérialisation complète.
## - `ckWinograd23` / `ckWinograd43` : Winograd 3×3 stride 1.
## - `ckAuto` : sélection heuristique (défaut public).
import ../../core/[alloc, tensor]
import ../../ops/[gemm, linalg]
import ../layer
import ./initialization
import ./conv/[common, direct, winograd, im2col_fused]

export common.DefaultSpatialTile

type
  ConvKernel* = enum
    ckAuto = "auto"
    ckIm2col = "im2col"
    ckDirect = "direct"
    ckFused = "fused"
    ckWinograd23 = "winograd23"
    ckWinograd43 = "winograd43"

  ConvCtx* = ref object of LayerCtx
    cacheX*, cacheCols*: Tensor
    Ho*, Wo*: int

  ConvLayer* = ref object of Layer
    W*, b*: Tensor
    inC*, outC*, kH*, kW*, sH*, sW*, pH*, pW*, Ho*, Wo*: int
    kernel*: ConvKernel
    is1d*: bool ## vrai pour Conv1D (forme [N,C,L] exposée comme H=1)

# ============================================================ Helpers référence

proc im2col*(x: Tensor, kH, kW, sH, sW, pH, pW, Ho, Wo: int): Tensor =
  let N = x.shape[0]; let C = x.shape[1]; let H = x.shape[2]; let W = x.shape[3]
  result = zeros([N * Ho * Wo, C * kH * kW])
  let px = x.basePtr; let pr = result.basePtr
  let stride = C * kH * kW
  var row = 0
  for n in 0..<N:
    for oh in 0..<Ho:
      for ow in 0..<Wo:
        var col = 0
        for c in 0..<C:
          for kh in 0..<kH:
            for kw in 0..<kW:
              let ih = oh * sH + kh - pH
              let iw = ow * sW + kw - pW
              if ih >= 0 and ih < H and iw >= 0 and iw < W:
                pr[row * stride + col] = px[n*C*H*W + c*H*W + ih*W + iw]
              inc col
        inc row

proc col2im*(cols: Tensor, N, C, H, W, kH, kW, sH, sW, pH, pW, Ho, Wo: int): Tensor =
  result = zeros([N, C, H, W])
  let pc = cols.basePtr; let pr = result.basePtr
  let stride = C * kH * kW
  var row = 0
  for n in 0..<N:
    for oh in 0..<Ho:
      for ow in 0..<Wo:
        var col = 0
        for c in 0..<C:
          for kh in 0..<kH:
            for kw in 0..<kW:
              let ih = oh * sH + kh - pH
              let iw = ow * sW + kw - pW
              if ih >= 0 and ih < H and iw >= 0 and iw < W:
                pr[n*C*H*W + c*H*W + ih*W + iw] += pc[row * stride + col]
              inc col
        inc row

proc weightMat*(W: Tensor): Tensor =
  weightMatOut(W)

proc nhwc2nchw*(x: Tensor, N, H, W, C: int): Tensor =
  result = zeros([N, C, H, W])
  let px = x.basePtr; let pr = result.basePtr
  for n in 0..<N:
    for h in 0..<H:
      for w in 0..<W:
        for c in 0..<C:
          pr[n*C*H*W + c*H*W + h*W + w] = px[n*H*W*C + h*W*C + w*C + c]

proc nchw2nhwcFlat*(x: Tensor, N, C, H, W: int): Tensor =
  result = zeros([N * H * W, C])
  let px = x.basePtr; let pr = result.basePtr
  var row = 0
  for n in 0..<N:
    for h in 0..<H:
      for w in 0..<W:
        for c in 0..<C:
          pr[row * C + c] = px[n*C*H*W + c*H*W + h*W + w]
        inc row

proc resolveKernel(k: ConvKernel; kH, kW, sH, sW: int): ConvKernel =
  ## Heuristique `ckAuto` (pas d'entraînement) :
  ## - 1×1 → directe spécialisée ;
  ## - sinon → im2col référence (meilleur pas complet via GEMM aujourd'hui).
  ## `ckFused` / Winograd restent sélectionnables pour le forward rapide.
  if k != ckAuto: return k
  if kH == 1 and kW == 1: return ckDirect
  discard sH; discard sW
  ckIm2col

proc setConvKernel*(l: ConvLayer; kernel: ConvKernel) =
  l.kernel = kernel

# ============================================================ Factories

proc conv2d*(inC, outC, kH, kW: int, sH = 1, sW = 1,
             pH = 0, pW = 0, name = "",
             kernel = ckAuto): ConvLayer =
  if inC <= 0 or outC <= 0 or kH <= 0 or kW <= 0 or sH <= 0 or sW <= 0 or pH < 0 or pW < 0:
    raise newException(ValueError, "dimensions de convolution invalides")
  result = ConvLayer(name: name, training: true,
                     inC: inC, outC: outC,
                     kH: kH, kW: kW, sH: sH, sW: sW, pH: pH, pW: pW,
                     kernel: kernel, is1d: false)
  result.W = paramInit([outC, inC, kH, kW], "he")
  result.b = zeros([outC])
  result.params = @[result.W, result.b]
  result.grads = @[zeros([outC, inC, kH, kW]), zeros([outC])]

proc conv1d*(inC, outC, k: int, stride = 1, padding = 0, name = "",
             kernel = ckAuto): ConvLayer =
  ## Conv1D sur tenseurs [N, C, L] (stockés comme [N, C, 1, L]).
  if inC <= 0 or outC <= 0 or k <= 0 or stride <= 0 or padding < 0:
    raise newException(ValueError, "dimensions Conv1D invalides")
  result = ConvLayer(name: name, training: true,
                     inC: inC, outC: outC,
                     kH: 1, kW: k, sH: 1, sW: stride, pH: 0, pW: padding,
                     kernel: kernel, is1d: true)
  result.W = paramInit([outC, inC, 1, k], "he")
  result.b = zeros([outC])
  result.params = @[result.W, result.b]
  result.grads = @[zeros([outC, inC, 1, k]), zeros([outC])]

proc as4d(x: Tensor; is1d: bool): Tensor =
  if not is1d:
    doAssert x.shape.len == 4
    return x
  if x.shape.len == 3:
    # [N,C,L] → [N,C,1,L]
    let N = x.shape[0]; let C = x.shape[1]; let L = x.shape[2]
    result = empty([N, C, 1, L])
    result.copyInto(x)
  elif x.shape.len == 4:
    doAssert x.shape[2] == 1
    result = x
  else:
    raise newException(ValueError, "Conv1D attend [N,C,L] ou [N,C,1,L]")

proc from4d(y: Tensor; is1d: bool): Tensor =
  if not is1d: return y
  # [N,C,1,L] → [N,C,L]
  doAssert y.shape.len == 4 and y.shape[2] == 1
  result = empty([y.shape[0], y.shape[1], y.shape[3]])
  result.copyInto(y)

# ============================================================ Forward / backward référence

proc forwardIm2col(l: ConvLayer; x: Tensor; ctx: ConvCtx): Tensor =
  let N = x.shape[0]; let H = x.shape[2]; let W = x.shape[3]
  ctx.Ho = (H + 2 * l.pH - l.kH) div l.sH + 1
  ctx.Wo = (W + 2 * l.pW - l.kW) div l.sW + 1
  ctx.cacheX = x
  ctx.cacheCols = im2col(x, l.kH, l.kW, l.sH, l.sW, l.pH, l.pW, ctx.Ho, ctx.Wo)
  let wm = weightMat(l.W)
  var out2d = zeros([ctx.cacheCols.shape[0], l.outC])
  matmul(out2d, ctx.cacheCols, wm)
  addBiasRows(out2d, l.b)
  var t = empty([N, ctx.Ho, ctx.Wo, l.outC])
  t.copyInto(out2d)
  nhwc2nchw(t, N, ctx.Ho, ctx.Wo, l.outC)

proc backwardIm2col(l: ConvLayer; gy: Tensor; ctx: ConvCtx): Tensor =
  let N = ctx.cacheX.shape[0]
  let H = ctx.cacheX.shape[2]; let W = ctx.cacheX.shape[3]
  let g2d = nchw2nhwcFlat(gy, N, l.outC, ctx.Ho, ctx.Wo)
  var colsT = empty([ctx.cacheCols.shape[1], ctx.cacheCols.shape[0]])
  transpose2D(colsT, ctx.cacheCols)
  var gWmat = zeros([ctx.cacheCols.shape[1], l.outC])
  matmul(gWmat, colsT, g2d)
  let ks = l.kH * l.kW
  for oc in 0..<l.outC:
    for c in 0..<l.inC:
      for kh in 0..<l.kH:
        for kw in 0..<l.kW:
          let rowIdx = c * ks + kh * l.kW + kw
          l.grads[0].basePtr[oc * l.inC * ks + c * ks + kh * l.kW + kw] +=
            gWmat.basePtr[rowIdx * l.outC + oc]
  for i in 0..<g2d.shape[0]:
    for j in 0..<g2d.shape[1]:
      l.grads[1].basePtr[j] += g2d.basePtr[i * g2d.shape[1] + j]
  let wm = weightMat(l.W)
  var wmT = empty([wm.shape[1], wm.shape[0]])
  transpose2D(wmT, wm)
  var gcols = zeros([g2d.shape[0], wm.shape[0]])
  matmul(gcols, g2d, wmT)
  col2im(gcols, N, l.inC, H, W, l.kH, l.kW, l.sH, l.sW, l.pH, l.pW, ctx.Ho, ctx.Wo)

# ============================================================ Dispatch

proc forwardConvCtx(l: ConvLayer, xIn: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  let x = as4d(xIn, l.is1d)
  let H = x.shape[2]; let W = x.shape[3]
  let ctx = ConvCtx()
  ctx.Ho = (H + 2 * l.pH - l.kH) div l.sH + 1
  ctx.Wo = (W + 2 * l.pW - l.kW) div l.sW + 1
  ctx.cacheX = x
  l.Ho = ctx.Ho
  l.Wo = ctx.Wo
  let k = resolveKernel(l.kernel, l.kH, l.kW, l.sH, l.sW)
  var y4: Tensor
  case k
  of ckIm2col:
    y4 = forwardIm2col(l, x, ctx)
  of ckDirect:
    y4 = conv2dDirectForward(x, l.W, l.b, l.sH, l.sW, l.pH, l.pW)
  of ckFused:
    y4 = conv2dFusedIm2colForward(x, l.W, l.b, l.sH, l.sW, l.pH, l.pW)
  of ckWinograd23:
    if l.kH == 3 and l.kW == 3 and l.sH == 1 and l.sW == 1:
      y4 = conv2dWinogradF23Forward(x, l.W, l.b, l.pH, l.pW)
    else:
      y4 = conv2dDirectForward(x, l.W, l.b, l.sH, l.sW, l.pH, l.pW)
  of ckWinograd43:
    if l.kH == 3 and l.kW == 3 and l.sH == 1 and l.sW == 1:
      y4 = conv2dWinogradF43Forward(x, l.W, l.b, l.pH, l.pW)
    else:
      y4 = conv2dDirectForward(x, l.W, l.b, l.sH, l.sW, l.pH, l.pW)
  of ckAuto:
    y4 = conv2dDirectForward(x, l.W, l.b, l.sH, l.sW, l.pH, l.pW)
  (from4d(y4, l.is1d), LayerCtx(ctx))

proc backwardConvCtx(l: ConvLayer, ctx: LayerCtx, gyIn: Tensor): Tensor =
  let c = ConvCtx(ctx)
  let gy = as4d(gyIn, l.is1d)
  let k = resolveKernel(l.kernel, l.kH, l.kW, l.sH, l.sW)
  var dx4: Tensor
  case k
  of ckIm2col:
    if c.cacheCols == nil:
      c.cacheCols = im2col(c.cacheX, l.kH, l.kW, l.sH, l.sW, l.pH, l.pW, c.Ho, c.Wo)
    dx4 = backwardIm2col(l, gy, c)
  of ckDirect, ckWinograd23, ckWinograd43, ckAuto:
    dx4 = conv2dDirectBackward(gy, c.cacheX, l.W, l.sH, l.sW, l.pH, l.pW,
                               l.grads[0], l.grads[1])
  of ckFused:
    dx4 = conv2dFusedIm2colBackward(gy, c.cacheX, l.W, l.sH, l.sW, l.pH, l.pW,
                                    l.grads[0], l.grads[1])
  from4d(dx4, l.is1d)

method forwardCtx*(l: ConvLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardConvCtx(l, x)

method backwardCtx*(l: ConvLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardConvCtx(l, ctx, gy)

method forward*(l: ConvLayer, x: Tensor): Tensor =
  let pair = forwardConvCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: ConvLayer, gy: Tensor): Tensor =
  backwardConvCtx(l, takeRunCtx(l), gy)
