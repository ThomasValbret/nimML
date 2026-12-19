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
import ../../parallel/pool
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
  let spatial = Ho*Wo
  let stride = C*kH*kW
  result = empty([N*spatial,stride])
  if spatial == 0 or stride == 0: return
  let px = x.basePtr; let pr = result.basePtr
  parallelForWork(N*spatial, float64(N)*float64(spatial)*float64(stride),
    proc(t0,t1: int) {.gcsafe.} =
      var n = t0 div spatial
      var oh = (t0 mod spatial) div Wo
      var ow = t0 mod Wo
      for row in t0..<t1:
        var col = row*stride
        for c in 0..<C:
          for kh in 0..<kH:
            let ih = oh*sH+kh-pH
            for kw in 0..<kW:
              let iw = ow*sW+kw-pW
              if ih >= 0 and ih < H and iw >= 0 and iw < W:
                pr[col] = px[n*C*H*W+c*H*W+ih*W+iw]
              else:
                pr[col] = 0.0'f32
              inc col
        inc ow
        if ow == Wo:
          ow = 0; inc oh
          if oh == Ho: oh = 0; inc n)

proc col2im*(cols: Tensor, N, C, H, W, kH, kW, sH, sW, pH, pW, Ho, Wo: int): Tensor =
  result = zeros([N, C, H, W])
  let pc = cols.basePtr; let pr = result.basePtr
  let stride = C*kH*kW
  let work = float64(N)*float64(Ho)*float64(Wo)*float64(stride)
  # An image is independent; for very small batches split into disjoint
  # channel planes. Each destination receives contributions in original order.
  if N < parallelCapacity() and C > 1 and work >= 65536.0:
    parallelForWork(N*C,work,proc(t0,t1: int) {.gcsafe.} =
      for nc in t0..<t1:
        let n = nc div C
        let c = nc mod C
        let dest = nc*H*W
        for oh in 0..<Ho:
          for ow in 0..<Wo:
            let src = ((n*Ho+oh)*Wo+ow)*stride+c*kH*kW
            for kh in 0..<kH:
              let ih = oh*sH+kh-pH
              for kernelCol in 0..<kW:
                let iw = ow*sW+kernelCol-pW
                if ih >= 0 and ih < H and iw >= 0 and iw < W:
                  pr[dest+ih*W+iw] += pc[src+kh*kW+kernelCol])
  else:
    parallelForWork(N,work,proc(t0,t1: int) {.gcsafe.} =
      var row = t0*Ho*Wo
      for n in t0..<t1:
        for oh in 0..<Ho:
          for ow in 0..<Wo:
            var col = row*stride
            for c in 0..<C:
              for kh in 0..<kH:
                let ih = oh*sH+kh-pH
                for kw in 0..<kW:
                  let iw = ow*sW+kw-pW
                  if ih >= 0 and ih < H and iw >= 0 and iw < W:
                    pr[n*C*H*W+c*H*W+ih*W+iw] += pc[col]
                  inc col
            inc row)

proc weightMat*(W: Tensor): Tensor =
  weightMatOut(W)

proc nhwc2nchw*(x: Tensor, N, H, W, C: int): Tensor =
  result = empty([N,C,H,W])
  let px = x.basePtr; let pr = result.basePtr
  let spatial = H*W
  parallelForWork(N*C,float64(N)*float64(C)*float64(spatial),
    proc(t0,t1: int) {.gcsafe.} =
      for nc in t0..<t1:
        let n = nc div C
        let c = nc mod C
        for p in 0..<spatial:
          pr[nc*spatial+p] = px[(n*spatial+p)*C+c])

proc nchw2nhwcFlat*(x: Tensor, N, C, H, W: int): Tensor =
  let spatial = H*W
  result = empty([N*spatial,C])
  let px = x.basePtr; let pr = result.basePtr
  parallelForWork(N*spatial,float64(N)*float64(C)*float64(spatial),
    proc(t0,t1: int) {.gcsafe.} =
      for row in t0..<t1:
        let n = row div spatial
        let p = row mod spatial
        for c in 0..<C:
          pr[row*C+c] = px[(n*C+c)*spatial+p])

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
  nhwc2nchw(out2d, N, ctx.Ho, ctx.Wo, l.outC)

proc backwardIm2col(l: ConvLayer; gy: Tensor; ctx: ConvCtx): Tensor =
  let N = ctx.cacheX.shape[0]
  let H = ctx.cacheX.shape[2]; let W = ctx.cacheX.shape[3]
  let g2d = nchw2nhwcFlat(gy, N, l.outC, ctx.Ho, ctx.Wo)
  var colsT = empty([ctx.cacheCols.shape[1], ctx.cacheCols.shape[0]])
  transpose2D(colsT, ctx.cacheCols)
  var gWmat = zeros([ctx.cacheCols.shape[1], l.outC])
  matmul(gWmat, colsT, g2d)
  let rows = ctx.cacheCols.shape[1]
  let spatialRows = g2d.shape[0]
  let oc = l.outC
  let pgw = l.grads[0].basePtr
  let pgb = l.grads[1].basePtr
  let pwm = gWmat.basePtr
  let pg2 = g2d.basePtr
  # Parallel output-channel tiles, retaining the addition order per bias
  # including any gradient already accumulated from previous microbatches.
  # Public Layer.grads can be supplied as views sharing backing storage.
  # Preserve the old all-weight-then-all-bias order for such aliases.
  let tile = if sameBuffer(l.grads[0],l.grads[1]): oc else: 16
  parallelForWork((oc-1) div tile+1,float64(oc)*(float64(rows)+float64(spatialRows)),
    proc(t0,t1: int) {.gcsafe.} =
      let first = t0*tile
      let last = min(oc,t1*tile)
      for j in first..<last:
        for i in 0..<rows:
          pgw[j*rows+i] += pwm[i*oc+j]
      for i in 0..<spatialRows:
        for j in first..<last:
          pgb[j] += pg2[i*oc+j])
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
