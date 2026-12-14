## Pooling 2D : MaxPool, AvgPool ; boucles parallèles par (N,C).
import std/math
import ../../core/[alloc, tensor]
import ../../parallel/pool
import ../layer

type
  MaxPoolCtx* = ref object of LayerCtx
    cacheX*, cacheArg*: Tensor
    Ho*, Wo*: int

  MaxPoolLayer* = ref object of Layer
    kH*, kW*, sH*, sW*: int
    Ho*, Wo*: int ## last geometry (compat); prefer ctx

  AvgPoolCtx* = ref object of LayerCtx
    cacheX*: Tensor
    Ho*, Wo*: int

  AvgPoolLayer* = ref object of Layer
    kH*, kW*, sH*, sW*: int
    Ho*, Wo*: int

# ============================================================ MaxPool2D
proc maxPool2d*(kH, kW: int, sH = -1, sW = -1, name = ""): MaxPoolLayer =
  let strideH = if sH < 0: kH else: sH
  let strideW = if sW < 0: kW else: sW
  MaxPoolLayer(name: name, training: true,
               kH: kH, kW: kW, sH: strideH, sW: strideW)

proc forwardMaxPoolCtx(l: MaxPoolLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  let N = x.shape[0]; let C = x.shape[1]; let H = x.shape[2]; let W = x.shape[3]
  let Ho = (H - l.kH) div l.sH + 1
  let Wo = (W - l.kW) div l.sW + 1
  let cacheArg = zeros([N, C, Ho, Wo])
  var y = zeros([N, C, Ho, Wo])
  let px = x.contiguous.basePtr
  let pr = y.basePtr
  let pa = cacheArg.basePtr
  let work = N * C
  let kH = l.kH; let kW = l.kW; let sH = l.sH; let sW = l.sW
  parallelForChunks(work, proc(t0, t1: int) {.gcsafe.} =
    for job in t0..<t1:
      let n = job div C
      let c = job mod C
      for oh in 0..<Ho:
        for ow in 0..<Wo:
          var maxv: Scalar = -Inf
          var argIdx = 0
          for kh in 0..<kH:
            for kw in 0..<kW:
              let ih = oh * sH + kh
              let iw = ow * sW + kw
              let v = px[((n * C + c) * H + ih) * W + iw]
              if v > maxv:
                maxv = v
                argIdx = ih * W + iw
          let o = ((n * C + c) * Ho + oh) * Wo + ow
          pr[o] = maxv
          pa[o] = Scalar(argIdx)
  )
  l.Ho = Ho
  l.Wo = Wo
  (y, LayerCtx(MaxPoolCtx(cacheX: x, cacheArg: cacheArg, Ho: Ho, Wo: Wo)))

proc backwardMaxPoolCtx(l: MaxPoolLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  let c = MaxPoolCtx(ctx)
  let N = c.cacheX.shape[0]; let C = c.cacheX.shape[1]
  let H = c.cacheX.shape[2]; let W = c.cacheX.shape[3]
  result = zeros([N, C, H, W])
  let pg = gy.contiguous.basePtr
  let pr = result.basePtr
  let pa = c.cacheArg.basePtr
  for i in 0..<gy.numel:
    let argIdx = int(pa[i])
    let nc = i div (c.Ho * c.Wo)
    pr[nc * H * W + argIdx] += pg[i]
  discard l

method forwardCtx*(l: MaxPoolLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardMaxPoolCtx(l, x)

method backwardCtx*(l: MaxPoolLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardMaxPoolCtx(l, ctx, gy)

method forward*(l: MaxPoolLayer, x: Tensor): Tensor =
  let pair = forwardMaxPoolCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: MaxPoolLayer, gy: Tensor): Tensor =
  backwardMaxPoolCtx(l, takeRunCtx(l), gy)

# ============================================================ AvgPool2D
proc avgPool2d*(kH, kW: int, sH = -1, sW = -1, name = ""): AvgPoolLayer =
  let strideH = if sH < 0: kH else: sH
  let strideW = if sW < 0: kW else: sW
  if kH <= 0 or kW <= 0 or strideH <= 0 or strideW <= 0:
    raise newException(ValueError, "avgPool2d: dimensions invalides")
  AvgPoolLayer(name: name, training: true,
               kH: kH, kW: kW, sH: strideH, sW: strideW)

proc forwardAvgPoolCtx(l: AvgPoolLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  let N = x.shape[0]; let C = x.shape[1]; let H = x.shape[2]; let W = x.shape[3]
  let Ho = (H - l.kH) div l.sH + 1
  let Wo = (W - l.kW) div l.sW + 1
  var y = zeros([N, C, Ho, Wo])
  let px = x.contiguous.basePtr
  let pr = y.basePtr
  let inv = 1.0 / Scalar(l.kH * l.kW)
  let work = N * C
  let kH = l.kH; let kW = l.kW; let sH = l.sH; let sW = l.sW
  parallelForChunks(work, proc(t0, t1: int) {.gcsafe.} =
    for job in t0..<t1:
      let n = job div C
      let c = job mod C
      for oh in 0..<Ho:
        for ow in 0..<Wo:
          var s: Scalar = 0
          for kh in 0..<kH:
            for kw in 0..<kW:
              let ih = oh * sH + kh
              let iw = ow * sW + kw
              s += px[((n * C + c) * H + ih) * W + iw]
          pr[((n * C + c) * Ho + oh) * Wo + ow] = s * inv
  )
  l.Ho = Ho
  l.Wo = Wo
  (y, LayerCtx(AvgPoolCtx(cacheX: x, Ho: Ho, Wo: Wo)))

proc backwardAvgPoolCtx(l: AvgPoolLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  let c = AvgPoolCtx(ctx)
  let N = c.cacheX.shape[0]; let C = c.cacheX.shape[1]
  let H = c.cacheX.shape[2]; let W = c.cacheX.shape[3]
  result = zeros([N, C, H, W])
  let pg = gy.contiguous.basePtr
  let pr = result.basePtr
  let inv = 1.0 / Scalar(l.kH * l.kW)
  let work = N * C
  let kH = l.kH; let kW = l.kW; let sH = l.sH; let sW = l.sW
  let Ho = c.Ho; let Wo = c.Wo
  parallelForChunks(work, proc(t0, t1: int) {.gcsafe.} =
    for job in t0..<t1:
      let n = job div C
      let cch = job mod C
      for oh in 0..<Ho:
        for ow in 0..<Wo:
          let g = pg[((n * C + cch) * Ho + oh) * Wo + ow] * inv
          for kh in 0..<kH:
            for kw in 0..<kW:
              let ih = oh * sH + kh
              let iw = ow * sW + kw
              pr[((n * C + cch) * H + ih) * W + iw] += g
  )

method forwardCtx*(l: AvgPoolLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardAvgPoolCtx(l, x)

method backwardCtx*(l: AvgPoolLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardAvgPoolCtx(l, ctx, gy)

method forward*(l: AvgPoolLayer, x: Tensor): Tensor =
  let pair = forwardAvgPoolCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: AvgPoolLayer, gy: Tensor): Tensor =
  backwardAvgPoolCtx(l, takeRunCtx(l), gy)
