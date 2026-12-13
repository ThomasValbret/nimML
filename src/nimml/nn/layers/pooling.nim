## Pooling 2D : MaxPool, AvgPool ; boucles parallèles par (N,C).
import std/math
import ../../core/[alloc, tensor]
import ../../parallel/pool
import ../layer

type
  MaxPoolLayer* = ref object of Layer
    kH*, kW*, sH*, sW*: int
    Ho*, Wo*: int
    cacheX, cacheArg: Tensor

  AvgPoolLayer* = ref object of Layer
    kH*, kW*, sH*, sW*: int
    Ho*, Wo*: int
    cacheX: Tensor

# ============================================================ MaxPool2D
proc maxPool2d*(kH, kW: int, sH = -1, sW = -1, name = ""): MaxPoolLayer =
  let strideH = if sH < 0: kH else: sH
  let strideW = if sW < 0: kW else: sW
  MaxPoolLayer(name: name, training: true,
               kH: kH, kW: kW, sH: strideH, sW: strideW)

proc forwardMaxPool(l: MaxPoolLayer, x: Tensor): Tensor =
  let N = x.shape[0]; let C = x.shape[1]; let H = x.shape[2]; let W = x.shape[3]
  l.Ho = (H - l.kH) div l.sH + 1
  l.Wo = (W - l.kW) div l.sW + 1
  l.cacheX = x
  l.cacheArg = zeros([N, C, l.Ho, l.Wo])
  result = zeros([N, C, l.Ho, l.Wo])
  let px = x.contiguous.basePtr
  let pr = result.basePtr
  let pa = l.cacheArg.basePtr
  let outHW = l.Ho * l.Wo
  let work = N * C
  parallelForChunks(work, proc(t0, t1: int) {.gcsafe.} =
    for job in t0..<t1:
      let n = job div C
      let c = job mod C
      for oh in 0..<l.Ho:
        for ow in 0..<l.Wo:
          var maxv: Scalar = -Inf
          var argIdx = 0
          for kh in 0..<l.kH:
            for kw in 0..<l.kW:
              let ih = oh * l.sH + kh
              let iw = ow * l.sW + kw
              let v = px[((n * C + c) * H + ih) * W + iw]
              if v > maxv:
                maxv = v
                argIdx = ih * W + iw
          let o = ((n * C + c) * l.Ho + oh) * l.Wo + ow
          pr[o] = maxv
          pa[o] = Scalar(argIdx)
  )
  discard outHW

proc backwardMaxPool(l: MaxPoolLayer, gy: Tensor): Tensor =
  let N = l.cacheX.shape[0]; let C = l.cacheX.shape[1]
  let H = l.cacheX.shape[2]; let W = l.cacheX.shape[3]
  result = zeros([N, C, H, W])
  let pg = gy.contiguous.basePtr
  let pr = result.basePtr
  let pa = l.cacheArg.basePtr
  for i in 0..<gy.numel:
    let argIdx = int(pa[i])
    let nc = i div (l.Ho * l.Wo)
    pr[nc * H * W + argIdx] += pg[i]

method forward*(l: MaxPoolLayer, x: Tensor): Tensor = forwardMaxPool(l, x)
method backward*(l: MaxPoolLayer, gy: Tensor): Tensor = backwardMaxPool(l, gy)

# ============================================================ AvgPool2D
proc avgPool2d*(kH, kW: int, sH = -1, sW = -1, name = ""): AvgPoolLayer =
  let strideH = if sH < 0: kH else: sH
  let strideW = if sW < 0: kW else: sW
  if kH <= 0 or kW <= 0 or strideH <= 0 or strideW <= 0:
    raise newException(ValueError, "avgPool2d: dimensions invalides")
  AvgPoolLayer(name: name, training: true,
               kH: kH, kW: kW, sH: strideH, sW: strideW)

proc forwardAvgPool(l: AvgPoolLayer, x: Tensor): Tensor =
  let N = x.shape[0]; let C = x.shape[1]; let H = x.shape[2]; let W = x.shape[3]
  l.Ho = (H - l.kH) div l.sH + 1
  l.Wo = (W - l.kW) div l.sW + 1
  l.cacheX = x
  result = zeros([N, C, l.Ho, l.Wo])
  let px = x.contiguous.basePtr
  let pr = result.basePtr
  let inv = 1.0 / Scalar(l.kH * l.kW)
  let work = N * C
  parallelForChunks(work, proc(t0, t1: int) {.gcsafe.} =
    for job in t0..<t1:
      let n = job div C
      let c = job mod C
      for oh in 0..<l.Ho:
        for ow in 0..<l.Wo:
          var s: Scalar = 0
          for kh in 0..<l.kH:
            for kw in 0..<l.kW:
              let ih = oh * l.sH + kh
              let iw = ow * l.sW + kw
              s += px[((n * C + c) * H + ih) * W + iw]
          pr[((n * C + c) * l.Ho + oh) * l.Wo + ow] = s * inv
  )

proc backwardAvgPool(l: AvgPoolLayer, gy: Tensor): Tensor =
  let N = l.cacheX.shape[0]; let C = l.cacheX.shape[1]
  let H = l.cacheX.shape[2]; let W = l.cacheX.shape[3]
  result = zeros([N, C, H, W])
  let pg = gy.contiguous.basePtr
  let pr = result.basePtr
  let inv = 1.0 / Scalar(l.kH * l.kW)
  let work = N * C
  parallelForChunks(work, proc(t0, t1: int) {.gcsafe.} =
    for job in t0..<t1:
      let n = job div C
      let c = job mod C
      for oh in 0..<l.Ho:
        for ow in 0..<l.Wo:
          let g = pg[((n * C + c) * l.Ho + oh) * l.Wo + ow] * inv
          for kh in 0..<l.kH:
            for kw in 0..<l.kW:
              let ih = oh * l.sH + kh
              let iw = ow * l.sW + kw
              pr[((n * C + c) * H + ih) * W + iw] += g
  )

method forward*(l: AvgPoolLayer, x: Tensor): Tensor = forwardAvgPool(l, x)
method backward*(l: AvgPoolLayer, gy: Tensor): Tensor = backwardAvgPool(l, gy)
