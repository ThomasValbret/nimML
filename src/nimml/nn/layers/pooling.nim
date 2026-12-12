import std/math
import ../../core/[alloc,tensor,autograd]
import ../../data/rng
import ../../ops/[elementwise,gemm,linalg,functional]
import ../layer

type
  MaxPoolLayer* = ref object of Layer
    kH*, kW*, sH*, sW*: int
    Ho*, Wo*: int
    cacheX, cacheArg: Tensor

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
  let px = x.basePtr; let pr = result.basePtr; let pa = l.cacheArg.basePtr
  for n in 0..<N:
    for c in 0..<C:
      for oh in 0..<l.Ho:
        for ow in 0..<l.Wo:
          var maxv: Scalar = -Inf
          var argIdx = 0
          for kh in 0..<l.kH:
            for kw in 0..<l.kW:
              let ih = oh * l.sH + kh
              let iw = ow * l.sW + kw
              let v = px[n*C*H*W + c*H*W + ih*W + iw]
              if v > maxv:
                maxv = v
                argIdx = ih * W + iw
          pr[n*C*l.Ho*l.Wo + c*l.Ho*l.Wo + oh*l.Wo + ow] = maxv
          pa[n*C*l.Ho*l.Wo + c*l.Ho*l.Wo + oh*l.Wo + ow] = Scalar(argIdx)

proc backwardMaxPool(l: MaxPoolLayer, gy: Tensor): Tensor =
  let N = l.cacheX.shape[0]; let C = l.cacheX.shape[1]
  let H = l.cacheX.shape[2]; let W = l.cacheX.shape[3]
  result = zeros([N, C, H, W])
  let pg = gy.basePtr; let pr = result.basePtr; let pa = l.cacheArg.basePtr
  for i in 0..<gy.numel:
    let argIdx = int(pa[i])
    let nc = i div (l.Ho * l.Wo)
    pr[nc * H * W + argIdx] += pg[i]


method forward*(l: MaxPoolLayer,x: Tensor): Tensor = forwardMaxPool(l,x)
method backward*(l: MaxPoolLayer,gy: Tensor): Tensor = backwardMaxPool(l,gy)
