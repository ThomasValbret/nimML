## BatchNorm1D over feature dim C for inputs [N, C] (eval uses running stats).
import std/math
import ../../core/[alloc, tensor]
import ../layer

type
  BatchNorm1DLayer* = ref object of Layer
    numFeatures*: int
    eps*: float32
    momentum*: float32
    gamma*, beta*: Tensor
    runningMean*, runningVar*: Tensor
    cacheXhat, cacheInvStd: Tensor
    cacheN: int

proc batchNorm1d*(numFeatures: int, eps = 1e-5, momentum = 0.1,
                  name = "batchNorm1d"): BatchNorm1DLayer =
  if numFeatures <= 0:
    raise newException(ValueError, "batchNorm1d: numFeatures must be positive")
  result = BatchNorm1DLayer(name: name, training: true,
    numFeatures: numFeatures, eps: float32(eps), momentum: float32(momentum))
  result.gamma = ones([numFeatures])
  result.beta = zeros([numFeatures])
  result.runningMean = zeros([numFeatures])
  result.runningVar = ones([numFeatures])
  result.params = @[result.gamma, result.beta]
  result.grads = @[zeros([numFeatures]), zeros([numFeatures])]

method forward*(l: BatchNorm1DLayer, x: Tensor): Tensor =
  doAssert x.shape.len == 2 and x.shape[1] == l.numFeatures
  let N = x.shape[0]
  let C = l.numFeatures
  doAssert N > 0
  let xc = x.contiguous
  result = empty(x.shape)
  let px = xc.basePtr
  let pr = result.basePtr
  if l.training:
    l.cacheXhat = empty(x.shape)
    l.cacheInvStd = empty([C])
    l.cacheN = N
    let pxh = l.cacheXhat.basePtr
    let piv = l.cacheInvStd.basePtr
    for c in 0..<C:
      var m: float64 = 0
      for n in 0..<N: m += float64(px[n * C + c])
      m /= float64(N)
      var v: float64 = 0
      for n in 0..<N:
        let d = float64(px[n * C + c]) - m
        v += d * d
      v /= float64(N)
      let inv = 1.0 / sqrt(v + float64(l.eps))
      piv[c] = Scalar(inv)
      let mom = float64(l.momentum)
      l.runningMean.basePtr[c] = Scalar((1.0 - mom) * float64(l.runningMean.basePtr[c]) + mom * m)
      l.runningVar.basePtr[c] = Scalar((1.0 - mom) * float64(l.runningVar.basePtr[c]) + mom * v)
      for n in 0..<N:
        let xh = (float64(px[n * C + c]) - m) * inv
        pxh[n * C + c] = Scalar(xh)
        pr[n * C + c] = Scalar(xh) * l.gamma.basePtr[c] + l.beta.basePtr[c]
  else:
    for c in 0..<C:
      let m = float64(l.runningMean.basePtr[c])
      let inv = 1.0 / sqrt(float64(l.runningVar.basePtr[c]) + float64(l.eps))
      for n in 0..<N:
        let xh = (float64(px[n * C + c]) - m) * inv
        pr[n * C + c] = Scalar(xh) * l.gamma.basePtr[c] + l.beta.basePtr[c]

method backward*(l: BatchNorm1DLayer, gy: Tensor): Tensor =
  doAssert l.cacheXhat != nil and gy.shape == l.cacheXhat.shape
  let N = l.cacheN
  let C = l.numFeatures
  let gc = gy.contiguous
  result = empty(gy.shape)
  let pg = gc.basePtr
  let pxh = l.cacheXhat.basePtr
  let piv = l.cacheInvStd.basePtr
  let pdx = result.basePtr
  for c in 0..<C:
    var sumDy: float64 = 0
    var sumDyXh: float64 = 0
    for n in 0..<N:
      let dy = float64(pg[n * C + c])
      let xh = float64(pxh[n * C + c])
      sumDy += dy
      sumDyXh += dy * xh
      l.grads[0].basePtr[c] += Scalar(dy * xh)
      l.grads[1].basePtr[c] += Scalar(dy)
    let inv = float64(piv[c])
    let gamma = float64(l.gamma.basePtr[c])
    for n in 0..<N:
      let dy = float64(pg[n * C + c])
      let xh = float64(pxh[n * C + c])
      # dL/dx = (gamma * inv / N) * (N*dy - sumDy - xh*sumDyXh)
      pdx[n * C + c] = Scalar(gamma * inv / float64(N) *
        (float64(N) * dy - sumDy - xh * sumDyXh))
  l.cacheXhat = nil
  l.cacheInvStd = nil
