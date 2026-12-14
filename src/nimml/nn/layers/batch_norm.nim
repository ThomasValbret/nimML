## BatchNorm1D ([N,C]) et BatchNorm2D NCHW ([N,C,H,W]) — stats courantes en eval.
import std/math
import ../../core/[alloc, tensor]
import ../../parallel/pool
import ../layer

type
  BatchNorm1DCtx* = ref object of LayerCtx
    cacheXhat*, cacheInvStd*: Tensor
    cacheN*: int

  BatchNorm1DLayer* = ref object of Layer
    numFeatures*: int
    eps*: float32
    momentum*: float32
    gamma*, beta*: Tensor
    runningMean*, runningVar*: Tensor

  BatchNorm2DCtx* = ref object of LayerCtx
    cacheXhat*, cacheInvStd*: Tensor
    cacheHW*: int
    cacheN*: int

  BatchNorm2DLayer* = ref object of Layer
    ## Normalisation par canal sur [N, C, H, W].
    numFeatures*: int
    eps*: float32
    momentum*: float32
    gamma*, beta*: Tensor
    runningMean*, runningVar*: Tensor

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

proc forwardBatchNorm1dCtx(l: BatchNorm1DLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  doAssert x.shape.len == 2 and x.shape[1] == l.numFeatures
  let N = x.shape[0]
  let C = l.numFeatures
  doAssert N > 0
  let xc = x.contiguous
  var y = empty(x.shape)
  let px = xc.basePtr
  let pr = y.basePtr
  if l.training:
    let cacheXhat = empty(x.shape)
    let cacheInvStd = empty([C])
    let pxh = cacheXhat.basePtr
    let piv = cacheInvStd.basePtr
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
    return (y, LayerCtx(BatchNorm1DCtx(cacheXhat: cacheXhat, cacheInvStd: cacheInvStd, cacheN: N)))
  else:
    for c in 0..<C:
      let m = float64(l.runningMean.basePtr[c])
      let inv = 1.0 / sqrt(float64(l.runningVar.basePtr[c]) + float64(l.eps))
      for n in 0..<N:
        let xh = (float64(px[n * C + c]) - m) * inv
        pr[n * C + c] = Scalar(xh) * l.gamma.basePtr[c] + l.beta.basePtr[c]
    (y, LayerCtx(BatchNorm1DCtx(cacheXhat: nil, cacheInvStd: nil, cacheN: N)))

proc backwardBatchNorm1dCtx(l: BatchNorm1DLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  let c = BatchNorm1DCtx(ctx)
  doAssert c.cacheXhat != nil and gy.shape == c.cacheXhat.shape
  let N = c.cacheN
  let C = l.numFeatures
  let gc = gy.contiguous
  result = empty(gy.shape)
  let pg = gc.basePtr
  let pxh = c.cacheXhat.basePtr
  let piv = c.cacheInvStd.basePtr
  let pdx = result.basePtr
  for ch in 0..<C:
    var sumDy: float64 = 0
    var sumDyXh: float64 = 0
    for n in 0..<N:
      let dy = float64(pg[n * C + ch])
      let xh = float64(pxh[n * C + ch])
      sumDy += dy
      sumDyXh += dy * xh
      l.grads[0].basePtr[ch] += Scalar(dy * xh)
      l.grads[1].basePtr[ch] += Scalar(dy)
    let inv = float64(piv[ch])
    let gamma = float64(l.gamma.basePtr[ch])
    for n in 0..<N:
      let dy = float64(pg[n * C + ch])
      let xh = float64(pxh[n * C + ch])
      pdx[n * C + ch] = Scalar(gamma * inv / float64(N) *
        (float64(N) * dy - sumDy - xh * sumDyXh))

method forwardCtx*(l: BatchNorm1DLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardBatchNorm1dCtx(l, x)

method backwardCtx*(l: BatchNorm1DLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardBatchNorm1dCtx(l, ctx, gy)

method forward*(l: BatchNorm1DLayer, x: Tensor): Tensor =
  let pair = forwardBatchNorm1dCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: BatchNorm1DLayer, gy: Tensor): Tensor =
  backwardBatchNorm1dCtx(l, takeRunCtx(l), gy)

# ============================================================ BatchNorm2D

proc batchNorm2d*(numFeatures: int, eps = 1e-5, momentum = 0.1,
                  name = "batchNorm2d"): BatchNorm2DLayer =
  if numFeatures <= 0:
    raise newException(ValueError, "batchNorm2d: numFeatures must be positive")
  result = BatchNorm2DLayer(name: name, training: true,
    numFeatures: numFeatures, eps: float32(eps), momentum: float32(momentum))
  result.gamma = ones([numFeatures])
  result.beta = zeros([numFeatures])
  result.runningMean = zeros([numFeatures])
  result.runningVar = ones([numFeatures])
  result.params = @[result.gamma, result.beta]
  result.grads = @[zeros([numFeatures]), zeros([numFeatures])]

proc forwardBatchNorm2dCtx(l: BatchNorm2DLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  doAssert x.shape.len == 4 and x.shape[1] == l.numFeatures
  let N = x.shape[0]
  let C = l.numFeatures
  let H = x.shape[2]
  let W = x.shape[3]
  let HW = H * W
  doAssert N > 0 and HW > 0
  let xc = x.contiguous
  var y = empty(x.shape)
  let px = xc.basePtr
  let pr = y.basePtr
  let msize = N * HW
  if l.training:
    let cacheXhat = empty(x.shape)
    let cacheInvStd = empty([C])
    let pxh = cacheXhat.basePtr
    let piv = cacheInvStd.basePtr
    parallelForChunks(C, proc(t0, t1: int) {.gcsafe.} =
      for c in t0..<t1:
        var m: float64 = 0
        for n in 0..<N:
          let base = ((n * C + c) * H) * W
          for i in 0..<HW:
            m += float64(px[base + i])
        m /= float64(msize)
        var v: float64 = 0
        for n in 0..<N:
          let base = ((n * C + c) * H) * W
          for i in 0..<HW:
            let d = float64(px[base + i]) - m
            v += d * d
        v /= float64(msize)
        let inv = 1.0 / sqrt(v + float64(l.eps))
        piv[c] = Scalar(inv)
        let mom = float64(l.momentum)
        l.runningMean.basePtr[c] = Scalar((1.0 - mom) * float64(l.runningMean.basePtr[c]) + mom * m)
        l.runningVar.basePtr[c] = Scalar((1.0 - mom) * float64(l.runningVar.basePtr[c]) + mom * v)
        let g = float64(l.gamma.basePtr[c])
        let b = float64(l.beta.basePtr[c])
        for n in 0..<N:
          let base = ((n * C + c) * H) * W
          for i in 0..<HW:
            let xh = (float64(px[base + i]) - m) * inv
            pxh[base + i] = Scalar(xh)
            pr[base + i] = Scalar(xh * g + b)
    )
    return (y, LayerCtx(BatchNorm2DCtx(cacheXhat: cacheXhat, cacheInvStd: cacheInvStd,
                                       cacheHW: HW, cacheN: N)))
  else:
    parallelForChunks(C, proc(t0, t1: int) {.gcsafe.} =
      for c in t0..<t1:
        let m = float64(l.runningMean.basePtr[c])
        let inv = 1.0 / sqrt(float64(l.runningVar.basePtr[c]) + float64(l.eps))
        let g = float64(l.gamma.basePtr[c])
        let b = float64(l.beta.basePtr[c])
        for n in 0..<N:
          let base = ((n * C + c) * H) * W
          for i in 0..<HW:
            let xh = (float64(px[base + i]) - m) * inv
            pr[base + i] = Scalar(xh * g + b)
    )
    (y, LayerCtx(BatchNorm2DCtx(cacheXhat: nil, cacheInvStd: nil, cacheHW: HW, cacheN: N)))

proc backwardBatchNorm2dCtx(l: BatchNorm2DLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  let c = BatchNorm2DCtx(ctx)
  doAssert c.cacheXhat != nil and gy.shape == c.cacheXhat.shape
  let N = c.cacheN
  let C = l.numFeatures
  let H = gy.shape[2]
  let W = gy.shape[3]
  let HW = c.cacheHW
  let msize = N * HW
  let gc = gy.contiguous
  result = empty(gy.shape)
  let pg = gc.basePtr
  let pxh = c.cacheXhat.basePtr
  let piv = c.cacheInvStd.basePtr
  let pdx = result.basePtr
  parallelForChunks(C, proc(t0, t1: int) {.gcsafe.} =
    for ch in t0..<t1:
      var sumDy: float64 = 0
      var sumDyXh: float64 = 0
      for n in 0..<N:
        let base = ((n * C + ch) * H) * W
        for i in 0..<HW:
          let dy = float64(pg[base + i])
          let xh = float64(pxh[base + i])
          sumDy += dy
          sumDyXh += dy * xh
          l.grads[0].basePtr[ch] += Scalar(dy * xh)
          l.grads[1].basePtr[ch] += Scalar(dy)
      let inv = float64(piv[ch])
      let gamma = float64(l.gamma.basePtr[ch])
      let scale = gamma * inv / float64(msize)
      for n in 0..<N:
        let base = ((n * C + ch) * H) * W
        for i in 0..<HW:
          let dy = float64(pg[base + i])
          let xh = float64(pxh[base + i])
          pdx[base + i] = Scalar(scale *
            (float64(msize) * dy - sumDy - xh * sumDyXh))
  )

method forwardCtx*(l: BatchNorm2DLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardBatchNorm2dCtx(l, x)

method backwardCtx*(l: BatchNorm2DLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardBatchNorm2dCtx(l, ctx, gy)

method forward*(l: BatchNorm2DLayer, x: Tensor): Tensor =
  let pair = forwardBatchNorm2dCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: BatchNorm2DLayer, gy: Tensor): Tensor =
  backwardBatchNorm2dCtx(l, takeRunCtx(l), gy)
