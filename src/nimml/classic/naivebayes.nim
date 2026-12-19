## GaussianNB : log-posterior vectorisé par classe (axpy/scale SIMD).
import std/[math, algorithm]
import ../core/[alloc, tensor]
import ../ops/simd

const Log2Pi = 1.8378770664093453'f32   # log(2π)

type
  GaussianNB* = object
    classes*: seq[int]
    mean*, varr*: Tensor      # [C, D]
    logPrior*: seq[float64]
    smoothing*: float32

proc fitGaussianNB*(X, y: Tensor, smoothing = 1e-9'f32): GaussianNB =
  doAssert X.shape.len == 2 and y.shape[0] == X.shape[0]
  let N = X.shape[0]
  let D = X.shape[1]
  var cset: seq[int] = @[]
  let strideY = y.numel div N
  for i in 0..<N:
    let c = int(y.basePtr[i * strideY])
    if c notin cset: cset.add(c)
  cset.sort()
  result.classes = cset
  let C = cset.len
  doAssert C >= 1
  result.mean = zeros([C, D])
  result.varr = zeros([C, D])
  result.logPrior = newSeq[float64](C)
  result.smoothing = smoothing
  var counts = newSeq[int](C)
  let classIdx = cset
  for i in 0..<N:
    let lab = int(y.basePtr[i * strideY])
    var ci = 0
    while classIdx[ci] != lab: inc ci
    inc counts[ci]
    axpyPS(offsetPtr(result.mean.basePtr, ci * D),
           offsetPtr(X.basePtr, i * D), 1.0'f32, D)
  for ci in 0..<C:
    # classe absente : prior très bas, variance = smoothing
    if counts[ci] == 0:
      result.logPrior[ci] = ln(1e-12)
      let pv = offsetPtr(result.varr.basePtr, ci * D)
      for j in 0..<D: pv[j] = smoothing
      continue
    let inv = 1.0'f32 / Scalar(counts[ci])
    scalePS(offsetPtr(result.mean.basePtr, ci * D),
            offsetPtr(result.mean.basePtr, ci * D), inv, D)
    result.logPrior[ci] = ln(float64(counts[ci]) / float64(N))
  for i in 0..<N:
    let lab = int(y.basePtr[i * strideY])
    var ci = 0
    while classIdx[ci] != lab: inc ci
    let pm = offsetPtr(result.mean.basePtr, ci * D)
    let pv = offsetPtr(result.varr.basePtr, ci * D)
    let px = offsetPtr(X.basePtr, i * D)
    for j in 0..<D:
      let d = px[j] - pm[j]
      pv[j] += d * d
  for ci in 0..<C:
    if counts[ci] == 0: continue
    let inv = 1.0'f32 / Scalar(max(1, counts[ci] - 1))
    let pv = offsetPtr(result.varr.basePtr, ci * D)
    for j in 0..<D:
      pv[j] = pv[j] * inv + smoothing
      if pv[j] < smoothing: pv[j] = smoothing  # variance nulle → smoothing

proc predictGaussianNB*(m: GaussianNB, X: Tensor): Tensor =
  if X==nil or X.shape.len!=2 or m.mean==nil or m.varr==nil or m.classes.len<1 or
     m.mean.shape!= @[m.classes.len,X.shape[1]] or m.varr.shape!=m.mean.shape or
     m.logPrior.len!=m.classes.len:
    raise newException(ValueError,"Gaussian NB feature mismatch")
  let X=X.contiguous; let mean=m.mean.contiguous; let variance=m.varr.contiguous
  let N = X.shape[0]
  let D = X.shape[1]
  let C = m.classes.len
  result = zeros([N, 1])
  let pr = result.basePtr
  let px = X.basePtr
  for i in 0..<N:
    var bestC = 0
    var bestScore = -Inf
    for ci in 0..<C:
      var score = m.logPrior[ci]
      let pm = offsetPtr(mean.basePtr, ci * D)
      let pv = offsetPtr(variance.basePtr, ci * D)
      for j in 0..<D:
        let vj = max(pv[j], m.smoothing)
        let d = px[i * D + j] - pm[j]
        score -= 0.5 * float64(Log2Pi + ln(vj) + d * d / vj)
      if score > bestScore: bestScore = score; bestC = ci
    pr[i] = Scalar(m.classes[bestC])
