## Pertes : valeur scalaire + gradient explicite dL/dŷ.
import std/math
import ../core/[alloc, tensor, autograd]
import ../parallel/pool
import ./elementwise

const Eps32* = 1e-7'f32
const NegBig = -1e30'f32

proc softmax*(z: Tensor): Tensor =
  doAssert z.shape.len == 2, "softmax: tenseur [N, C]"
  let N = z.shape[0]; let C = z.shape[1]
  result = empty([N, C])
  let pz = z.basePtr; let pr = result.basePtr
  parallelForChunks(N, proc(t0, t1: int) {.gcsafe.} =
    for i in t0..<t1:
      var m = NegBig
      for j in 0..<C:
        let v = pz[i*C + j]
        if v > m: m = v
      var s: Scalar = 0
      for j in 0..<C:
        let e = Scalar(exp(float(pz[i*C + j] - m)))
        pr[i*C + j] = e
        s += e
      let inv = 1.0'f32 / s
      for j in 0..<C: pr[i*C + j] *= inv)

proc logSoftmax*(z: Tensor): Tensor =
  doAssert z.shape.len == 2
  let N = z.shape[0]; let C = z.shape[1]
  result = empty([N, C])
  let pz = z.basePtr; let pr = result.basePtr
  parallelForChunks(N, proc(t0, t1: int) {.gcsafe.} =
    for i in t0..<t1:
      var m = NegBig
      for j in 0..<C:
        let v = pz[i*C + j]
        if v > m: m = v
      var s: Scalar = 0
      for j in 0..<C: s += Scalar(exp(float(pz[i*C + j] - m)))
      let lse = Scalar(ln(float(s))) + m
      for j in 0..<C: pr[i*C + j] = pz[i*C + j] - lse)

proc oneHot*(labels: seq[int], numClasses: int): Tensor =
  result = zeros([labels.len, numClasses])
  for i, c in labels:
    doAssert c >= 0 and c < numClasses
    result.basePtr[i * numClasses + c] = 1.0

proc mseGrad*(pred, target: Tensor): Tensor =
  doAssert pred.shape == target.shape
  let n = pred.numel
  result = empty(pred.shape)
  let c = 2.0'f32 / Scalar(n)
  let pp = pred.basePtr; let pt = target.basePtr; let pr = result.basePtr
  parallelFor(n, proc(t0, t1: int) {.gcsafe.} =
    for i in t0..<t1: pr[i] = c * (pp[i] - pt[i]))

proc bceGrad*(p, y: Tensor): Tensor =
  doAssert p.shape == y.shape
  let n = p.numel
  result = empty(p.shape)
  let c = 1.0'f32 / Scalar(n)
  let pp = p.basePtr; let py = y.basePtr; let pr = result.basePtr
  for i in 0..<n:
    let pi = clamp(pp[i], Eps32, 1.0'f32 - Eps32)
    pr[i] = c * ((pi - py[i]) / (pi * (1.0'f32 - pi)))

proc bceLogitsGrad*(z, y: Tensor): Tensor =
  doAssert z.shape == y.shape
  let n = z.numel
  result = empty(z.shape)
  let c = 1.0'f32 / Scalar(n)
  let pz = z.basePtr; let py = y.basePtr; let pr = result.basePtr
  for i in 0..<n:
    let s = 1.0'f32 / (1.0'f32 + Scalar(exp(-float(pz[i]))))
    pr[i] = c * (s - py[i])

proc cceGrad*(logits: Tensor, labels: seq[int]): Tensor =
  doAssert logits.shape.len == 2 and labels.len == logits.shape[0]
  let N = logits.shape[0]; let C = logits.shape[1]
  result = empty(logits.shape)
  let sm = softmax(logits)
  let nrm = 1.0'f32 / Scalar(N)
  copyMem(result.basePtr, sm.basePtr, result.numel * sizeof(Scalar))
  for i in 0..<N:
    doAssert labels[i] >= 0 and labels[i] < C
    result.basePtr[i*C + labels[i]] -= 1.0
    for j in 0..<C: result.basePtr[i*C + j] *= nrm

proc focalGrad*(logits: Tensor, labels: seq[int], gamma = 2.0'f32,
                alpha = 1.0'f32): Tensor =
  doAssert logits.shape.len == 2 and labels.len == logits.shape[0]
  let N = logits.shape[0]; let C = logits.shape[1]
  let sm = softmax(logits)
  result = empty(logits.shape)
  let nrm = alpha / Scalar(N)
  for i in 0..<N:
    let c = labels[i]
    let pt = max(sm.basePtr[i*C + c], 1e-7'f32)
    let a = 1.0'f32 - pt
    let fact = gamma * Scalar(pow(float(a), float(gamma) - 1.0)) * Scalar(ln(float(pt))) -
               Scalar(pow(float(a), float(gamma))) / pt
    let coef = nrm * fact * pt
    for j in 0..<C:
      let delta: Scalar = if j == c: 1.0'f32 else: 0.0'f32
      result.basePtr[i*C + j] = coef * (delta - sm.basePtr[i*C + j])

proc mseLoss*(pred, target: Tensor): Tensor =
  doAssert pred.shape == target.shape
  let n = pred.numel
  var acc: float64 = 0
  for i in 0..<n:
    let d = float64(pred.basePtr[i] - target.basePtr[i])
    acc += d * d
  result = full([1], Scalar(acc / float64(n)))
  if isGradEnabled() and pred.requiresGrad:
    let pp = pred; let tt = target
    makeParallelOp(result, @[pred], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var d = mseGrad(pp, tt)
      if g.basePtr[0] != 1.0'f32: d.scaleInPlace(d, g.basePtr[0])
      emit(pp, d), extraReads = @[tt])

proc bceLoss*(p, y: Tensor): Tensor =
  doAssert p.shape == y.shape
  let n = p.numel
  var acc: float64 = 0
  for i in 0..<n:
    let pi = float64(clamp(p.basePtr[i], Eps32, 1.0'f32 - Eps32))
    let yi = float64(y.basePtr[i])
    acc -= yi * ln(pi) + (1.0 - yi) * ln(1.0 - pi)
  result = full([1], Scalar(acc / float64(n)))
  if isGradEnabled() and p.requiresGrad:
    let pp = p; let tt = y
    makeParallelOp(result, @[p], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var d = bceGrad(pp, tt)
      if g.basePtr[0] != 1.0'f32: d.scaleInPlace(d, g.basePtr[0])
      emit(pp, d), extraReads = @[tt])

proc bceLogitsLoss*(z, y: Tensor): Tensor =
  doAssert z.shape == y.shape
  let n = z.numel
  var acc: float64 = 0
  for i in 0..<n:
    let zi = float64(z.basePtr[i]); let yi = float64(y.basePtr[i])
    acc += max(zi, 0.0) - zi * yi + ln(1.0 + exp(-abs(zi)))
  result = full([1], Scalar(acc / float64(n)))
  if isGradEnabled() and z.requiresGrad:
    let zz = z; let tt = y
    makeParallelOp(result, @[z], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var d = bceLogitsGrad(zz, tt)
      if g.basePtr[0] != 1.0'f32: d.scaleInPlace(d, g.basePtr[0])
      emit(zz, d), extraReads = @[tt])

proc cceLoss*(logits: Tensor, labels: seq[int]): Tensor =
  doAssert logits.shape.len == 2 and labels.len == logits.shape[0]
  let N = logits.shape[0]; let C = logits.shape[1]
  let ls = logSoftmax(logits)
  var acc: float64 = 0
  for i in 0..<N:
    doAssert labels[i] >= 0 and labels[i] < C
    acc -= float64(ls.basePtr[i*C + labels[i]])
  result = full([1], Scalar(acc / float64(N)))
  if isGradEnabled() and logits.requiresGrad:
    let lz = logits; let lab = labels
    makeParallelOp(result, @[logits], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var d = cceGrad(lz, lab)
      if g.basePtr[0] != 1.0'f32: d.scaleInPlace(d, g.basePtr[0])
      emit(lz, d))

proc focalLoss*(logits: Tensor, labels: seq[int],
                gamma = 2.0'f32, alpha = 1.0'f32): Tensor =
  doAssert logits.shape.len == 2 and labels.len == logits.shape[0]
  let N = logits.shape[0]; let C = logits.shape[1]
  let sm = softmax(logits)
  var acc: float64 = 0
  for i in 0..<N:
    let c = labels[i]
    let pt = float64(max(sm.basePtr[i*C + c], 1e-7'f32))
    acc -= float64(alpha) * pow(1.0 - pt, float64(gamma)) * ln(pt)
  result = full([1], Scalar(acc / float64(N)))
  if isGradEnabled() and logits.requiresGrad:
    let lz = logits; let lab = labels; let g0 = gamma; let a0 = alpha
    makeParallelOp(result, @[logits], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var d = focalGrad(lz, lab, g0, a0)
      if g.basePtr[0] != 1.0'f32: d.scaleInPlace(d, g.basePtr[0])
      emit(lz, d))

proc accuracy*(logits: Tensor, labels: seq[int]): float =
  doAssert logits.shape.len == 2 and labels.len == logits.shape[0]
  let N = logits.shape[0]; let C = logits.shape[1]
  var ok = 0
  for i in 0..<N:
    var best = 0; var bv = logits.basePtr[i*C]
    for j in 1..<C:
      let v = logits.basePtr[i*C + j]
      if v > bv: bv = v; best = j
    if best == labels[i]: inc ok
  float(ok) / float(N)
