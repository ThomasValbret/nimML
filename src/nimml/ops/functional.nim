## Opérations différentiables (forward trace + backward).
import ../core/[alloc, tensor, autograd]
import ./[elementwise, reduce, gemm, linalg]

proc sigmoid*(x: Tensor): Tensor =
  result = empty(x.shape); result.copyInto(x)
  sigmoidInPlace(result)
  if isGradEnabled() and x.requiresGrad:
    let xx = x; let r = result
    makeParallelOp(result, @[x], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var dx = empty(g.shape)
      for i in 0..<g.numel:
        let y = r.basePtr[i]
        dx.basePtr[i] = g.basePtr[i] * y * (1.0 - y)
      emit(xx, dx))

proc tanh*(x: Tensor): Tensor =
  result = empty(x.shape); result.copyInto(x)
  tanhInPlace(result)
  if isGradEnabled() and x.requiresGrad:
    let xx = x; let r = result
    makeParallelOp(result, @[x], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var dx = empty(g.shape)
      for i in 0..<g.numel:
        let y = r.basePtr[i]
        dx.basePtr[i] = g.basePtr[i] * (1.0 - y * y)
      emit(xx, dx))

proc relu*(x: Tensor): Tensor =
  result = empty(x.shape); result.copyInto(x)
  reluInPlace(result)
  if isGradEnabled() and x.requiresGrad:
    let xx = x; let r = result
    makeParallelOp(result, @[x], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var dx = empty(g.shape)
      for i in 0..<g.numel:
        dx.basePtr[i] = if r.basePtr[i] > 0.0: g.basePtr[i] else: 0.0
      emit(xx, dx))

proc exp*(x: Tensor): Tensor =
  result = empty(x.shape); result.copyInto(x); expInPlace(result)
  if isGradEnabled() and x.requiresGrad:
    let xx = x; let r = result
    makeParallelOp(result, @[x], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var dx = empty(g.shape)
      for i in 0..<g.numel: dx.basePtr[i] = g.basePtr[i] * r.basePtr[i]
      emit(xx, dx))

proc log*(x: Tensor): Tensor =
  result = empty(x.shape); result.copyInto(x); logInPlace(result)
  if isGradEnabled() and x.requiresGrad:
    let xx = x
    makeParallelOp(result, @[x], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var dx = empty(g.shape)
      for i in 0..<g.numel: dx.basePtr[i] = g.basePtr[i] / xx.basePtr[i]
      emit(xx, dx))

proc sumT*(t: Tensor): Tensor =
  let s = t.sum()
  result = full([1], s)
  if isGradEnabled() and t.requiresGrad:
    let tt = t; let shape = t.shape
    makeParallelOp(result, @[t], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var gt = empty(shape)
      gt.fill(g.basePtr[0])
      emit(tt, gt))

proc meanT*(t: Tensor): Tensor =
  let m = t.mean()
  result = full([1], m)
  if isGradEnabled() and t.requiresGrad:
    let tt = t; let shape = t.shape; let inv = 1.0 / Scalar(t.numel)
    makeParallelOp(result, @[t], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var gt = empty(shape)
      gt.fill(g.basePtr[0] * inv)
      emit(tt, gt))

proc transposeT*(x: Tensor): Tensor =
  doAssert x.shape.len == 2
  result = empty([x.shape[1], x.shape[0]])
  transpose2D(result, x)
  if isGradEnabled() and x.requiresGrad:
    let xx = x
    makeParallelOp(result, @[x], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var gt = empty([g.shape[1], g.shape[0]])
      transpose2D(gt, g)
      emit(xx, gt))

proc reshapeT*(x: Tensor, shape: openArray[int]): Tensor =
  doAssert x.numel == numel(shape)
  result = empty(@shape)
  result.copyInto(x)
  if isGradEnabled() and x.requiresGrad:
    let xx = x; let orig = x.shape
    makeParallelOp(result, @[x], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      var gt = empty(orig)
      gt.copyInto(g)
      emit(xx, gt))

proc mm*(a, b: Tensor): Tensor =
  doAssert a.shape.len == 2 and b.shape.len == 2 and a.shape[1] == b.shape[0]
  result = zeros([a.shape[0], b.shape[1]])
  matmul(result, a, b)
  if isGradEnabled() and (a.requiresGrad or b.requiresGrad):
    let aa = a; let bb = b
    makeParallelOp(result, @[a, b], proc(g: Tensor; emit: GradEmitter) {.gcsafe.} =
      if aa.requiresGrad:
        var ga = zeros([aa.shape[0], aa.shape[1]])
        matmulBA(ga, g, bb)
        emit(aa, ga)
      if bb.requiresGrad:
        var gb = zeros([bb.shape[0], bb.shape[1]])
        var aT = empty([aa.shape[1], aa.shape[0]])
        transpose2D(aT, aa)
        matmul(gb, aT, g)
        emit(bb, gb), work = 2.0 * float64(a.shape[0]) * float64(a.shape[1]) * float64(b.shape[1]))
