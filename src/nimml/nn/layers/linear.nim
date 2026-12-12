import std/math
import ../../core/[alloc,tensor,autograd]
import ../../data/rng
import ../../ops/[elementwise,gemm,linalg,functional]
import ../layer
import ./initialization

type
  DenseLayer* = ref object of Layer
    W*, b*: Tensor
    cacheX: Tensor

# ============================================================ Dense
proc dense*(inF, outF: int, name = ""): DenseLayer =
  result = DenseLayer(name: name, training: true)
  result.W = paramInit([inF, outF], "he")
  result.b = zeros([outF])
  result.params = @[result.W, result.b]
  result.grads = @[zeros([inF, outF]), zeros([outF])]

proc forwardDense(l: DenseLayer, x: Tensor): Tensor =
  l.cacheX = x
  # y = xW + b  (manuel : pas de graphe autograd sur params)
  result = zeros([x.shape[0], l.W.shape[1]])
  matmul(result, x, l.W)
  let pb = l.b.basePtr
  let pr = result.basePtr
  let outF = l.W.shape[1]
  for i in 0..<x.shape[0]:
    for j in 0..<outF:
      pr[i * outF + j] += pb[j]

proc backwardDense(l: DenseLayer, gy: Tensor): Tensor =
  let x = l.cacheX
  var xT = empty([x.shape[1], x.shape[0]])
  transpose2D(xT, x)
  matmulAccum(l.grads[0], xT, gy)
  let gb = l.grads[1]
  for i in 0..<gy.shape[0]:
    let rp = i * gy.shape[1]
    for j in 0..<gy.shape[1]:
      gb.basePtr[j] += gy.basePtr[rp + j]
  # gx dim = inF = W.shape[0] (correctif revue)
  var gx = zeros([x.shape[0], l.W.shape[0]])
  matmulBA(gx, gy, l.W)
  gx


method forward*(l: DenseLayer,x: Tensor): Tensor = forwardDense(l,x)
method backward*(l: DenseLayer,gy: Tensor): Tensor = backwardDense(l,gy)
