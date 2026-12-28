## Sécurité Tensor : géométrie, vues Autograd, états hostiles.
import std/math
import nimml

const Eps = 1e-3
const RelTol = 3e-3

proc approx(a, b: float; eps = RelTol): bool =
  abs(a - b) <= eps * max(1.0, max(abs(a), abs(b)))

proc numericGrad(f: proc(x: Tensor): Tensor; x: Tensor; i: int; eps: float): float64 =
  let p = x.basePtr
  let old = p[i]
  p[i] = old + Scalar(eps)
  let yp = f(x).basePtr[0].float64
  p[i] = old - Scalar(eps)
  let ym = f(x).basePtr[0].float64
  p[i] = old
  (yp - ym) / (2.0 * eps)

proc gradCheck(name: string; f: proc(x: Tensor): Tensor; x: Tensor): bool =
  x.requiresGrad = true
  zeroGrad(x)
  let y = f(x)
  doAssert y.numel == 1
  doAssert y.requiresGrad
  backward(y)
  let g = x.grad
  doAssert g != nil
  result = true
  for i in 0..<x.numel:
    let ana = g.basePtr[i].float64
    let num = numericGrad(f, x, i, Eps)
    if not approx(num, ana):
      echo "FAIL ", name, " [", i, "] numeric=", num, " analytic=", ana
      result = false
      break
  if result: echo "OK ", name

block hostile_geometry:
  ## Buffer trop petit pour la métadonnée déclarée.
  let bad = unsafeTensor(newBuffer(2), [10, 10], [10, 1], 0)
  var raised = false
  try:
    checkTensor(bad)
  except TensorError:
    raised = true
  doAssert raised

  var raised2 = false
  try:
    discard bad.reshape([5, 20])
  except TensorError:
    raised2 = true
  doAssert raised2

  var raised3 = false
  try:
    discard zeros([2, 2]).slice(0, -1, 1)
  except TensorError:
    raised3 = true
  doAssert raised3

  var raised4 = false
  try:
    discard zeros([2, 2]).slice(5, 0, 1)
  except TensorError:
    raised4 = true
  doAssert raised4

  ## Offset négatif.
  let neg = unsafeTensor(newBuffer(4), [2, 2], [2, 1], -1)
  var raised5 = false
  try:
    checkTensor(neg)
  except TensorError:
    raised5 = true
  doAssert raised5

block view_autograd_transpose_reshape:
  var x = full([2, 3], 0.3)
  doAssert gradCheck("transpose->sum",
    proc(t: Tensor): Tensor = sumT(t.transpose), x)

  var y = full([2, 3], 0.4)
  doAssert gradCheck("reshape->sum",
    proc(t: Tensor): Tensor = sumT(t.reshape([3, 2])), y)

  var z = full([2, 3], 0.2)
  doAssert gradCheck("transpose->reshape->sum",
    proc(t: Tensor): Tensor = sumT(t.transpose.contiguous.reshape([3, 2])), z)

block view_autograd_slice:
  var x = full([4, 3], 0.5)
  doAssert gradCheck("slice->sum",
    proc(t: Tensor): Tensor = sumT(t.slice(0, 1, 3)), x)

block view_autograd_broadcast:
  var x = full([1, 3], 0.6)
  doAssert gradCheck("broadcastTo->sum",
    proc(t: Tensor): Tensor = sumT(t.broadcastTo([4, 3])), x)

block views_on_views:
  var x = full([2, 4], 0.25)
  doAssert gradCheck("slice->transpose->sum",
    proc(t: Tensor): Tensor =
      sumT(t.slice(1, 1, 3).transpose), x)

block shared_weight_views:
  ## Deux vues du même poids : les grads s'accumulent.
  var w = full([2, 2], 0.5)
  w.requiresGrad = true
  let a = w.transpose
  let b = w.reshape([4])
  let loss = sumT(add(a.contiguous.reshape([4]), b))
  backward(loss)
  doAssert w.grad != nil
  for i in 0..<w.numel:
    ## loss = sum(W^T reshaped + W reshaped) = 2 * sum(W)
    doAssert approx(w.grad.basePtr[i].float64, 2.0), $w.grad.basePtr[i]
  echo "OK shared_weight_views"

block nograd_strips_view_tracking:
  var x = full([2, 2], 1.0)
  x.requiresGrad = true
  noGrad:
    let v = x.transpose
    doAssert not v.requiresGrad
  let v2 = x.transpose
  doAssert v2.requiresGrad
  echo "OK nograd_view"

block detach_validates:
  let t = zeros([3, 3])
  let d = detach(t)
  doAssert not d.requiresGrad
  doAssert sameBuffer(d, t)
  echo "OK detach_validates"


template expectTensorError(body: untyped) =
  block:
    var rejected = false
    try:
      body
    except TensorError:
      rejected = true
    doAssert rejected

block broadcast_shape_contract:
  doAssert broadcastShapes([2, 1, 3], [4, 3]) == @[2, 4, 3]
  doAssert broadcastShapes([0, 3], [1, 3]) == @[0, 3]
  doAssert broadcastShapes([1, 3], [0, 3]) == @[0, 3]
  expectTensorError:
    discard broadcastShapes([2, 3], [4, 3])
  expectTensorError:
    discard broadcastShapes([-1, 3], [1, 3])
  expectTensorError:
    discard broadcastShapes([1, 3], [-1, 3])
  expectTensorError:
    discard add(ones([2, 3]), ones([4, 3]))

proc checkUnbroadcastContract[T]() =
  let g = onesOf[T]([2, 3])
  # Old code wrote outside the result for smaller or zero target axes,
  # and silently returned an incorrect result for larger target axes.
  expectTensorError:
    discard unbroadcast(g, [2])
  expectTensorError:
    discard unbroadcast(g, [2, 2])
  expectTensorError:
    discard unbroadcast(g, [0, 3])
  expectTensorError:
    discard unbroadcast(g, [2, 4])
  expectTensorError:
    discard unbroadcast(g, [1, 2, 3])
  expectTensorError:
    discard unbroadcast(g, [-1, 3])
  expectTensorError:
    discard unbroadcast(TensorOf[T](nil), [1])
  let emptyGrad = zerosOf[T]([0, 3])
  expectTensorError:
    discard unbroadcast(emptyGrad, [2, 3])
  # Valid singleton reductions, omitted leading axes and empty gradients.
  let singleton = unbroadcast(g, [1, 3])
  doAssert singleton.shape == @[1, 3]
  for j in 0..<3:
    doAssert singleton[0, j] == T(2)
  let leading = unbroadcast(g, [3])
  doAssert leading.shape == @[3]
  for j in 0..<3:
    doAssert leading[j] == T(2)
  let scalar = unbroadcast(g, newSeq[int]())
  doAssert scalar.shape.len == 0
  doAssert scalar.basePtr[0] == T(6)
  let emptyReduced = unbroadcast(emptyGrad, [1, 3])
  doAssert emptyReduced.shape == @[1, 3]
  for j in 0..<3:
    doAssert emptyReduced[0, j] == T(0)
  doAssert unbroadcast(emptyGrad, [0, 3]).numel == 0
  # The same contract applies to non-contiguous source views.
  let x = zerosOf[T]([3, 2])
  for i in 0..<3:
    for j in 0..<2:
      x[i, j] = T(i * 2 + j)
  let v = x.transpose
  doAssert not v.isContiguous
  let reduced = unbroadcast(v, [3])
  for j in 0..<3:
    doAssert reduced[j] == T(j * 4 + 1)
  let identical = unbroadcast(v, [2, 3])
  doAssert identical.isContiguous
  for i in 0..<2:
    for j in 0..<3:
      doAssert identical[i, j] == v[i, j]

block unbroadcast_shape_contract:
  checkUnbroadcastContract[float32]()
  checkUnbroadcastContract[float64]()
  echo "OK broadcast shape contracts FP32/FP64"

echo "test_tensor_safety: all passed"
