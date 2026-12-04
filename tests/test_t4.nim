import std/math
import nimml

const Eps = 1e-3
const RelTol = 2e-3

proc numericGrad(f: proc(x: Tensor): Tensor, x: Tensor, i: int, eps: float): float64 =
  let p = x.basePtr
  let old = p[i]
  p[i] = old + Scalar(eps)
  let yp = f(x).basePtr[0].float64
  p[i] = old - Scalar(eps)
  let ym = f(x).basePtr[0].float64
  p[i] = old
  (yp - ym) / (2.0 * eps)

proc gradCheck(name: string, f: proc(x: Tensor): Tensor, x: Tensor): bool =
  x.requiresGrad = true
  zeroGrad(x)
  let y = f(x)
  doAssert y.numel == 1, "gradCheck: sortie non scalaire"
  backward(y)
  let g = x.grad
  doAssert g != nil
  result = true
  for i in 0..<x.numel:
    let ana = g.basePtr[i].float64
    let num = numericGrad(f, x, i, Eps)
    if abs(num - ana) > RelTol * max(1.0, max(abs(num), abs(ana))):
      echo "FAIL ", name, " [", i, "] numeric=", num, " analytic=", ana
      result = false
      break
  if result: echo "OK ", name

block arith:
  var x = full([4], 0.7)
  doAssert gradCheck("x^2 (mul)", proc(t: Tensor): Tensor = sumT(mul(t, t)), x)
  var y = full([4], 0.5)
  doAssert gradCheck("linear 3x+1", proc(t: Tensor): Tensor =
    sumT(add(scale(t, 3.0), full([4], 1.0))), y)

block activations:
  var x = full([5], -0.3)
  doAssert gradCheck("sigmoid", proc(t: Tensor): Tensor = sumT(sigmoid(t)), x)
  doAssert gradCheck("tanh", proc(t: Tensor): Tensor = sumT(tanh(t)), x)
  var p = full([5], 0.4)
  doAssert gradCheck("relu(>0)", proc(t: Tensor): Tensor = sumT(relu(t)), p)
  doAssert gradCheck("exp", proc(t: Tensor): Tensor = sumT(exp(t)), x)
  var qq = full([5], 1.7)
  doAssert gradCheck("log", proc(t: Tensor): Tensor = sumT(log(t)), qq)

block matmul:
  var a = full([3, 4], 0.3)
  var b = full([4, 2], -0.6)
  doAssert gradCheck("mm wrt a", proc(t: Tensor): Tensor = sumT(mm(t, b)), a)
  doAssert gradCheck("mm wrt b", proc(t: Tensor): Tensor = sumT(mm(a, t)), b)

block chain:
  var x = full([2, 3], 0.2)
  let w = full([3, 2], 0.4)
  doAssert gradCheck("mm->sigmoid->sum", proc(t: Tensor): Tensor =
    sumT(sigmoid(mm(t, w))), x)

block accum_repeat:
  ## Correctif: leaf grads accumulate across successive backward passes
  var x = full([2], 1.0)
  x.requiresGrad = true
  let y1 = sumT(mul(x, x))
  backward(y1)
  let g1 = x.grad.basePtr[0]
  let y2 = sumT(mul(x, x))
  backward(y2)
  doAssert abs(x.grad.basePtr[0] - 2.0 * g1) < 1e-5

block nograd_scope:
  var x = full([4], 0.5)
  x.requiresGrad = true
  noGrad:
    let y = sigmoid(x)
    doAssert y.requiresGrad == false
    doAssert y.parents.len == 0
  doAssert x.requiresGrad

block detach:
  var x = full([4], 1.0)
  x.requiresGrad = true
  let y = detach(x)
  doAssert y.requiresGrad == false
  doAssert y.parents.len == 0

shutdownPool()
echo "T4 OK"
