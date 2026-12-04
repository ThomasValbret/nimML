import std/[math, random]
import nimml

randomize(7)

proc gradCheckLayer(name: string, l: Layer, x: Tensor, tol = 3e-2): bool =
  var xp = empty(x.shape)
  xp.copyInto(x)
  let n = x.numel
  var y = forward(l, xp)
  var seed = ones(y.shape)
  zeroLayerGrads(l)
  var gx = backward(l, seed)
  var gn = zeros(x.shape)
  let eps = 1e-3
  for i in 0..<n:
    let old = xp.basePtr[i]
    xp.basePtr[i] = old + Scalar(eps)
    y = forward(l, xp)
    var yp: float32 = 0
    for k in 0..<y.numel: yp += y.basePtr[k]
    xp.basePtr[i] = old - Scalar(eps)
    y = forward(l, xp)
    var ym: float32 = 0
    for k in 0..<y.numel: ym += y.basePtr[k]
    xp.basePtr[i] = old
    gn.basePtr[i] = (yp - ym) / (2.0 * Scalar(eps))
  result = true
  for i in 0..<n:
    let a = gx.basePtr[i]; let b = gn.basePtr[i]
    if abs(a - b) > tol * max(1.0, max(abs(a), abs(b))):
      echo "FAIL ", name, " i=", i, " ana=", a, " num=", b
      result = false
      break
  if result: echo "OK ", name

block broadcast_add:
  let a = ones([3, 1])
  let b = full([3, 4], 2.0)
  let c = add(a, b)
  doAssert c.shape == @[3, 4]
  doAssert abs(c[0, 0] - 3.0) < 1e-6

block broadcast_bwd:
  var a = ones([1, 4]); a.requiresGrad = true
  var b = full([3, 4], 0.5); b.requiresGrad = true
  let c = mul(a, b)
  backward(sumT(c))
  doAssert a.grad != nil and a.grad.shape == @[1, 4]
  doAssert abs(a.grad[0, 0] - 1.5) < 1e-5
  doAssert b.grad.shape == @[3, 4]
  doAssert abs(b.grad[0, 0] - 1.0) < 1e-5

block dense_numeric:
  let l = dense(6, 4)  # inF != outF (correctif)
  var x = empty([3, 6]); x.randomNormalInPlace(0.0, 0.3)
  doAssert gradCheckLayer("Dense", l, x)

block dense_wb_shapes:
  let l = dense(5, 3)
  var x = empty([2, 5]); x.randomNormalInPlace(0.0, 0.2)
  zeroLayerGrads(l)
  let y = forward(l, x)
  discard backward(l, ones(y.shape))
  doAssert l.grads[0].shape == @[5, 3]
  doAssert l.grads[1].shape == @[3]

block conv_numeric:
  let l = conv2d(1, 2, 3, 3, 1, 1, 0, 0)
  var x = empty([1, 1, 4, 4]); x.randomNormalInPlace(0.0, 0.3)
  doAssert gradCheckLayer("Conv2D", l, x)

block maxpool_numeric:
  let l = maxPool2d(2, 2, 2, 2)
  var x = full([1, 1, 4, 4], 1.0)
  x[0, 0, 0, 0] = 5.0
  let y = forward(l, x)
  doAssert y.shape == @[1, 1, 2, 2]
  doAssert abs(y[0, 0, 0, 0] - 5.0) < 1e-6

block layernorm_numeric:
  let l = layerNorm(4)
  for j in 0..<4: l.params[0].basePtr[j] = Scalar(j + 1) / 2.0'f32
  var x = empty([3, 4]); x.randomNormalInPlace(0.0, 0.5)
  doAssert gradCheckLayer("LayerNorm", l, x)

block relu_numeric:
  let l = activationLayer("relu")
  var x = full([5], -0.5); x[2] = 0.7
  doAssert gradCheckLayer("ReLU", l, x)

block xor_demo:
  setGlobalSeed(42)  # dense He-init via globalRng — seed for stable proof
  var X = empty([4, 2])
  X[0, 0] = 0.0; X[0, 1] = 0.0
  X[1, 0] = 0.0; X[1, 1] = 1.0
  X[2, 0] = 1.0; X[2, 1] = 0.0
  X[3, 0] = 1.0; X[3, 1] = 1.0
  var Y = empty([4, 1])
  Y[0, 0] = 0.0; Y[1, 0] = 1.0; Y[2, 0] = 1.0; Y[3, 0] = 0.0
  let l1 = dense(2, 8)
  let reluL = activationLayer("relu")
  let l2 = dense(8, 1)
  let sig = activationLayer("sigmoid")
  var lossVal: float32 = 1.0
  for epoch in 0..<3000:
    zeroLayerGrads(l1); zeroLayerGrads(l2)
    var h = forward(l1, X)
    h = forward(reluL, h)
    var pred = forward(l2, h)
    pred = forward(sig, pred)
    var diff = sub(pred, Y)
    let mse = meanT(mul(diff, diff))
    lossVal = mse.basePtr[0]
    var g = empty(pred.shape)
    for i in 0..<pred.numel:
      g.basePtr[i] = 2.0 / Scalar(pred.shape[0]) * (pred.basePtr[i] - Y.basePtr[i])
    g = backward(sig, g)
    g = backward(l2, g)
    g = backward(reluL, g)
    discard backward(l1, g)
    sgdStep(l1, 0.5); sgdStep(l2, 0.5)
  doAssert lossVal < 0.05, "xor loss=" & $lossVal

shutdownPool()
echo "T5 OK"
