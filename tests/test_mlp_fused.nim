## Qualification dense fusionné / MLP : parité vs dense+act, grad, fit.
import std/math
import nimml

proc close(a, b: float32, tol = 1e-5'f32) =
  doAssert abs(a - b) <= tol + 1e-5'f32 * max(abs(a), abs(b)), $a & " != " & $b

proc closeT(a, b: Tensor, tol = 1e-5'f32) =
  doAssert a.shape == b.shape
  for i in 0..<a.numel:
    close(a.basePtr[i], b.basePtr[i], tol)

proc copyParams(dst, src: Layer) =
  for i in 0..<src.params.len:
    dst.params[i].copyInto(src.params[i])

block parity_vs_dense_relu:
  setGlobalSeed(7)
  let refL = dense(5, 4)
  let act = activationLayer("relu")
  let fused = denseFused(5, 4, daRelu)
  copyParams(fused, refL)
  var x = empty([3, 5])
  x.randomUniformInPlace(-0.8, 0.8)
  let yRef = forward(act, forward(refL, x))
  let yF = forward(fused, x)
  closeT(yRef, yF, 1e-5)
  zeroLayerGrads(refL)
  zeroLayerGrads(fused)
  let gy = ones(yRef.shape)
  let gxRef = backward(refL, backward(act, gy))
  let gxF = backward(fused, gy)
  closeT(gxRef, gxF, 1e-4)
  closeT(refL.grads[0], fused.grads[0], 1e-4)
  closeT(refL.grads[1], fused.grads[1], 1e-4)
  echo "OK parity relu"

block parity_sigmoid_tanh:
  for (actName, da) in [("sigmoid", daSigmoid), ("tanh", daTanh)]:
    setGlobalSeed(8)
    let refL = dense(4, 3)
    let act = activationLayer(actName)
    let fused = denseFused(4, 3, da)
    copyParams(fused, refL)
    var x = empty([2, 4])
    x.randomUniformInPlace(-0.5, 0.5)
    let yRef = forward(act, forward(refL, x))
    let yF = forward(fused, x)
    closeT(yRef, yF, 1e-5)
    zeroLayerGrads(refL); zeroLayerGrads(fused)
    let gy = ones(yRef.shape)
    closeT(backward(refL, backward(act, gy)), backward(fused, gy), 1e-4)
    echo "OK parity ", actName

block grad_check_smoke:
  setGlobalSeed(3)
  let l = denseFused(3, 2, daRelu)
  var x = empty([1, 3])
  x.randomUniformInPlace(-0.3, 0.3)
  let y = forward(l, x)
  zeroLayerGrads(l)
  let gx = backward(l, ones(y.shape))
  let eps = 1e-3'f32
  for i in 0..<x.numel:
    let old = x.basePtr[i]
    x.basePtr[i] = old + eps
    var yp: float32 = 0
    let y1 = forward(l, x)
    for k in 0..<y1.numel: yp += y1.basePtr[k]
    x.basePtr[i] = old - eps
    var ym: float32 = 0
    let y0 = forward(l, x)
    for k in 0..<y0.numel: ym += y0.basePtr[k]
    x.basePtr[i] = old
    let num = (yp - ym) / (2.0'f32 * eps)
    doAssert abs(gx.basePtr[i] - num) < 0.05 * max(1.0'f32, abs(num))
  echo "OK grad check"

block mlp_fit_xor_like:
  setGlobalSeed(42)
  var X = empty([4, 2])
  X[0, 0] = 0; X[0, 1] = 0
  X[1, 0] = 0; X[1, 1] = 1
  X[2, 0] = 1; X[2, 1] = 0
  X[3, 0] = 1; X[3, 1] = 1
  var Y = empty([4, 1])
  Y[0, 0] = 0; Y[1, 0] = 1; Y[2, 0] = 1; Y[3, 0] = 0
  let ds = tensorDataset(X, Y)
  let dl = dataLoader(ds, 4, shuffle = false, dropLast = true)
  let m = mlp([2, 16, 1], daRelu, daSigmoid)
  configure(m, adam(lr = 0.1'f32), lossBCE(), prepareOptimizations = true)
  let hist = fit(m, dl, epochs = 400, verbose = false)
  doAssert hist.trainLoss[^1] < 0.15
  echo "OK mlp fit ", hist.trainLoss[^1]

block scratch_reuse:
  let l = denseFused(32, 64, daRelu)
  var x = empty([16, 32])
  x.randomUniformInPlace(-0.5, 0.5)
  let gy = ones([16, 64])
  discard forward(l, x)
  zeroLayerGrads(l)
  discard backward(l, gy)
  resetBufferAllocCount()
  for _ in 0..<8:
    discard forward(l, x)
    zeroLayerGrads(l)
    discard backward(l, gy)
  # 2 sorties copiées par itération
  doAssert bufferAllocCount() == 16
  echo "OK scratch reuse"

echo "test_mlp_fused: OK"
