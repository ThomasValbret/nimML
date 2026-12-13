## Parité des fusions CNN (conv+act, BN2d+act, pool+act) vs enchaînement séparé.
import std/[math, random]
import nimml

randomize(21)
setGlobalSeed(21)

proc maxAbsDiff(a, b: Tensor): float64 =
  doAssert a.shape == b.shape
  let ac = a.contiguous; let bc = b.contiguous
  result = 0.0
  for i in 0..<a.numel:
    result = max(result, abs(float64(ac.basePtr[i]) - float64(bc.basePtr[i])))

block conv_bias_act_parity:
  let fused = convBiasAct(2, 3, 3, 3, 1, 1, 1, 1, faRelu, kernel = ckDirect)
  let conv = conv2d(2, 3, 3, 3, 1, 1, 1, 1, kernel = ckDirect)
  let relu = activationLayer("relu")
  conv.W.copyInto(fused.conv.W)
  conv.b.copyInto(fused.conv.b)
  var x = empty([2, 2, 8, 8]); x.randomNormalInPlace(0.0, 0.4)
  let yf = forward(fused, x)
  var ys = forward(conv, x)
  ys = forward(relu, ys)
  let d = maxAbsDiff(yf, ys)
  doAssert d < 1e-5, "convBiasAct parity " & $d
  echo "OK convBiasAct parity ", d

block batchnorm2d_parity_shape:
  let bn = batchNorm2d(4)
  var x = empty([3, 4, 5, 5]); x.randomNormalInPlace(0.0, 0.5)
  let y = forward(bn, x)
  doAssert y.shape == @[3, 4, 5, 5]
  zeroLayerGrads(bn)
  let gx = backward(bn, ones(y.shape))
  doAssert gx.shape == x.shape
  # eval path
  bn.training = false
  let ye = forward(bn, x)
  doAssert ye.shape == y.shape
  echo "OK batchNorm2d fwd/bwd"

block norm_act_parity:
  let fused = batchNormAct2d(3, faRelu)
  let bn = batchNorm2d(3)
  let relu = activationLayer("relu")
  bn.gamma.copyInto(fused.bn.gamma)
  bn.beta.copyInto(fused.bn.beta)
  bn.runningMean.copyInto(fused.bn.runningMean)
  bn.runningVar.copyInto(fused.bn.runningVar)
  var x = empty([2, 3, 4, 4]); x.randomNormalInPlace(0.0, 0.3)
  let yf = forward(fused, x)
  var ys = forward(bn, x)
  ys = forward(relu, ys)
  let d = maxAbsDiff(yf, ys)
  doAssert d < 1e-5, "normAct parity " & $d
  echo "OK batchNormAct2d parity ", d

block pool_act_parity:
  let fused = maxPoolAct2d(2, 2, 2, 2, faRelu)
  let pool = maxPool2d(2, 2, 2, 2)
  let relu = activationLayer("relu")
  var x = empty([1, 2, 6, 6]); x.randomNormalInPlace(0.0, 1.0)
  let yf = forward(fused, x)
  var ys = forward(pool, x)
  ys = forward(relu, ys)
  let d = maxAbsDiff(yf, ys)
  doAssert d < 1e-6, "poolAct parity " & $d
  echo "OK maxPoolAct2d parity ", d

block avgpool_basic:
  let l = avgPool2d(2, 2, 2, 2)
  var x = ones([1, 1, 4, 4])
  x.basePtr[0] = 3.0
  let y = forward(l, x)
  doAssert y.shape == @[1, 1, 2, 2]
  # moyenne fenêtre (0,0): (3+1+1+1)/4 = 1.5
  doAssert abs(y.basePtr[0] - 1.5) < 1e-5
  zeroLayerGrads(l)
  discard backward(l, ones(y.shape))
  echo "OK avgPool2d"

shutdownPool()
echo "test_cnn_fusions OK"
