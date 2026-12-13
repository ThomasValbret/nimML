## Smoke + backward pour ResidualConvBlock / TinyVisionCnn.
import std/[math, random]
import nimml

randomize(3)
setGlobalSeed(3)

block residual_smoke:
  let b = residualConvBlock(8, 8, 1, kernel = ckDirect)
  var x = empty([2, 8, 16, 16]); x.randomNormalInPlace(0.0, 0.2)
  let y = forward(b, x)
  doAssert y.shape == @[2, 8, 16, 16]
  zeroLayerGrads(b)
  let gx = backward(b, ones(y.shape))
  doAssert gx.shape == x.shape
  echo "OK residual same channels"

block residual_proj:
  let b = residualConvBlock(4, 8, 2, kernel = ckDirect)
  var x = empty([1, 4, 16, 16]); x.randomUniformInPlace(-0.5, 0.5)
  let y = forward(b, x)
  doAssert y.shape == @[1, 8, 8, 8]
  zeroLayerGrads(b)
  discard backward(b, ones(y.shape))
  echo "OK residual projection stride2"

block tiny_vision:
  let m = tinyVisionCnn(3, 10, 32, 32, kernel = ckDirect)
  var x = empty([2, 3, 32, 32]); x.randomNormalInPlace(0.0, 0.3)
  let y = forward(m, x)
  doAssert y.shape == @[2, 10]
  zeroLayerGrads(m)
  discard backward(m, ones(y.shape))
  echo "OK tinyVisionCnn"

shutdownPool()
echo "test_cnn_arch OK"
