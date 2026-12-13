## Parité numérique (< 1e-4) et gradients des noyaux Conv1D/Conv2D.
import std/[math, random]
import nimml

randomize(13)
setGlobalSeed(13)

proc maxAbsDiff(a, b: Tensor): float64 =
  doAssert a.shape == b.shape, $a.shape & " vs " & $b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  result = 0.0
  for i in 0..<a.numel:
    result = max(result, abs(float64(ac.basePtr[i]) - float64(bc.basePtr[i])))

proc copyParams(dst, src: ConvLayer) =
  dst.W.copyInto(src.W)
  dst.b.copyInto(src.b)

proc gradCheckConv(name: string; l: ConvLayer; x: Tensor; tol = 3e-2): bool =
  var xp = empty(x.shape)
  xp.copyInto(x)
  let n = x.numel
  var y = forward(l, xp)
  zeroLayerGrads(l)
  var gx = backward(l, ones(y.shape))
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

proc parityPair(name: string; refK, other: ConvKernel;
                N, inC, outC, H, W, kH, kW, sH, sW, pH, pW: int;
                tol = 1e-4) =
  let a = conv2d(inC, outC, kH, kW, sH, sW, pH, pW, "ref", kernel = refK)
  let b = conv2d(inC, outC, kH, kW, sH, sW, pH, pW, "opt", kernel = other)
  copyParams(b, a)
  var x = empty([N, inC, H, W]); x.randomNormalInPlace(0.0, 0.3)
  let ya = forward(a, x)
  let yb = forward(b, x)
  let d = maxAbsDiff(ya, yb)
  doAssert d < tol, name & " fwd maxAbs=" & $d
  zeroLayerGrads(a); zeroLayerGrads(b)
  let ga = backward(a, ones(ya.shape))
  let gb = backward(b, ones(yb.shape))
  let dx = maxAbsDiff(ga, gb)
  doAssert dx < tol, name & " bwd_x maxAbs=" & $dx
  let dw = maxAbsDiff(a.grads[0], b.grads[0])
  let db = maxAbsDiff(a.grads[1], b.grads[1])
  doAssert dw < tol, name & " bwd_W maxAbs=" & $dw
  doAssert db < tol, name & " bwd_b maxAbs=" & $db
  echo "OK parity ", name, " fwd=", d, " dx=", dx, " dW=", dw

block parity_direct_vs_im2col:
  parityPair("direct_3x3", ckIm2col, ckDirect, 2, 3, 5, 8, 8, 3, 3, 1, 1, 1, 1)
  parityPair("direct_1x1", ckIm2col, ckDirect, 2, 4, 6, 7, 7, 1, 1, 1, 1, 0, 0)
  parityPair("direct_5x5", ckIm2col, ckDirect, 1, 2, 3, 9, 9, 5, 5, 1, 1, 2, 2)
  parityPair("fused_3x3", ckIm2col, ckFused, 2, 3, 4, 8, 8, 3, 3, 1, 1, 1, 1)

block parity_winograd:
  # Winograd : tolérance un peu plus large (transformées en f32).
  parityPair("winograd23", ckIm2col, ckWinograd23, 2, 2, 3, 8, 8, 3, 3, 1, 1, 1, 1,
             tol = 1e-4)
  parityPair("winograd43", ckIm2col, ckWinograd43, 1, 2, 2, 12, 12, 3, 3, 1, 1, 1, 1,
             tol = 2e-4)

block grad_direct:
  let l = conv2d(1, 2, 3, 3, 1, 1, 0, 0, kernel = ckDirect)
  var x = empty([1, 1, 4, 4]); x.randomNormalInPlace(0.0, 0.3)
  doAssert gradCheckConv("Conv2D_direct", l, x)

block grad_fused:
  let l = conv2d(1, 2, 3, 3, 1, 1, 1, 1, kernel = ckFused)
  var x = empty([1, 1, 5, 5]); x.randomNormalInPlace(0.0, 0.3)
  doAssert gradCheckConv("Conv2D_fused", l, x)

block conv1d_parity:
  let a = conv1d(3, 4, 5, stride = 1, padding = 2, kernel = ckIm2col)
  let b = conv1d(3, 4, 5, stride = 1, padding = 2, kernel = ckDirect)
  copyParams(b, a)
  var x = empty([2, 3, 16]); x.randomNormalInPlace(0.0, 0.2)
  let ya = forward(a, x)
  let yb = forward(b, x)
  doAssert ya.shape == @[2, 4, 16]
  let d = maxAbsDiff(ya, yb)
  doAssert d < 1e-4, "conv1d parity " & $d
  echo "OK conv1d parity ", d

block auto_kernel_runs:
  let l = conv2d(2, 2, 3, 3, 1, 1, 1, 1, kernel = ckAuto)
  var x = empty([1, 2, 6, 6]); x.randomUniformInPlace(-0.5, 0.5)
  let y = forward(l, x)
  doAssert y.shape == @[1, 2, 6, 6]
  zeroLayerGrads(l)
  discard backward(l, ones(y.shape))
  echo "OK auto kernel"

shutdownPool()
echo "test_cnn_kernels OK"
