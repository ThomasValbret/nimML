## Shared-weight / deferred-backward via LayerCtx.
import std/math
import nimml
import nimml/nn/layers/linear as denseLayers
import nimml/nn/layers/normalization
import nimml/nn/layers/dense_fused

proc close(a, b: Scalar, tol = 1e-5'f32) =
  doAssert abs(a - b) <= tol + 1e-5'f32 * max(abs(a), abs(b)),
    $a & " != " & $b

proc closeT(a, b: Tensor, tol = 1e-5'f32) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    close(ac.basePtr[i], bc.basePtr[i], tol)

proc fillSin(t: Tensor, scale = 0.1'f32) =
  for i in 0..<t.numel:
    t.basePtr[i] = Scalar(scale * float32(sin(float64(i + 1))))

block denseSharedWeightsBridge:
  ## Same Dense applied twice; grads == sum of two distinct equal-weight layers.
  setGlobalSeed(42)
  let shared = denseLayers.dense(8, 8, "shared")
  setGlobalSeed(42)
  let a = denseLayers.dense(8, 8, "a")
  setGlobalSeed(42)
  let b = denseLayers.dense(8, 8, "b")
  closeT(shared.W, a.W)
  closeT(shared.W, b.W)

  var x1 = empty([4, 8])
  var x2 = empty([4, 8])
  fillSin(x1, 0.07'f32)
  fillSin(x2, 0.11'f32)
  let gy = ones([4, 8])

  bindAutograd(shared)
  zeroLayerGrads(shared)
  let x1t = empty(x1.shape)
  x1t.copyInto(x1)
  x1t.requiresGrad = true
  let x2t = empty(x2.shape)
  x2t.copyInto(x2)
  x2t.requiresGrad = true
  let y1 = applyLayer(shared, x1t)
  let y2 = applyLayer(shared, x2t)
  # Loss depends on both outputs; deferred backward must keep distinct cacheX.
  let tracked = y1 + y2
  backward(tracked, gy)

  zeroLayerGrads(a)
  zeroLayerGrads(b)
  discard forward(a, x1)
  discard backward(a, gy)
  discard forward(b, x2)
  discard backward(b, gy)
  var expectW = empty(a.grads[0].shape)
  expectW.copyInto(a.grads[0])
  axpy(expectW, b.grads[0], 1.0)
  var expectB = empty(a.grads[1].shape)
  expectB.copyInto(a.grads[1])
  axpy(expectB, b.grads[1], 1.0)
  closeT(shared.params[0].grad, expectW, 1e-4'f32)
  closeT(shared.params[1].grad, expectB, 1e-4'f32)

block denseSharedFiniteDiff:
  setGlobalSeed(7)
  let shared = denseLayers.dense(3, 2, "fd")
  bindAutograd(shared)
  var x1 = empty([2, 3])
  var x2 = empty([2, 3])
  fillSin(x1, 0.2'f32)
  fillSin(x2, 0.3'f32)
  let eps = 1e-3'f32

  proc lossAt(): Scalar =
    # Valeurs forward uniquement (runCtx écrasé n'affecte pas y1/y2 matérialisés).
    let y1 = forward(shared, x1)
    let y2 = forward(shared, x2)
    var acc = 0.0'f32
    for i in 0..<y1.numel:
      let v = y1.basePtr[i] + y2.basePtr[i]
      acc += v * v
    Scalar(0.5'f32 * acc)

  # Analytic grads via autograd (seed = y for 0.5||y||^2).
  zeroLayerGrads(shared)
  let y1 = applyLayer(shared, x1)
  let y2 = applyLayer(shared, x2)
  let s = y1 + y2
  backward(s, s) # d(0.5||s||^2)/ds = s

  let gW = empty(shared.params[0].grad.shape)
  gW.copyInto(shared.params[0].grad)
  let gb = empty(shared.params[1].grad.shape)
  gb.copyInto(shared.params[1].grad)

  # Finite-diff a few W entries.
  for idx in [0, 3, shared.W.numel - 1]:
    let orig = shared.W.basePtr[idx]
    shared.W.basePtr[idx] = orig + eps
    let lp = lossAt()
    shared.W.basePtr[idx] = orig - eps
    let lm = lossAt()
    shared.W.basePtr[idx] = orig
    let fd = Scalar((lp - lm) / (2.0'f32 * eps))
    close(gW.basePtr[idx], fd, 2e-2'f32)

  for idx in [0, shared.b.numel - 1]:
    let orig = shared.b.basePtr[idx]
    shared.b.basePtr[idx] = orig + eps
    let lp = lossAt()
    shared.b.basePtr[idx] = orig - eps
    let lm = lossAt()
    shared.b.basePtr[idx] = orig
    let fd = Scalar((lp - lm) / (2.0'f32 * eps))
    close(gb.basePtr[idx], fd, 2e-2'f32)

block denseManualCtxRoundtrip:
  ## Simple forward/backward still works via runCtx.
  setGlobalSeed(1)
  let l = denseLayers.dense(4, 3)
  let x = ones([2, 4])
  fillSin(x)
  let y = forward(l, x)
  doAssert l.runCtx != nil
  let gy = ones(y.shape)
  let dx = backward(l, gy)
  doAssert l.runCtx == nil
  doAssert dx.shape == x.shape
  doAssert l.grads[0] != nil

block layerNormSharedWeightsBridge:
  setGlobalSeed(3)
  let shared = layerNorm(4, name = "ln")
  setGlobalSeed(3)
  let a = layerNorm(4, name = "a")
  setGlobalSeed(3)
  let b = layerNorm(4, name = "b")
  var x1 = empty([3, 4])
  var x2 = empty([3, 4])
  fillSin(x1, 0.2'f32)
  fillSin(x2, 0.35'f32)
  let gy = ones([3, 4])
  bindAutograd(shared)
  zeroLayerGrads(shared)
  let y1 = applyLayer(shared, x1)
  let y2 = applyLayer(shared, x2)
  backward(y1 + y2, gy)
  zeroLayerGrads(a)
  zeroLayerGrads(b)
  discard forward(a, x1)
  discard backward(a, gy)
  discard forward(b, x2)
  discard backward(b, gy)
  var expectG = empty(a.grads[0].shape)
  expectG.copyInto(a.grads[0])
  axpy(expectG, b.grads[0], 1.0)
  closeT(shared.params[0].grad, expectG, 1e-4'f32)

block denseFusedSharedWeightsBridge:
  setGlobalSeed(9)
  let shared = denseFused(6, 5, daRelu, "sf")
  setGlobalSeed(9)
  let a = denseFused(6, 5, daRelu, "a")
  setGlobalSeed(9)
  let b = denseFused(6, 5, daRelu, "b")
  var x1 = empty([2, 6])
  var x2 = empty([2, 6])
  fillSin(x1, 0.15'f32)
  fillSin(x2, 0.25'f32)
  let gy = ones([2, 5])
  bindAutograd(shared)
  zeroLayerGrads(shared)
  let y1 = applyLayer(shared, x1)
  let y2 = applyLayer(shared, x2)
  backward(y1 + y2, gy)
  zeroLayerGrads(a)
  zeroLayerGrads(b)
  discard forward(a, x1)
  discard backward(a, gy)
  discard forward(b, x2)
  discard backward(b, gy)
  var expectW = empty(a.grads[0].shape)
  expectW.copyInto(a.grads[0])
  axpy(expectW, b.grads[0], 1.0)
  closeT(shared.params[0].grad, expectW, 1e-4'f32)

block loraSharedWeightsBridge:
  ## Same LoRA applied twice; adapter grads == sum of two equal adapters.
  setGlobalSeed(13)
  let shared = wrapLora(seqLinear(4, 5), rank = 2, alpha = 4.0'f32, freezeBase = true)
  # Non-zero B so adapter path is active.
  for i in 0..<shared.params[1].numel:
    shared.params[1].basePtr[i] = Scalar(0.05 * float64((i mod 3) + 1))
  setGlobalSeed(13)
  let a = wrapLora(seqLinear(4, 5), rank = 2, alpha = 4.0'f32, freezeBase = true)
  for i in 0..<a.params[1].numel:
    a.params[1].basePtr[i] = shared.params[1].basePtr[i]
  a.params[0].copyInto(shared.params[0])
  setGlobalSeed(13)
  let b = wrapLora(seqLinear(4, 5), rank = 2, alpha = 4.0'f32, freezeBase = true)
  for i in 0..<b.params[1].numel:
    b.params[1].basePtr[i] = shared.params[1].basePtr[i]
  b.params[0].copyInto(shared.params[0])
  # Align frozen bases too.
  shared.base.params[0].copyInto(a.base.params[0])
  shared.base.params[1].copyInto(a.base.params[1])
  b.base.params[0].copyInto(a.base.params[0])
  b.base.params[1].copyInto(a.base.params[1])
  var x1 = empty([2, 4])
  var x2 = empty([2, 4])
  fillSin(x1, 0.14'f32)
  fillSin(x2, 0.24'f32)
  let gy = ones([2, 5])
  bindAutograd(shared)
  zeroLayerGrads(shared)
  zeroLayerGrads(shared.base)
  let y1 = applyLayer(shared, x1)
  let y2 = applyLayer(shared, x2)
  backward(y1 + y2, gy)
  zeroLayerGrads(a)
  zeroLayerGrads(a.base)
  zeroLayerGrads(b)
  zeroLayerGrads(b.base)
  discard forward(a, x1)
  discard backward(a, gy)
  discard forward(b, x2)
  discard backward(b, gy)
  var expectA = empty(a.grads[0].shape)
  expectA.copyInto(a.grads[0])
  axpy(expectA, b.grads[0], 1.0)
  closeT(shared.params[0].grad, expectA, 1e-4'f32)
  var expectB = empty(a.grads[1].shape)
  expectB.copyInto(a.grads[1])
  axpy(expectB, b.grads[1], 1.0)
  closeT(shared.params[1].grad, expectB, 1e-4'f32)

block gruSharedWeightsBridge:
  ## Two applyLayer on the same GRU; BPTT caches must stay distinct.
  setGlobalSeed(11)
  let shared = gruLayer(4, 5, "sg")
  setGlobalSeed(11)
  let a = gruLayer(4, 5, "a")
  setGlobalSeed(11)
  let b = gruLayer(4, 5, "b")
  var x1 = empty([2, 3, 4])
  var x2 = empty([2, 3, 4])
  fillSin(x1, 0.12'f32)
  fillSin(x2, 0.22'f32)
  let gy = ones([2, 5])
  bindAutograd(shared)
  zeroLayerGrads(shared)
  let y1 = applyLayer(shared, x1)
  let y2 = applyLayer(shared, x2)
  backward(y1 + y2, gy)
  zeroLayerGrads(a)
  zeroLayerGrads(b)
  discard forward(a, x1)
  discard backward(a, gy)
  discard forward(b, x2)
  discard backward(b, gy)
  var expectW = empty(a.grads[0].shape)
  expectW.copyInto(a.grads[0])
  axpy(expectW, b.grads[0], 1.0)
  closeT(shared.params[0].grad, expectW, 1e-4'f32)
  var expectWh = empty(a.grads[1].shape)
  expectWh.copyInto(a.grads[1])
  axpy(expectWh, b.grads[1], 1.0)
  closeT(shared.params[1].grad, expectWh, 1e-4'f32)

shutdownPool()
echo "layer ctx OK"
