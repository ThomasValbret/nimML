## E5 Layer↔Autograd bridge: equivalence and anti-mix (+ smoke unbroadcast).
import std/math
import nimml
import nimml/nn/layers/linear as denseLayers
import nimml/nn/layers/activation

proc close(a, b: Scalar, tol = 1e-5'f32) =
  doAssert abs(a - b) <= tol + 1e-5'f32 * max(abs(a), abs(b)),
    $a & " != " & $b

proc closeT(a, b: Tensor, tol = 1e-5'f32) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    close(ac.basePtr[i], bc.basePtr[i], tol)

block unbroadcastContigAndOverflow:
  # Non-contiguous gradient (broadcast view) must still reduce correctly.
  let base = ones([1, 3])
  let g = base.broadcastTo([4, 3])
  doAssert not g.isContiguous
  let u = unbroadcast(g, [1, 3])
  for i in 0..<3: close(u.basePtr[i], 4.0)
  var rejected = false
  try: discard unbroadcast(ones([2, 2]), [0, high(int), 2])
  except ValueError: rejected = true
  doAssert rejected

block denseManualVsBridge:
  ## Same weights / input / upstream grad → identical dx and dW/db.
  setGlobalSeed(123)
  let manual = denseLayers.dense(3, 2, "manual")
  setGlobalSeed(123)
  let bridged = denseLayers.dense(3, 2, "bridged")
  let x0 = ones([4, 3])
  for i in 0..<x0.numel: x0.basePtr[i] = Scalar(0.1 * float32(i + 1))
  let gy = ones([4, 2])
  for i in 0..<gy.numel: gy.basePtr[i] = Scalar(0.05 * float32(i + 1))

  zeroLayerGrads(manual)
  let yMan = forward(manual, x0)
  let dxMan = backward(manual, gy)

  bindAutograd(bridged)
  zeroLayerGrads(bridged)
  let xB = empty(x0.shape)
  xB.copyInto(x0)
  xB.requiresGrad = true
  let yB = applyLayer(bridged, xB)
  doAssert yB.requiresGrad
  closeT(yMan, yB)
  # Upstream seed equals manual gy.
  backward(yB, gy)
  closeT(dxMan, xB.grad)
  closeT(manual.grads[0], bridged.params[0].grad)
  closeT(manual.grads[1], bridged.params[1].grad)
  # Layer buffers match what was pulled into leaves for this step.
  closeT(bridged.grads[0], bridged.params[0].grad)
  closeT(bridged.grads[1], bridged.params[1].grad)

block sequentialEquivalence:
  setGlobalSeed(7)
  let mMan = sequential(denseLayers.dense(2, 3), activationLayer("relu"),
                        denseLayers.dense(3, 1))
  setGlobalSeed(7)
  let mBr = sequential(denseLayers.dense(2, 3), activationLayer("relu"),
                       denseLayers.dense(3, 1))
  let x = ones([5, 2])
  for i in 0..<x.numel: x.basePtr[i] = Scalar(sin(float64(i + 1)))
  let gy = full([5, 1], 0.3)

  zeroModelGrads(mMan)
  let yMan = forward(mMan, x)
  let dxMan = backward(mMan, gy)

  bindAutograd(mBr)
  zeroModelGrads(mBr)
  let xB = empty(x.shape)
  xB.copyInto(x)
  xB.requiresGrad = true
  let yB = forward(mBr, xB)
  closeT(yMan, yB)
  backward(yB, gy)
  closeT(dxMan, xB.grad)
  let pMan = mMan.params
  let pBr = mBr.params
  doAssert pMan.len == pBr.len
  for i in 0..<pMan.len:
    # Manual path stores grads on Layer.grads; bridge on param.grad.
    closeT(mMan.grads[i], pBr[i].grad)

block antiMix:
  let l = denseLayers.dense(2, 2)
  bindAutograd(l)
  var rejected = false
  try: discard manualBackward(l, ones([1, 2]))
  except ValueError: rejected = true
  doAssert rejected
  # Tracking params without bindAutograd is rejected.
  let l2 = denseLayers.dense(2, 2)
  l2.params[0].requiresGrad = true
  rejected = false
  try: discard applyLayer(l2, ones([1, 2]))
  except ValueError: rejected = true
  doAssert rejected
  # Model.backward refuses bound layers.
  let m = sequential(denseLayers.dense(2, 2))
  bindAutograd(m)
  rejected = false
  try: discard backward(m, ones([1, 2]))
  except ValueError: rejected = true
  doAssert rejected

block inputOnlyPropagation:
  ## Unbound layer still propagates input grads through applyLayer.
  let l = denseLayers.dense(2, 2)
  let x = ones([3, 2])
  x.requiresGrad = true
  let y = applyLayer(l, x)
  backward(y, ones(y.shape))
  doAssert x.grad != nil and x.grad.numel == x.numel
  for i in 0..<l.params.len:
    doAssert l.params[i].grad == nil or not l.params[i].requiresGrad

block repeatedBackwardAccumulatesLeaves:
  let l = denseLayers.dense(2, 1)
  bindAutograd(l)
  let x = ones([2, 2])
  x.requiresGrad = true
  let y = applyLayer(l, x)
  backward(y, ones(y.shape))
  let g1 = empty(l.params[0].grad.shape)
  g1.copyInto(l.params[0].grad)
  backward(y, ones(y.shape))
  for i in 0..<g1.numel:
    close(l.params[0].grad.basePtr[i], 2.0'f32 * g1.basePtr[i], 1e-4'f32)

shutdownPool()
echo "layer autograd bridge OK"
