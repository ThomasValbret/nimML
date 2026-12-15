## Parameter registry + microbatch grad accumulation (manual vs Autograd).
import std/math
import nimml
import nimml/nn/layers/linear as denseLayers

proc close(a, b: Scalar, tol = 1e-5'f32) =
  doAssert abs(a - b) <= tol + 1e-5'f32 * max(abs(a), abs(b)),
    $a & " != " & $b

proc closeT(a, b: Tensor, tol = 1e-5'f32) =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  for i in 0..<a.numel:
    close(ac.basePtr[i], bc.basePtr[i], tol)

block dense_has_canonical_parameters:
  let l = denseLayers.dense(3, 2)
  doAssert l.parameters.len == 2
  doAssert l.pW != nil and l.pB != nil
  doAssert l.params[0] == l.pW.value
  doAssert l.grads[0] == l.pW.grad
  doAssert l.params[1] == l.pB.value
  doAssert l.grads[1] == l.pB.grad
  doAssert uint64(l.pW.id) != uint64(l.pB.id)
  bindAutograd(l)
  doAssert l.params[0].grad == l.grads[0]
  doAssert l.params[1].grad == l.grads[1]
  echo "OK dense canonical Parameter slots"

block unique_parameters_on_model:
  let d = denseLayers.dense(2, 2)
  let m = sequential(d, activationLayer("relu"), denseLayers.dense(2, 1))
  assignModelStableKeys(m)
  doAssert m.parameters.len == 4
  doAssert m.uniqueParameters.len == 4
  echo "OK model.uniqueParameters"

block stable_key_architecture_path:
  ## Checkpoint primary key = stableKey (path), not process-local ParameterId.
  let m = sequential(denseLayers.dense(3, 2, "enc"), denseLayers.dense(2, 1))
  assignModelStableKeys(m)
  let ps = m.uniqueParameters
  doAssert ps.len == 4
  doAssert stableKey(ps[0]) == "enc.W"
  doAssert stableKey(ps[1]) == "enc.b"
  doAssert stableKey(ps[2]) == "layers.1.W"
  doAssert stableKey(ps[3]) == "layers.1.b"
  doAssert paramStableKey("layers.0", "W") == "layers.0.W"
  # Registry lookup by stableKey
  let r = parameterRegistry(m)
  doAssert lookup(r, "enc.W") == m.layers[0].parameters[0]
  # ParameterId differs across objects; stableKey is the portable identity.
  doAssert uint64(ps[0].id) != uint64(ps[1].id)
  echo "OK stableKey architecture paths"

block registry_model_isolation_and_compaction:
  let a = sequential(denseLayers.dense(2, 2, "same"))
  let b = sequential(denseLayers.dense(2, 2, "same"))
  let ra = parameterRegistry(a)
  let rb = parameterRegistry(b)
  doAssert lookup(ra, "same.W") != lookup(rb, "same.W")
  doAssert lookup(ra, "same.W").id != lookup(rb, "same.W").id
  let d = denseLayers.dense(2, 2)
  discard freezeDenseForInference(d)
  doAssert d.pW == nil and d.pB == nil
  doAssert d.parameters.len == 0 and d.params.len == 0 and d.grads.len == 0
  echo "OK registry isolation and compact Dense"

block microbatch_manual_vs_autograd:
  ## Two micro-lots then one fused step: Autograd must keep both contributions
  ## (regression for bridge fill(0) + optimizer reading Layer.grads only).
  const accumN = 2
  setGlobalSeed(41)
  let mMan = sequential(denseLayers.dense(3, 4), activationLayer("relu"),
                        denseLayers.dense(4, 1))
  setGlobalSeed(41)
  let mAg = sequential(denseLayers.dense(3, 4), activationLayer("relu"),
                       denseLayers.dense(4, 1))
  var batches: seq[(Tensor, Tensor)]
  for b in 0..<accumN:
    var xb = empty([4, 3])
    var yb = empty([4, 1])
    for i in 0..<xb.numel:
      xb.basePtr[i] = Scalar(sin(float64(10 * b + i + 1)))
    for i in 0..<yb.numel:
      yb.basePtr[i] = Scalar(cos(float64(10 * b + i + 1)))
    batches.add((xb, yb))

  let loss = lossMSE()
  let optMan = adam(lr = 0.02'f32)
  let optAg = adam(lr = 0.02'f32)
  configure(mMan, optMan, loss, diffMode = dmManual,
             prepareOptimizations = true, accumSteps = accumN)
  configure(mAg, optAg, loss, diffMode = dmAutograd,
            prepareOptimizations = true, accumSteps = accumN)

  # Capture grads after both microbatches, before the optimizer step.
  var gMan, gAg: seq[Tensor]
  for bi in 0..<accumN:
    let doStep = bi == accumN - 1
    if not doStep:
      discard trainStep(mMan, batches[bi][0], batches[bi][1], loss, optMan,
                        dmManual, 0.0'f32, accumIndex = bi, doStep = false)
      discard trainStep(mAg, batches[bi][0], batches[bi][1], loss, optAg,
                        dmAutograd, 0.0'f32, accumIndex = bi, doStep = false)
    else:
      # Last microbatch: run forward/backward without stepping, compare grads.
      discard trainStep(mMan, batches[bi][0], batches[bi][1], loss, optMan,
                        dmManual, 0.0'f32, accumIndex = bi, doStep = false)
      discard trainStep(mAg, batches[bi][0], batches[bi][1], loss, optAg,
                        dmAutograd, 0.0'f32, accumIndex = bi, doStep = false)
      gMan = mMan.grads
      gAg = mAg.grads
      doAssert gMan.len == gAg.len
      for i in 0..<gMan.len:
        if gMan[i] == nil: continue
        closeT(gMan[i], gAg[i], 1e-4'f32)
        # Leaf alias matches Layer.grads for migrated Dense params.
        if mAg.params[i].grad != nil:
          closeT(gAg[i], mAg.params[i].grad, 1e-5'f32)

  # Reference: sum of per-microbatch grads computed separately (manual).
  setGlobalSeed(41)
  let mRef = sequential(denseLayers.dense(3, 4), activationLayer("relu"),
                        denseLayers.dense(4, 1))
  var gSum = newSeq[Tensor](mRef.grads.len)
  for i in 0..<gSum.len:
    gSum[i] = zeros(mRef.grads[i].shape)
  for bi in 0..<accumN:
    zeroModelGrads(mRef)
    let pred = forward(mRef, batches[bi][0])
    discard backward(mRef, computeGrad(loss, pred, batches[bi][1]))
    for i in 0..<gSum.len:
      addPS(gSum[i].basePtr, gSum[i].basePtr, mRef.grads[i].basePtr, gSum[i].numel)
  for i in 0..<gSum.len:
    closeT(gMan[i], gSum[i], 1e-4'f32)
    closeT(gAg[i], gSum[i], 1e-4'f32)

  # Full trainStep with doStep must move weights identically in both modes.
  setGlobalSeed(41)
  let mMan2 = sequential(denseLayers.dense(3, 4), activationLayer("relu"),
                         denseLayers.dense(4, 1))
  setGlobalSeed(41)
  let mAg2 = sequential(denseLayers.dense(3, 4), activationLayer("relu"),
                        denseLayers.dense(4, 1))
  let optMan2 = adam(lr = 0.02'f32)
  let optAg2 = adam(lr = 0.02'f32)
  configure(mMan2, optMan2, loss, diffMode = dmManual,
             prepareOptimizations = true, accumSteps = accumN)
  configure(mAg2, optAg2, loss, diffMode = dmAutograd,
            prepareOptimizations = true, accumSteps = accumN)
  for bi in 0..<accumN:
    discard trainStep(mMan2, batches[bi][0], batches[bi][1], loss, optMan2,
                      dmManual, 0.0'f32, accumIndex = bi, doStep = bi == accumN - 1)
    discard trainStep(mAg2, batches[bi][0], batches[bi][1], loss, optAg2,
                      dmAutograd, 0.0'f32, accumIndex = bi, doStep = bi == accumN - 1)
  for i in 0..<mMan2.params.len:
    closeT(mMan2.params[i], mAg2.params[i], 1e-4'f32)
  echo "OK microbatch manual == autograd (grads + step)"

block shared_dense_accumulates_once:
  ## Two forwards of the same Dense in one Autograd graph → one Parameter.grad sum.
  setGlobalSeed(3)
  let shared = denseLayers.dense(2, 2)
  bindAutograd(shared)
  zeroLayerGrads(shared)
  let x1 = ones([3, 2])
  let x2 = ones([3, 2])
  for i in 0..<x2.numel: x2.basePtr[i] = 2.0
  let y1 = applyLayer(shared, x1)
  let y2 = applyLayer(shared, x2)
  let y = y1 + y2
  backward(y, ones(y.shape))
  # Manual reference: two backwardCtx contributions accumulated.
  setGlobalSeed(3)
  let refL = denseLayers.dense(2, 2)
  zeroLayerGrads(refL)
  let c1 = forwardCtx(refL, x1)
  let c2 = forwardCtx(refL, x2)
  discard backwardCtx(refL, c1.ctx, ones(c1.y.shape))
  discard backwardCtx(refL, c2.ctx, ones(c2.y.shape))
  closeT(shared.grads[0], refL.grads[0], 1e-5'f32)
  closeT(shared.grads[1], refL.grads[1], 1e-5'f32)
  closeT(shared.params[0].grad, shared.pW.grad, 1e-5'f32)
  echo "OK shared Dense Parameter.grad accumulation"

shutdownPool()
echo "test_parameter_accum: OK"
