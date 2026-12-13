## Pas d'entraînement fusionné : fusedStep, micro-lots, DataLoader 0-alloc, arène.
import std/math
import nimml

proc close(a, b: float32, tol = 1e-5'f32) =
  doAssert abs(a - b) <= tol + 1e-5'f32 * max(abs(a), abs(b)), $a & " != " & $b

proc closeT(a, b: Tensor, tol = 1e-5'f32) =
  doAssert a.shape == b.shape
  for i in 0..<a.numel:
    close(a.basePtr[i], b.basePtr[i], tol)

block fused_step_parity:
  setGlobalSeed(1)
  let mA = sequential(dense(3, 4), activationLayer("relu"), dense(4, 1))
  setGlobalSeed(1)
  let mB = sequential(dense(3, 4), activationLayer("relu"), dense(4, 1))
  let x = ones([8, 3])
  let y = ones([8, 1])
  let optA = adam(lr = 0.01'f32)
  let optB = adam(lr = 0.01'f32)
  for _ in 0..<3:
    zeroModelGrads(mA)
    let p = forward(mA, x)
    discard backward(mA, computeGrad(lossMSE(), p, y))
    discard clipGradNorm(mA.params, mA.grads, 1.0'f32)
    step(optA, mA.params, mA.grads)
  for _ in 0..<3:
    zeroModelGrads(mB)
    let p = forward(mB, x)
    discard backward(mB, computeGrad(lossMSE(), p, y))
    fusedStep(optB, mB.params, mB.grads, clipMax = 1.0'f32, zeroAfter = true)
    for g in mB.grads:
      for i in 0..<g.numel:
        close(g.basePtr[i], 0.0'f32)
  for i in 0..<mA.params.len:
    closeT(mA.params[i], mB.params[i], 1e-5'f32)
  echo "OK fusedStep parity"

block dataloader_fill_no_alloc:
  var X = empty([40, 5])
  var Y = empty([40, 1])
  X.randomUniformInPlace(-1, 1)
  Y.randomUniformInPlace(-1, 1)
  let dl = dataLoader(tensorDataset(X, Y), 8, shuffle = false, dropLast = true)
  prepareEpoch(dl)
  discard fillBatch(dl, 0)
  resetBufferAllocCount()
  for k in 0..<dl.numBatches:
    let (xb, yb) = fillBatch(dl, k)
    doAssert xb.shape[0] == 8
    doAssert yb.shape[0] == 8
  doAssert bufferAllocCount() == 0, "fillBatch a alloué: " & $bufferAllocCount()
  echo "OK fillBatch 0-alloc"

block take_batch_uses_fill:
  var X = empty([20, 2]); var Y = empty([20, 1])
  X.fill(1.0); Y.fill(0.5)
  let dl = dataLoader(tensorDataset(X, Y), 5, shuffle = false, dropLast = true)
  prepareEpoch(dl)
  resetBufferAllocCount()
  let (xb, yb) = takeBatch(dl, 0)
  doAssert xb.shape == @[5, 2]
  doAssert abs(xb.basePtr[0] - 1.0'f32) < 1e-6
  doAssert bufferAllocCount() == 0
  echo "OK takeBatch fill"

block arena_prepare:
  let m = sequential(dense(2, 3), dense(3, 1))
  configure(m, adam(), lossMSE(), prepareOptimizations = true, accumSteps = 2)
  let s = getSetup(m)
  doAssert s.arena != nil
  doAssert s.accumSteps == 2
  doAssert s.scratch.len == m.params.len
  echo "OK arena+accum config"

block microbatch_accum_fit:
  setGlobalSeed(5)
  let (X, Y) = (empty([64, 2]), empty([64, 1]))
  X.randomUniformInPlace(-0.5, 0.5)
  Y.randomUniformInPlace(-0.5, 0.5)
  let dl = dataLoader(tensorDataset(X, Y), 8, shuffle = false, dropLast = true)
  let m = mlp([2, 8, 1], daRelu, daNone)
  configure(m, adam(lr = 0.05'f32), lossMSE(),
            prepareOptimizations = true, accumSteps = 4)
  let hist = fit(m, dl, epochs = 5, verbose = false)
  doAssert hist.trainLoss[^1] < hist.trainLoss[0] or hist.trainLoss[^1] < 0.5
  echo "OK microbatch fit ", hist.trainLoss[^1]

block resume_after_fused:
  setGlobalSeed(9)
  let m = sequential(denseFused(3, 5, daRelu), dense(5, 2))
  for p in m.params: p.randomNormalInPlace(0.0, 0.1)
  configure(m, adam(), lossMSE(), prepareOptimizations = true)
  let optSnap = snapshotState(getSetup(m).opt)
  var x = empty([4, 3]); x.randomUniformInPlace(-0.2, 0.2)
  var y = empty([4, 2]); y.randomUniformInPlace(-0.2, 0.2)
  discard trainStep(m, x, y, lossMSE(), getSetup(m).opt, dmManual, 0.5'f32)
  restoreState(getSetup(m).opt, optSnap)
  doAssert getSetup(m).opt.t == optSnap.t
  echo "OK resume opt state"

echo "test_train_fused: OK"
