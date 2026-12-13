## Qualification: configure, callbacks, Metric, save/load, DiffMode dans fit.
import std/[os, math]
import nimml

proc close(a, b: float32, tol = 1e-4'f32) =
  doAssert abs(a - b) <= tol + 1e-4'f32 * max(abs(a), abs(b)), $a & " != " & $b

proc makeBinaryData(n: int, seed: int): (Tensor, Tensor) =
  setGlobalSeed(uint64(seed))
  var X = empty([n, 2])
  var Y = empty([n, 1])
  for i in 0..<n:
    let c = i mod 2
    let sgn = if c == 0: 1.0 else: -1.0
    X.basePtr[i*2] = Scalar(sgn * 1.0 + 0.45 * float64(globalRng().normal()))
    X.basePtr[i*2+1] = Scalar(sgn * 1.0 + 0.45 * float64(globalRng().normal()))
    Y.basePtr[i] = Scalar(c)
  (X, Y)

block configure_and_fit:
  let (X, Y) = makeBinaryData(300, 21)
  let ds = tensorDataset(X, Y)
  let (tr, te) = trainTestSplit(ds, 0.2'f32, newRng(21))
  let dlTr = dataLoader(tr, 32, true, rng = newRng(21))
  let dlTe = dataLoader(te, 32, false)
  let m = sequential(dense(2, 16), activationLayer("relu"),
                     dense(16, 1), activationLayer("sigmoid"))
  configure(m, adam(lr = 0.05'f32), lossBCE(),
            metrics = [Metric(metricAccuracy())],
            diffMode = dmManual,
            prepareOptimizations = true)
  doAssert isConfigured(m)
  doAssert getSetup(m).scratch.len == m.params.len
  let hist = fit(m, dlTr, epochs = 20, valDl = dlTe, verbose = false)
  doAssert hist.valAcc[^1] > 0.85

block metric_objects:
  var pred = zeros([4, 1])
  pred.basePtr[0] = 0.9; pred.basePtr[1] = 0.1
  pred.basePtr[2] = 0.8; pred.basePtr[3] = 0.3
  var y = zeros([4, 1])
  y.basePtr[0] = 1; y.basePtr[1] = 1; y.basePtr[2] = 1; y.basePtr[3] = 0
  let m = metricAccuracy()
  reset(m)
  update(m, pred, y, 4)
  close(result(m), 0.75'f32)

block save_load_roundtrip:
  setGlobalSeed(9)
  let m = sequential(dense(3, 5, "fc1"), activationLayer("relu", "r"),
                     dense(5, 2, "fc2"))
  for p in m.params:
    p.randomNormalInPlace()
  let dir = getTempDir() / "nimml_ckpt_test"
  createDir(dir)
  let path = dir / "seq.safetensors"
  saveModel(m, path)
  doAssert fileExists(path)
  doAssert fileExists(path & ".meta.json")
  let m2 = sequential(dense(3, 5, "fc1"), activationLayer("relu", "r"),
                      dense(5, 2, "fc2"))
  for p in m2.params: p.fill(0.0)
  loadModel(m2, path)
  for i in 0..<m.params.len:
    for j in 0..<m.params[i].numel:
      close(m.params[i].basePtr[j], m2.params[i].basePtr[j])

block callbacks_early_stop:
  let (X, Y) = makeBinaryData(220, 3)
  let ds = tensorDataset(X, Y)
  let (tr, te) = trainTestSplit(ds, 0.25'f32, newRng(5))
  let dlTr = dataLoader(tr, 16, true, rng = newRng(5))
  let dlTe = dataLoader(te, 16, false)
  let m = sequential(dense(2, 8), activationLayer("relu"),
                     dense(8, 1), activationLayer("sigmoid"))
  let opt = adam(lr = 0.08'f32)
  let dir = getTempDir() / "nimml_cb_ckpt"
  createDir(dir)
  let cbs = @[
    Callback(earlyStopping(3, 0.0'f32)),
    Callback(checkpointCallback(dir, every = 0, saveBest = true)),
    Callback(logCallback(false)),
  ]
  let hist = fit(m, dlTr, lossBCE(), opt, 40, valDl = dlTe,
                 verbose = false, callbacks = cbs)
  doAssert hist.trainLoss.len <= 40
  doAssert fileExists(dir / "model_best.safetensors")

block fit_autograd_mode:
  setGlobalSeed(42)
  let (X, Y) = makeBinaryData(280, 42)
  let ds = tensorDataset(X, Y)
  let (tr, te) = trainTestSplit(ds, 0.2'f32, newRng(42))
  let dlTr = dataLoader(tr, 32, true, rng = newRng(42))
  let dlTe = dataLoader(te, 32, false)
  let m = sequential(dense(2, 12), activationLayer("relu"),
                     dense(12, 1), activationLayer("sigmoid"))
  configure(m, adam(lr = 0.05'f32), lossBCE(),
            metrics = [Metric(metricAccuracy())],
            diffMode = dmAutograd)
  doAssert m.hasAutogradBound
  let hist = fit(m, dlTr, epochs = 18, valDl = dlTe, verbose = false)
  doAssert hist.valAcc[^1] > 0.8

block anti_mix_configure:
  let m = sequential(dense(2, 2))
  bindAutograd(m.layers[0])
  var rejected = false
  try:
    configure(m, adam(), lossMSE(), diffMode = dmManual)
  except ValueError:
    rejected = true
  doAssert rejected

block granular_access:
  ## High-level configure still exposes low-level params/grads.
  let m = sequential(dense(2, 3), dense(3, 1))
  configure(m, sgd(0.1'f32), lossMSE())
  let x = ones([4, 2])
  let y = ones([4, 1])
  zeroModelGrads(m)
  let pred = forward(m, x)
  let lg = computeGrad(lossMSE(), pred, y)
  discard backward(m, lg)
  doAssert m.grads.len == m.params.len
  doAssert m.grads[0].numel > 0
  step(getSetup(m).opt, m.params, m.grads)

echo "API train qualification: all tests passed"
