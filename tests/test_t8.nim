import std/math
import nimml

# ------------------------------------------------- Sequential + summary
block model_build:
  let m = sequential(
    dense(4, 8, "fc1"),
    activationLayer("relu", "relu1"),
    dense(8, 3, "fc2"),
    activationLayer("sigmoid", "out"),
  )
  doAssert m.layers.len == 4
  doAssert m.numParams == 4*8 + 8 + 8*3 + 3  # 32+8+24+3 = 67
  m.summary()

# ------------------------------------------------- forward shapes
block forward_shape:
  let m = sequential(dense(4, 8), activationLayer("relu"), dense(8, 2))
  var x = empty([10, 4]); x.randomNormalInPlace()
  train(m)
  let y = forward(m, x)
  doAssert y.shape == @[10, 2]

# ------------------------------------------------- MappedDataset
block mapped_ds:
  var X = empty([50, 3]); X.randomUniformInPlace(0.0, 1.0)
  let Y = zeros([50, 1])
  let ds = tensorDataset(X, Y)
  let zParams = fitStandardize(ds)
  let ds2 = mapped(ds, standardizeTransform(zParams))
  doAssert ds2.len == 50
  let (x0, _) = ds2.get(0)
  doAssert x0.shape == @[3]
  var acc: float64 = 0
  for i in 0..<50:
    let (xi, _) = ds2.get(i)
    for j in 0..<3: acc += float64(xi.basePtr[j])
  acc /= 150.0
  doAssert abs(acc) < 1e-3

# ------------------------------------------------- accuracy / r2
block metrics_acc:
  var pred = zeros([6, 3])
  for i in 0..<6: pred.basePtr[i*3 + (i mod 3)] = 1.0
  var y = zeros([6, 1])
  for i in 0..<6: y.basePtr[i] = Scalar(i mod 3)
  doAssert abs(accuracy(pred, y) - 1.0) < 1e-6

  var pred2 = zeros([4, 1]); pred2.basePtr[0] = 0.9; pred2.basePtr[1] = 0.1
  pred2.basePtr[2] = 0.8; pred2.basePtr[3] = 0.3
  # labels [1,1,1,0]: (0.9→1 ✓), (0.1→0 ≠1 ✗), (0.8→1 ✓), (0.3→0 ✓) → 0.75
  var y2 = zeros([4, 1]); y2.basePtr[0] = 1; y2.basePtr[1] = 1; y2.basePtr[2] = 1
  doAssert abs(accuracy(pred2, y2) - 0.75) < 1e-6

  let (pr, rc, f1) = precisionRecallF1(pred2, y2)
  # tp=2 (idx 0,2), fp=0, fn=1 (idx 1) → prec=1, rec=2/3
  doAssert abs(pr - 1.0) < 1e-6 and abs(rc - 2.0/3.0) < 1e-6 and f1 > 0.7

block r2:
  let p = full([10], 2.0)
  let y = full([10], 2.0)
  doAssert abs(r2score(p, y) - 1.0) < 1e-6

# ------------------------------------------------- confusion matrix
block confusion:
  var pred = zeros([6, 2])
  for i in 0..<6: pred.basePtr[i*2 + (i mod 2)] = 1.0
  var y = zeros([6, 1])
  for i in 0..<6: y.basePtr[i] = Scalar(i mod 2)
  let cm = confusionMatrix(pred, y, 2)
  doAssert abs(cm[0, 0] - 3.0) < 1e-5
  doAssert abs(cm[1, 1] - 3.0) < 1e-5

# ------------------------------------------------- weighted evaluate (revue): batches 4+1 → 0.8
block weighted_eval:
  # Construct a tiny dataset where first batch (4) is perfect, last (1) wrong.
  var X = zeros([5, 2])
  var Y = zeros([5, 1])
  for i in 0..<4:
    X.basePtr[i*2] = 10.0
    Y.basePtr[i] = 1.0
  X.basePtr[4*2] = -10.0
  Y.basePtr[4] = 1.0   # model will predict ~0 on large negative → wrong
  let ds = tensorDataset(X, Y)
  let dl = dataLoader(ds, batchSize = 4, shuffle = false, dropLast = false)
  doAssert dl.numBatches == 2
  # Identity-ish binary classifier via dense+sigmoid initialized to prefer positive on +10
  let m = sequential(dense(2, 1), activationLayer("sigmoid"))
  # Force W so logit ≈ x0 : W=[1,0], b=0
  let d = DenseLayer(m.layers[0])
  d.W.fill(0.0)
  d.W.basePtr[0] = 1.0
  d.b.fill(0.0)
  let ev = evaluate(m, dl, lossBCE())
  # batch0 n=4 acc=1, batch1 n=1 acc=0 → weighted 0.8
  doAssert abs(ev.acc - 0.8) < 1e-5, $ev.acc

# ------------------------------------------------- fit succès (binaire)
block fit_binary:
  setGlobalSeed(7)
  const N = 400
  var X = empty([N, 2])
  var Y = empty([N, 1])
  for i in 0..<N:
    let c = i mod 2
    let sgn = if c == 0: 1.0 else: -1.0
    X.basePtr[i*2] = Scalar(sgn * 1.0 + 0.5 * float64(globalRng().normal()))
    X.basePtr[i*2+1] = Scalar(sgn * 1.0 + 0.5 * float64(globalRng().normal()))
    Y.basePtr[i] = Scalar(c)

  let ds = tensorDataset(X, Y)
  let (tr, te) = trainTestSplit(ds, 0.2'f32, newRng(1))
  let dlTr = dataLoader(tr, 32, true, rng = newRng(1))
  let dlTe = dataLoader(te, 32, false, rng = newRng(2))

  let m = sequential(dense(2, 16), activationLayer("relu"),
                     dense(16, 1), activationLayer("sigmoid"))
  let opt = adam(lr = 0.05'f32)
  let hist = fit(m, dlTr, lossBCE(), opt, 25, valDl = dlTe, verbose = false)
  doAssert hist.valAcc[^1] > 0.9
  echo "✔ fit binaire : val_acc=", hist.valAcc[^1]

# ------------------------------------------------- fit multi-classe
block fit_multi:
  setGlobalSeed(11)
  const N = 300
  var X = empty([N, 2])
  var Y = empty([N, 1])
  let cx = [0.0, 4.0, -4.0]
  let cy = [4.0, -3.0, -3.0]
  for i in 0..<N:
    let c = i mod 3
    X.basePtr[i*2] = Scalar(float64(cx[c]) + 0.6 * float64(globalRng().normal()))
    X.basePtr[i*2+1] = Scalar(float64(cy[c]) + 0.6 * float64(globalRng().normal()))
    Y.basePtr[i] = Scalar(c)
  let ds = tensorDataset(X, Y)
  let (tr, te) = trainTestSplit(ds, 0.2'f32, newRng(3))
  let dlTr = dataLoader(tr, 32, true, rng = newRng(3))
  let dlTe = dataLoader(te, 32, false, rng = newRng(4))
  let m = sequential(dense(2, 24), activationLayer("relu"),
                     dense(24, 3))
  let opt = adam(lr = 0.02'f32)
  let hist = fit(m, dlTr, lossCCE(), opt, 30, valDl = dlTe, verbose = false)
  doAssert hist.valAcc[^1] > 0.9
  echo "✔ fit multi : val_acc=", hist.valAcc[^1]

# ------------------------------------------------- predict restaure le mode
block predict_mode:
  let m = sequential(dense(3, 4), dense(4, 2))
  var x = ones([2, 3])
  train(m)
  let y = predict(m, x)
  doAssert y.shape == @[2, 2]
  doAssert m.isTraining

# ------------------------------------------------- early stop + clip
block early_stop_clip:
  setGlobalSeed(3)
  const N = 200
  var X = empty([N, 2]); var Y = empty([N, 1])
  for i in 0..<N:
    let c = i mod 2
    let sgn = if c == 0: 1.0 else: -1.0
    X.basePtr[i*2] = Scalar(sgn + 0.4 * float64(globalRng().normal()))
    X.basePtr[i*2+1] = Scalar(sgn + 0.4 * float64(globalRng().normal()))
    Y.basePtr[i] = Scalar(c)
  let ds = tensorDataset(X, Y)
  let (tr, te) = trainTestSplit(ds, 0.25'f32, newRng(5))
  let dlTr = dataLoader(tr, 16, true, rng = newRng(5))
  let dlTe = dataLoader(te, 16, false)
  let m = sequential(dense(2, 8), activationLayer("relu"),
                     dense(8, 1), activationLayer("sigmoid"))
  let opt = adam(lr = 0.08'f32)
  let hist = fit(m, dlTr, lossBCE(), opt, 40, valDl = dlTe,
                 clipMax = 1.0'f32, earlyStopPatience = 3,
                 earlyStopMinDelta = 0.0'f32, verbose = false)
  doAssert hist.trainLoss.len <= 40
  doAssert hist.valAcc.len == hist.trainLoss.len

echo "✔ T8 OK"
