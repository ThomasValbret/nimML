## Qualification : métriques précision / rappel / F1 branchables sur fit (F-API3).
import std/math
import nimml

proc close(a, b: float32, tol = 1e-5'f32) =
  doAssert abs(a - b) <= tol + 1e-4'f32 * max(abs(a), abs(b)), $a & " != " & $b

block binary_prf_free_and_metric:
  var pred = zeros([4, 1])
  pred.basePtr[0] = 0.9; pred.basePtr[1] = 0.1
  pred.basePtr[2] = 0.8; pred.basePtr[3] = 0.3
  var y = zeros([4, 1])
  y.basePtr[0] = 1; y.basePtr[1] = 1; y.basePtr[2] = 1; y.basePtr[3] = 0
  let (prec, rec, f1) = precisionRecallF1(pred, y)
  # tp=2 (0,2), fp=0, fn=1 (1) → prec=1, rec=2/3, f1=0.8
  doAssert abs(prec - 1.0) < 1e-6
  doAssert abs(rec - 2.0 / 3.0) < 1e-6
  doAssert abs(f1 - 0.8) < 1e-6

  let mp = metricPrecision()
  let mr = metricRecall()
  let mf = metricF1()
  resetAll([Metric(mp), Metric(mr), Metric(mf)])
  update(mp, pred, y)
  update(mr, pred, y)
  update(mf, pred, y)
  close(result(mp), float32(prec))
  close(result(mr), float32(rec))
  close(result(mf), float32(f1))

block macro_f1_metric:
  # 3 classes, prédictions parfaites
  var pred = zeros([3, 3])
  pred.basePtr[0] = 5; pred.basePtr[4] = 5; pred.basePtr[8] = 5
  var y = zeros([3, 1])
  y.basePtr[0] = 0; y.basePtr[1] = 1; y.basePtr[2] = 2
  doAssert abs(macroF1(pred, y, 3) - 1.0) < 1e-6
  let m = metricMacroF1(3)
  reset(m)
  update(m, pred, y)
  close(result(m), 1.0'f32)

block fit_with_f1_callback_path:
  ## Les métriques F1 apparaissent dans History.metricHistory via evaluate.
  setGlobalSeed(11)
  var X = empty([120, 2])
  var Y = empty([120, 1])
  for i in 0..<120:
    let c = i mod 2
    let sgn = if c == 0: 1.0 else: -1.0
    X.basePtr[i*2] = Scalar(sgn * 1.0)
    X.basePtr[i*2+1] = Scalar(sgn * 1.0)
    Y.basePtr[i] = Scalar(c)
  let ds = tensorDataset(X, Y)
  let (tr, te) = trainTestSplit(ds, 0.25'f32, newRng(11))
  let dlTr = dataLoader(tr, 16, true, rng = newRng(11))
  let dlTe = dataLoader(te, 16, false)
  let model = sequential(dense(2, 8), activationLayer("relu"),
                         dense(8, 1), activationLayer("sigmoid"))
  configure(model, adam(lr = 0.08'f32), lossBCE(),
            metrics = [Metric(metricAccuracy()), Metric(metricF1()),
                       Metric(metricPrecision())],
            diffMode = dmManual)
  let hist = fit(model, dlTr, epochs = 12, valDl = dlTe, verbose = false)
  doAssert hist.metricHistory.len == 12
  doAssert hist.metricHistory[^1].len >= 2
  var sawF1 = false
  var sawPrec = false
  for (n, _) in hist.metricHistory[^1]:
    if n == "f1": sawF1 = true
    if n == "precision": sawPrec = true
  doAssert sawF1 and sawPrec
  doAssert hist.valAcc[^1] > 0.8

echo "test_metrics_f1: ok"
