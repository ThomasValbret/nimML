import std/math
import nimml

setGlobalSeed(99)

proc blobs(n: int, k: int, spread: float32): tuple[X: Tensor, y: Tensor] =
  ## k blobs gaussiens 2D bien séparés
  var X = empty([n, 2])
  var y = zeros([n, 1])
  let cx = [0.0'f32, 5.0, -5.0, 5.0, -5.0]
  let cy = [5.0'f32, -5.0, -5.0, 5.0, 5.0]
  for i in 0..<n:
    let c = i mod k
    X.basePtr[i*2] = cx[c] + spread * globalRng().normal()
    X.basePtr[i*2+1] = cy[c] + spread * globalRng().normal()
    y.basePtr[i] = Scalar(c)
  (X, y)

proc holdoutSplit(X, y: Tensor, testFrac: float32, seed: uint64):
    tuple[Xtr, ytr, Xte, yte: Tensor] =
  let ds = tensorDataset(X, y)
  let (tr, te) = trainTestSplit(ds, testFrac, newRng(seed))
  let Ntr = tr.len
  let Nte = te.len
  let D = X.shape[1]
  var Xtr = empty([Ntr, D]); var ytr = zeros([Ntr, 1])
  var Xte = empty([Nte, D]); var yte = zeros([Nte, 1])
  for i in 0..<Ntr:
    let (xi, yi) = tr.get(i)
    for j in 0..<D: Xtr.basePtr[i*D + j] = xi.basePtr[j]
    ytr.basePtr[i] = yi.basePtr[0]
  for i in 0..<Nte:
    let (xi, yi) = te.get(i)
    for j in 0..<D: Xte.basePtr[i*D + j] = xi.basePtr[j]
    yte.basePtr[i] = yi.basePtr[0]
  (Xtr, ytr, Xte, yte)

# ------------------------------------------------- LinearRegression exact
block linreg_exact:
  const N = 200
  var X = empty([N, 1]); X.randomUniformInPlace(-3.0, 3.0)
  var Y = zeros([N, 1])
  for i in 0..<N: Y.basePtr[i] = 2.5'f32 * X.basePtr[i] + 1.0'f32
  let m = fitLinearRegression(X, Y)
  doAssert abs(m.w.basePtr[0] - 2.5) < 1e-3
  doAssert abs(m.w.basePtr[1] - 1.0) < 1e-3
  doAssert m.r2 > 0.9999
  echo "✔ LinearRegression exact : w=", m.w.basePtr[0], " b=", m.w.basePtr[1]

block linreg_ridge:
  # données colinéaires : ridge doit stabiliser (matrice mal conditionnée)
  var X = zeros([50, 2])
  for i in 0..<50:
    X.basePtr[i*2] = Scalar(i); X.basePtr[i*2+1] = Scalar(i)
  var Y = zeros([50, 1])
  for i in 0..<50: Y.basePtr[i] = Scalar(i)
  let m = fitLinearRegression(X, Y, 0.1'f32)
  let p = predictLinearRegression(m, X)
  doAssert r2scoreCompat(p, Y) > 0.99
  echo "✔ Ridge colinéaire OK, R²=", r2scoreCompat(p, Y)

# ------------------------------------------------- LogisticRegression (hold-out)
block logreg:
  let (X, y) = blobs(300, 2, 0.8)
  let (Xtr, ytr, Xte, yte) = holdoutSplit(X, y, 0.25'f32, 11)
  let m = fitLogisticRegression(Xtr, ytr, epochs = 500, lr = 0.1'f32)
  let pred = predictLogistic(m, Xte)
  var ok = 0
  for i in 0..<Xte.shape[0]:
    if pred.basePtr[i] == yte.basePtr[i]: inc ok
  let acc = float(ok) / float(Xte.shape[0])
  doAssert acc > 0.9
  echo "✔ LogisticRegression holdout acc=", acc

# ------------------------------------------------- KMeans
block kmeans_blobs:
  let (X, yTrue) = blobs(450, 3, 0.5)
  let km = fitKMeans(X, 3, iters = 50, rng = newRng(5))
  doAssert km.inertia < 450.0 * 0.5 * 0.5 * 4.0
  let assign = predictKMeans(km, X)
  var bestAcc = 0.0
  proc perms(s: seq[int]): seq[seq[int]] =
    if s.len <= 1: return @[s]
    for i in 0..<s.len:
      let rest = s[0..<i] & s[i+1..^1]
      for p in perms(rest): result.add(@[s[i]] & p)
  for p in perms(@[0, 1, 2]):
    var ok = 0
    for i in 0..<450:
      if p[assign[i]] == int(yTrue.basePtr[i]): inc ok
    bestAcc = max(bestAcc, float(ok) / 450.0)
  doAssert bestAcc > 0.95
  echo "✔ KMeans pureté=", bestAcc, " inertia=", km.inertia, " iters=", km.nIter

# ------------------------------------------------- KNN (hold-out)
block knn_blobs:
  let (X, y) = blobs(400, 3, 0.6)
  let (Xtr, ytr, Xte, yte) = holdoutSplit(X, y, 0.25'f32, 21)
  let knn = fitKNN(Xtr, ytr, 5)
  let pred = knnPredict(knn, Xte)
  var ok = 0
  for i in 0..<Xte.shape[0]:
    if pred.basePtr[i] == yte.basePtr[i]: inc ok
  let acc = float(ok) / float(Xte.shape[0])
  doAssert acc > 0.9
  echo "✔ KNN holdout acc=", acc

block knn_regress:
  var X = zeros([10, 1])
  for i in 0..<10: X.basePtr[i] = Scalar(i)
  let y = full([10, 1], 7.0)
  let knn = fitKNN(X, y, 3)
  let q = full([1, 1], 4.5)
  let p = knnPredict(knn, q, classify = false)
  doAssert abs(p.basePtr[0] - 7.0) < 1e-5
  echo "✔ KNN régression OK"

# ------------------------------------------------- GaussianNB (hold-out + zero-var feature)
block gnb:
  let (X, y) = blobs(300, 3, 0.5)
  let (Xtr, ytr, Xte, yte) = holdoutSplit(X, y, 0.25'f32, 31)
  let nb = fitGaussianNB(Xtr, ytr)
  let pred = predictGaussianNB(nb, Xte)
  var ok = 0
  for i in 0..<Xte.shape[0]:
    if pred.basePtr[i] == yte.basePtr[i]: inc ok
  let acc = float(ok) / float(Xte.shape[0])
  doAssert acc > 0.9
  echo "✔ GaussianNB holdout acc=", acc

block gnb_zero_var:
  # feature constante + classes présentes → smoothing évite crash / NaN
  var X = zeros([40, 2])
  var y = zeros([40, 1])
  for i in 0..<40:
    X.basePtr[i*2] = Scalar(i mod 2) * 3.0
    X.basePtr[i*2+1] = 1.0   # variance nulle
    y.basePtr[i] = Scalar(i mod 2)
  let nb = fitGaussianNB(X, y, smoothing = 1e-6'f32)
  let pred = predictGaussianNB(nb, X)
  var ok = 0
  for i in 0..<40:
    if pred.basePtr[i] == y.basePtr[i]: inc ok
  doAssert float(ok) / 40.0 > 0.9
  echo "✔ GaussianNB zero-variance OK"

# ------------------------------------------------- DecisionTree : XOR
block tree_xor:
  var X = empty([8, 2])
  var Y = empty([8, 1])
  let pts = [[0.0,0.0],[0.0,1.0],[1.0,0.0],[1.0,1.0],
             [0.1,0.05],[0.05,0.9],[0.9,0.1],[0.95,0.95]]
  for i in 0..<8:
    X.basePtr[i*2] = pts[i][0]; X.basePtr[i*2+1] = pts[i][1]
    let a = int(pts[i][0] + 0.5); let b = int(pts[i][1] + 0.5)
    Y.basePtr[i] = Scalar(a xor b)
  let t = fitDecisionTree(X, Y, tkClassify, maxDepth = 4, minSamples = 1)
  let pred = predictTree(t, X)
  for i in 0..<8:
    doAssert abs(pred.basePtr[i] - Y.basePtr[i]) < 1e-6
  echo "✔ DecisionTree XOR parfait"

block tree_regression:
  var X = empty([40, 1]); X.randomUniformInPlace(0.0, 4.0)
  var Y = zeros([40, 1])
  for i in 0..<40: Y.basePtr[i] = X.basePtr[i] * X.basePtr[i]
  let t = fitDecisionTree(X, Y, tkRegress, maxDepth = 6, minSamples = 2)
  let pred = predictTree(t, X)
  let r2 = r2scoreCompat(pred, Y)
  doAssert r2 > 0.9
  echo "✔ DecisionTree régression R²=", r2

# ------------------------------------------------- RandomForest (hold-out)
block forest:
  let (X, y) = blobs(400, 3, 0.7)
  let (Xtr, ytr, Xte, yte) = holdoutSplit(X, y, 0.25'f32, 41)
  let rf = fitRandomForest(Xtr, ytr, tkClassify, nTrees = 15,
                           maxDepth = 8, rng = newRng(3))
  let pred = predictForest(rf, Xte)
  var ok = 0
  for i in 0..<Xte.shape[0]:
    if pred.basePtr[i] == yte.basePtr[i]: inc ok
  let acc = float(ok) / float(Xte.shape[0])
  doAssert acc > 0.85
  echo "✔ RandomForest holdout acc=", acc

# ------------------------------------------------- PCA
block pca_line:
  const N = 300
  var X = empty([N, 3])
  for i in 0..<N:
    let t = globalRng().normal()
    X.basePtr[i*3] = 3.0'f32 * t
    X.basePtr[i*3+1] = 1.5'f32 * t
    X.basePtr[i*3+2] = -2.0'f32 * t
  let p = fitPCA(X, 2)
  doAssert p.explained[0] > 0.999
  let p1 = fitPCA(X, 1)
  let Z = pcaTransform(p1, X)
  let Xr = pcaInverse(p1, Z)
  var err: float64 = 0
  var tot: float64 = 0
  for i in 0..<X.numel:
    let d = float64(X.basePtr[i] - Xr.basePtr[i])
    err += d * d
    tot += float64(X.basePtr[i]) * float64(X.basePtr[i])
  doAssert err / tot < 1e-4
  echo "✔ PCA explained[0]=", p.explained[0], " err_rel=", err / tot

block pca_orthog:
  var X = zeros([100, 2])
  for i in 0..<100:
    X.basePtr[i*2] = 10.0'f32 * globalRng().normal()
    X.basePtr[i*2+1] = 0.5'f32 * globalRng().normal()
  let p = fitPCA(X, 2)
  doAssert p.explained[0] > 0.95
  echo "✔ PCA orthogonale explained[0]=", p.explained[0]

echo "✔ T9 OK"
