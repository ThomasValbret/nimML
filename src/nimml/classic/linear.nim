## Régressions. LinReg : forme fermée ridge via LU (T3).
## LogReg : Adam full-batch via noyau adamPS (T6).
import std/math
import ../core/[alloc, tensor]
import ../ops/[gemm, linalg, simd, elementwise, losses]

# ============================================================ LinearRegression
type
  LinearRegression* = object
    w*: Tensor          # [D+1, 1] : poids + biais en dernière ligne
    r2*: float          # R² d'entraînement

proc r2scoreCompat*(pred, y: Tensor): float =
  var mean: float64 = 0
  for i in 0..<y.numel: mean += float64(y.basePtr[i])
  mean /= float64(y.numel)
  var sst, sse: float64 = 0
  for i in 0..<y.numel:
    let d = float64(y.basePtr[i]) - mean
    sst += d * d
    let e = float64(y.basePtr[i] - pred.basePtr[i])
    sse += e * e
  if sst == 0.0:
    if sse == 0.0: 1.0 else: 0.0
  else:
    1.0 - sse / sst

proc fitLinearRegression*(X, y: Tensor, ridge = 0.0'f32): LinearRegression =
  ## Résout min_w ||Xw - y||² + λ||w||²  (biais non régularisé).
  doAssert X.shape.len == 2 and y.shape.len == 2 and y.shape[1] == 1
  let N = X.shape[0]
  let D = X.shape[1]
  var Xb = zeros([N, D + 1])
  let px = X.basePtr
  let pb = Xb.basePtr
  for i in 0..<N:
    for j in 0..<D: pb[i * (D + 1) + j] = px[i * D + j]
    pb[i * (D + 1) + D] = 1.0'f32
  var XbT = empty([D + 1, N])
  transpose2D(XbT, Xb)
  var A = zeros([D + 1, D + 1])
  matmul(A, XbT, Xb)
  let pa = A.basePtr
  for j in 0..<D:                       # ridge hors biais
    pa[j * (D + 1) + j] += ridge
  var b = zeros([D + 1, 1])
  matmul(b, XbT, y)
  let wv = solve(A, b)
  result.w = wv
  let pred = zeros([N, 1])
  matmul(pred, Xb, wv)
  result.r2 = r2scoreCompat(pred, y)

proc predictLinearRegression*(m: LinearRegression, X: Tensor): Tensor =
  let N = X.shape[0]
  let D = X.shape[1]
  var Xb = zeros([N, D + 1])
  let px = X.basePtr
  let pb = Xb.basePtr
  for i in 0..<N:
    for j in 0..<D: pb[i * (D + 1) + j] = px[i * D + j]
    pb[i * (D + 1) + D] = 1.0'f32
  result = zeros([N, 1])
  matmul(result, Xb, m.w)

# ============================================================ LogisticRegression
type
  LogisticRegression* = object
    w*: Tensor          # [D, 1]
    b*: Scalar
    losses*: seq[float32]

proc fitLogisticRegression*(X, y: Tensor, epochs = 400, lr = 0.1'f32,
                            l2 = 0.0'f32): LogisticRegression =
  doAssert X.shape.len == 2 and y.shape.len == 2
  let N = X.shape[0]
  let D = X.shape[1]
  result.w = zeros([D, 1])
  result.b = 0.0'f32
  var mW = zeros([D, 1])
  var vW = zeros([D, 1])
  var mB: Scalar = 0
  var vB: Scalar = 0
  let b1 = 0.9'f32
  let b2 = 0.999'f32
  let eps = 1e-8'f32
  var XT = empty([D, N])
  transpose2D(XT, X)
  for t in 1..epochs:
    var z = zeros([N, 1])
    matmul(z, X, result.w)
    let pz = z.basePtr
    for i in 0..<N: pz[i] += result.b
    # gradient logits → poids via Xᵀ·g (correctif vs plan qui appliquait g sur D)
    let gLog = bceLogitsGrad(z, y)
    var gw = zeros([D, 1])
    matmul(gw, XT, gLog)
    if l2 > 0.0'f32:
      let pg = gw.basePtr
      let pw = result.w.basePtr
      let c = l2 / Scalar(N)
      for i in 0..<D: pg[i] += c * pw[i]
    let bc1 = Scalar(1.0 - pow(float64(b1), float64(t)))
    let bc2 = Scalar(1.0 - pow(float64(b2), float64(t)))
    adamPS(result.w.basePtr, gw.basePtr, mW.basePtr, vW.basePtr,
           D, lr, b1, b2, eps, bc1, bc2, 0.0'f32, false)
    var gb: Scalar = 0
    for i in 0..<N: gb += gLog.basePtr[i]
    let gbUpd = (mB*b1 + (1.0'f32-b1)*gb) / bc1
    let vbUpd = (vB*b2 + (1.0'f32-b2)*gb*gb) / bc2
    mB = mB*b1 + (1.0'f32-b1)*gb
    vB = vB*b2 + (1.0'f32-b2)*gb*gb
    result.b -= lr * gbUpd / (sqrt(vbUpd) + eps)
    let L = bceLogitsLoss(z, y)
    result.losses.add(L.basePtr[0])

proc predictLogisticProba*(m: LogisticRegression, X: Tensor): Tensor =
  let N = X.shape[0]
  result = zeros([N, 1])
  matmul(result, X, m.w)
  let p = result.basePtr
  for i in 0..<N: p[i] += m.b
  sigmoidInPlace(result)

proc predictLogistic*(m: LogisticRegression, X: Tensor): Tensor =
  result = predictLogisticProba(m, X)
  let p = result.basePtr
  for i in 0..<result.numel: p[i] = if p[i] >= 0.5'f32: 1.0'f32 else: 0.0'f32
