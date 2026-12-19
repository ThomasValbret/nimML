## Régressions. LinReg : QR/SVD robuste et chemin LU historique opt-in.
## LogReg : Adam full-batch via noyau adamPS (T6).
import std/math
import ../core/[alloc, tensor]
import ../ops/[gemm, linalg, simd, elementwise]

# ============================================================ LinearRegression
type
  LinearRegressionSolver* = enum
    lrAuto, lrQR, lrSVD, lrNormalEquations
  LinearRegression* = object
    w*: Tensor          # [D+1, 1] : poids + biais en dernière ligne
    r2*: float          # R² d'entraînement

proc r2scoreCompat*(pred, y: Tensor): float =
  if pred == nil or y == nil or pred.shape != y.shape or y.numel == 0:
    raise newException(ValueError,"r2: incompatible or empty tensors")
  let pred=pred.contiguous
  let y=y.contiguous
  var mean: float64 = 0
  for i in 0..<y.numel: mean += float64(y.basePtr[i])
  mean /= float64(y.numel)
  var sst, sse: float64 = 0
  for i in 0..<y.numel:
    let d = float64(y.basePtr[i]) - mean
    sst += d * d
    let e = float64(y.basePtr[i]) - float64(pred.basePtr[i])
    sse += e * e
  if sst == 0.0:
    if sse == 0.0: 1.0 else: 0.0
  else:
    1.0 - sse / sst

proc guardedNormalSolve(A,b:Tensor; maxCond:float64): Tensor =
  ## Conservative condition guard on the computed Gram matrix. A positive
  ## Gershgorin lower bound is sufficient; otherwise estimate ||G||∞||G^-1||∞
  ## using the same LU. A failed/suspect factorization returns nil.
  let n=A.shape[0]
  var upper=0.0; var lower=Inf
  for i in 0..<n:
    var off=0.0
    for j in 0..<n:
      let x=float64(A.basePtr[i*n+j])
      if classify(x) in {fcNan,fcInf,fcNegInf}: return nil
      if i!=j: off+=abs(x)
    let d=float64(A.basePtr[i*n+i])
    upper=max(upper,d+off); lower=min(lower,d-off)
  let f=empty(A.shape); f.copyInto(A)
  var piv:seq[int]
  if lu(f,piv)!=0: return nil
  if lower<=0 or upper/lower>maxCond:
    let inverse=eye(n)
    luSolve(inverse,f,piv)
    var invNorm=0.0
    for i in 0..<n:
      var rowSum=0.0
      for j in 0..<n: rowSum+=abs(float64(inverse.basePtr[i*n+j]))
      invNorm=max(invNorm,rowSum)
    let estimate=upper*invNorm
    if classify(estimate) in {fcNan,fcInf,fcNegInf} or estimate>maxCond: return nil
  result=empty(b.shape); result.copyInto(b)
  luSolve(result,f,piv)

proc fitLinearRegression*(X, y: Tensor, ridge = 0.0'f32;
                          solver=lrAuto; rcond=1e-10): LinearRegression =
  ## Résout min_w ||Xw - y||² + λ||w||²  (biais non régularisé).
  if X == nil or y == nil or X.shape.len != 2 or y.shape.len != 2 or
     y.shape != @[X.shape[0],1] or X.shape[0] == 0 or ridge < 0 or
     classify(ridge) in {fcNan,fcInf,fcNegInf} or
     classify(rcond) in {fcNan,fcInf,fcNegInf} or rcond<0 or rcond>=1:
    raise newException(ValueError,"linear regression: invalid data or ridge")
  let X=X.contiguous
  let y=y.contiguous
  let N = X.shape[0]
  let D = X.shape[1]
  var Xb = zeros([N, D + 1])
  let px = X.basePtr
  let pb = Xb.basePtr
  var maxX=1.0; var maxY=0.0
  for i in 0..<N:
    let v=float64(y.basePtr[i])
    if classify(v) in {fcNan,fcInf,fcNegInf}: raise newException(ValueError,"linear regression: non-finite target")
    maxY=max(maxY,abs(v))
    for j in 0..<D:
      let z=px[i*D+j]
      if classify(z) in {fcNan,fcInf,fcNegInf}: raise newException(ValueError,"linear regression: non-finite feature")
      maxX=max(maxX,abs(float64(z)))
      pb[i*(D+1)+j]=z
    pb[i*(D+1)+D]=1.0'f32
  var wv:Tensor
  # Preserve the fast GEMM path for ordinary well-conditioned tall problems;
  # refuse it when the Gram conditioning or dynamic range is suspect.
  let safeRange=float64(N)*maxX*max(maxX,maxY)+float64(ridge) < 8e37
  if solver==lrNormalEquations or
     (solver==lrAuto and (N>=D+1 or ridge>0) and safeRange and rcond<=1e-3):
    let XbT=empty([D+1,N])
    transpose2D(XbT,Xb)
    let A=zeros([D+1,D+1])
    matmul(A,XbT,Xb)
    for j in 0..<D: A.basePtr[j*(D+1)+j]+=ridge
    let b=zeros([D+1,1])
    matmul(b,XbT,y)
    if solver==lrNormalEquations: wv=solve(A,b)
    else: wv=guardedNormalSolve(A,b,256.0)
  if wv==nil:
    let methodKind=case solver
      of lrQR: lsQR
      of lrSVD: lsSVD
      else: lsAuto
    if ridge>0:
      # Ridge = augmented least squares; intercept column is not penalized.
      let design=zeros([N+D,D+1]); let rhs=zeros([N+D,1])
      copyMem(design.basePtr,Xb.basePtr,Xb.numel*sizeof(Scalar))
      copyMem(rhs.basePtr,y.basePtr,y.numel*sizeof(Scalar))
      for j in 0..<D: design.basePtr[(N+j)*(D+1)+j]=sqrt(ridge)
      wv=leastSquares(design,rhs,methodKind,rcond)
    else:
      wv=leastSquares(Xb,y,methodKind,rcond)
  result.w = wv
  let pred = zeros([N, 1])
  matmul(pred, Xb, wv)
  result.r2 = r2scoreCompat(pred, y)

proc predictLinearRegression*(m: LinearRegression, X: Tensor): Tensor =
  if X==nil or X.shape.len!=2 or m.w==nil or m.w.shape != @[X.shape[1]+1,1]:
    raise newException(ValueError,"linear prediction: incompatible features")
  let X=X.contiguous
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
  if X==nil or y==nil or X.shape.len!=2 or y.shape != @[X.shape[0],1] or
     X.shape[0]==0 or epochs<0 or lr<0 or l2<0 or
     classify(lr) in {fcNan,fcInf,fcNegInf} or classify(l2) in {fcNan,fcInf,fcNegInf}:
    raise newException(ValueError,"logistic regression: invalid data or hyperparameters")
  let X=X.contiguous
  let y=y.contiguous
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
  let z=zeros([N,1])
  let gLog=empty([N,1])
  let gw=zeros([D,1])
  let pg=gLog.basePtr
  let py=y.basePtr
  let normalizer=1.0'f32/Scalar(N)
  for t in 1..epochs:
    matmul(z, X, result.w)
    let pz=z.basePtr
    var gb: Scalar=0
    var lossSum=0.0
    for i in 0..<N:
      pz[i]+=result.b
      let zi=pz[i]
      # Match historical rounding in its finite range. Avoid conversion
      # of exp(-z) to Float32 infinity for extreme negative logits.
      let s=if zi < -80'f32:
              let e=exp(float64(zi))
              Scalar(e/(1.0+e))
            else: 1.0'f32/(1.0'f32+Scalar(exp(-float(zi))))
      pg[i]=normalizer*(s-py[i])
      gb+=pg[i]
      let zz=float64(zi); let yy=float64(py[i])
      lossSum+=max(zz,0.0)-zz*yy+ln(1.0+exp(-abs(zz)))
    matmul(gw,XT,gLog)
    if l2 > 0.0'f32:
      let pg = gw.basePtr
      let pw = result.w.basePtr
      let c = l2 / Scalar(N)
      for i in 0..<D: pg[i] += c * pw[i]
    let bc1 = Scalar(1.0 - pow(float64(b1), float64(t)))
    let bc2 = Scalar(1.0 - pow(float64(b2), float64(t)))
    adamPS(result.w.basePtr, gw.basePtr, mW.basePtr, vW.basePtr,
           D, lr, b1, b2, eps, bc1, bc2, 0.0'f32, false)
    let gbUpd = (mB*b1 + (1.0'f32-b1)*gb) / bc1
    let vbUpd = (vB*b2 + (1.0'f32-b2)*gb*gb) / bc2
    mB = mB*b1 + (1.0'f32-b1)*gb
    vB = vB*b2 + (1.0'f32-b2)*gb*gb
    result.b -= lr * gbUpd / (sqrt(vbUpd) + eps)
    result.losses.add(Scalar(lossSum/float64(N)))

proc predictLogisticProba*(m: LogisticRegression, X: Tensor): Tensor =
  if X==nil or X.shape.len!=2 or m.w==nil or m.w.shape!= @[X.shape[1],1]:
    raise newException(ValueError,"logistic prediction: incompatible features")
  let X=X.contiguous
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
