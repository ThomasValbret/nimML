## Algèbre linéaire dense : LU, solve, inv, Cholesky, Jacobi eigh, QR/SVD.
import std/math
import ../core/tensor
import ./simd

proc transpose2D*(dst, src: Tensor) =
  doAssert src.shape.len == 2 and dst.shape.len == 2
  let M = src.shape[0]; let N = src.shape[1]
  doAssert dst.shape == @[N, M]
  let sc = src.contiguous
  let ps = sc.basePtr; let pd = dst.basePtr
  const BS = 32
  var bi = 0
  while bi < M:
    let mi = min(BS, M - bi)
    var bj = 0
    while bj < N:
      let nj = min(BS, N - bj)
      for i in bi ..< bi + mi:
        for j in bj ..< bj + nj:
          pd[j * M + i] = ps[i * N + j]
      bj += BS
    bi += BS

proc lu*(A: Tensor, pivot: var seq[int]): int =
  ## LU en place, pivot partiel. Retourne 0 si succès, 1 si singulière.
  doAssert A.shape.len == 2 and A.shape[0] == A.shape[1]
  let n = A.shape[0]
  pivot = newSeq[int](n)
  let p = A.basePtr
  for k in 0..<n:
    var maxv = abs(p[k * n + k])
    var maxi = k
    for i in k + 1 ..< n:
      let v = abs(p[i * n + k])
      if v > maxv: maxv = v; maxi = i
    pivot[k] = maxi
    if maxv < 1e-20: return 1
    if maxi != k:
      for j in 0..<n: swap(p[k * n + j], p[maxi * n + j])
    let akk = p[k * n + k]
    let len = n - k - 1
    if len <= 0: continue
    let rowk = offsetPtr(p, k * n + k + 1)
    # séquentiel : dépendances entre lignes OK, axpyPS suffit
    for ii in 0..<len:
      let i = k + 1 + ii
      let lik = p[i * n + k]
      if lik != 0.0:
        let f = lik / akk
        p[i * n + k] = f
        axpyPS(offsetPtr(p, i * n + k + 1), rowk, -f, n - k - 1)
  return 0

proc luSolve*(x, LU: Tensor, pivot: seq[int]) =
  ## Resolve one or several contiguous RHS columns in place.
  if LU == nil or LU.shape.len != 2 or LU.shape[0] != LU.shape[1] or
     x == nil or x.shape.len notin [1,2] or x.shape[0] != LU.shape[0] or
     not x.isContiguous or not LU.isContiguous or sameBuffer(x,LU) or
     pivot.len != LU.shape[0]:
    raise newException(ValueError,"luSolve: invalid or aliased operands")
  let n = LU.shape[0]
  let nr = if x.shape.len == 1: 1 else: x.shape[1]
  let pl = LU.basePtr
  let px = x.basePtr
  for k in 0..<n:
    if pivot[k] < k or pivot[k] >= n or pl[k*n+k] == 0:
      raise newException(ValueError,"luSolve: invalid pivot or singular LU")
  # lu swaps complete rows, including the already computed columns of L.
  # Apply the complete permutation P before forward substitution with L.
  for k in 0..<n:
    if pivot[k] != k:
      for c in 0..<nr: swap(px[k*nr+c],px[pivot[k]*nr+c])
  for k in 0..<n:
    for c in 0..<nr:
      let yk=px[k*nr+c]
      if yk != 0:
        for i in k+1..<n: px[i*nr+c]-=pl[i*n+k]*yk
  for k in countdown(n-1,0):
    for c in 0..<nr:
      let s=px[k*nr+c]/pl[k*n+k]
      px[k*nr+c]=s
      if s != 0:
        for i in 0..<k: px[i*nr+c]-=pl[i*n+k]*s

proc solve*(A, b: Tensor): Tensor =
  if A == nil or A.shape.len != 2 or A.shape[0] != A.shape[1] or
     b == nil or b.shape.len notin [1,2] or b.shape[0] != A.shape[0]:
    raise newException(ValueError,"solve: incompatible matrix/RHS")
  var luA = empty(A.shape); luA.copyInto(A)
  var piv: seq[int]
  if lu(luA, piv) != 0:
    raise newException(ValueError, "solve: matrice singulière")
  result = empty(b.shape); result.copyInto(b)
  luSolve(result, luA, piv)

proc inv*(A: Tensor): Tensor =
  let n = A.shape[0]
  doAssert A.shape.len == 2 and A.shape[1] == n
  var luA = empty(A.shape); luA.copyInto(A)
  var piv: seq[int]
  if lu(luA, piv) != 0:
    raise newException(ValueError, "inv: matrice singulière")
  result = zeros([n, n])
  var e = zeros([n])
  let er = e.basePtr
  let pr = result.basePtr
  for j in 0..<n:
    for i in 0..<n: er[i] = 0.0
    er[j] = 1.0
    luSolve(e, luA, piv)
    for i in 0..<n: pr[i * n + j] = er[i]

proc cholesky*(A: Tensor): Tensor =
  ## A définie positive -> L telle que A = L * L^T.
  doAssert A.shape.len == 2 and A.shape[0] == A.shape[1]
  let n = A.shape[0]
  result = zeros([n, n])
  let pa = A.basePtr
  let pl = result.basePtr
  for j in 0..<n:
    var s = pa[j * n + j]
    if j > 0:
      s -= dotRangePS(offsetPtr(pl, j * n), offsetPtr(pl, j * n), j)
    if s <= 0.0:
      raise newException(ValueError, "cholesky: non définie positive")
    let ljj = sqrt(s)
    pl[j * n + j] = ljj
    let invLjj = 1.0 / ljj
    for i in j + 1 ..< n:
      var t = pa[i * n + j]
      if j > 0:
        t -= dotRangePS(offsetPtr(pl, i * n), offsetPtr(pl, j * n), j)
      pl[i * n + j] = t * invLjj

proc eighImpl[T:float32|float64](A: TensorOf[T], eigvals, eigvecs: var TensorOf[T],
           maxSweeps:int, tol:float64) =
  ## Symmetric cyclic Jacobi in FP64 with a relative off-diagonal tolerance.
  if A == nil or A.shape.len != 2 or A.shape[0] != A.shape[1] or
     maxSweeps < 1 or classify(tol) in {fcNan,fcInf,fcNegInf} or tol<=0:
    raise newException(ValueError,"eigh: invalid shape or tolerance")
  let n = A.shape[0]
  let ac = A.contiguous
  let B = emptyOf[float64](A.shape)
  let V = zerosOf[float64](A.shape)
  let pb=B.basePtr; let pv=V.basePtr
  var scale=0.0
  for i in 0..<A.numel:
    let x=float64(ac.basePtr[i])
    if classify(x) in {fcNan,fcInf,fcNegInf}:
      raise newException(ValueError,"eigh: non-finite matrix")
    scale=max(scale,abs(x))
    pb[i]=x
  for i in 0..<n: pv[i*n+i]=1.0
  if scale>0:
    for i in 0..<A.numel: pb[i]/=scale
  for i in 0..<n:
    for j in i+1..<n:
      if abs(pb[i*n+j]-pb[j*n+i])>tol:
        raise newException(ValueError,"eigh: expected a symmetric matrix")
      let value=(pb[i*n+j]+pb[j*n+i])*0.5
      pb[i*n+j]=value; pb[j*n+i]=value
  var converged=false
  for sweep in 0..maxSweeps:
    var off=0.0
    var diag=0.0
    for p in 0..<n:
      diag+=pb[p*n+p]*pb[p*n+p]
      for q in p+1..<n: off+=pb[p*n+q]*pb[p*n+q]
    if sqrt(2.0*off)<=tol*sqrt(diag+2.0*off):
      converged=true
      break
    if sweep==maxSweeps: break
    for p in 0..<n:
      for q in p+1..<n:
        let apq=pb[p*n+q]
        if abs(apq)<1e-30: continue
        let app=pb[p*n+p]; let aqq=pb[q*n+q]
        let z=(aqq-app)/(2.0*apq)
        let az=abs(z)
        let sg=if z>=0: 1.0 else: -1.0
        let t=if az>1: sg*(1.0/az)/(1.0+sqrt(1.0+(1.0/az)*(1.0/az)))
              else: sg/(az+sqrt(1.0+az*az))
        let c=1.0/sqrt(1.0+t*t); let s=t*c
        pb[p*n+p]=app-t*apq; pb[q*n+q]=aqq+t*apq
        pb[p*n+q]=0.0; pb[q*n+p]=0.0
        for i in 0..<n:
          if i==p or i==q: continue
          let bip=pb[i*n+p]; let biq=pb[i*n+q]
          let nip=c*bip-s*biq; let niq=s*bip+c*biq
          pb[i*n+p]=nip; pb[p*n+i]=nip
          pb[i*n+q]=niq; pb[q*n+i]=niq
        for i in 0..<n:
          let a=pv[i*n+p]; let b=pv[i*n+q]
          pv[i*n+p]=c*a-s*b; pv[i*n+q]=s*a+c*b
  if not converged: raise newException(ValueError,"eigh: Jacobi did not converge")
  eigvals=emptyOf[T]([n])
  for i in 0..<n:
    let value=pb[i*n+i]*scale
    when T is float32:
      if abs(value)>3.4028234663852886e38:
        raise newException(ValueError,"eigh: eigenvalue outside Float32")
    else:
      if classify(value) in {fcNan,fcInf,fcNegInf}:
        raise newException(ValueError,"eigh: eigenvalue outside Float64")
    eigvals.basePtr[i]=T(value)
  when T is float64:
    eigvecs=V
  else:
    eigvecs=emptyOf[T]([n,n])
    for i in 0..<n*n: eigvecs.basePtr[i]=T(pv[i])

proc eigh*(A: Tensor, eigvals, eigvecs: var Tensor,
           maxSweeps=60,tol=1e-7) =
  eighImpl(A,eigvals,eigvecs,maxSweeps,tol)

proc eigh64*(A: TensorOf[float64], eigvals,eigvecs: var TensorOf[float64],
             maxSweeps=80,tol=1e-12) =
  ## Same relative Jacobi solver without narrowing eigenvalues or vectors.
  eighImpl(A,eigvals,eigvecs,maxSweeps,tol)

import ./decompositions
export decompositions
