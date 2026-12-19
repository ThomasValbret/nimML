## Thin Householder QR, one-sided Jacobi SVD, and least squares.
## Internal FP64, public Float32 tensors; no mandatory external BLAS.
import std/[math, algorithm]
import ../core/[alloc, tensor]
import ../parallel/pool

type
  LeastSquaresMethod* = enum
    lsAuto, lsQR, lsSVD
  QrFactors* = object
    q*, r*: Tensor
  SvdFactors* = object
    u*, s*, vt*: Tensor
  QrWork = object
    a, tau: TensorOf[float64]  # transposed/column-major working array
    m, n, k: int
  SvdWork = object
    u, s, vt: TensorOf[float64]

const MaxF32 = 3.4028234663852886e38

proc finite64(x: float64): bool {.inline.} =
  classify(x) notin {fcNan,fcInf,fcNegInf}

proc checkedF32(x: float64): Scalar =
  if not finite64(x) or abs(x)>MaxF32:
    raise newException(ValueError,"decomposition: result outside finite Float32")
  Scalar(x)

proc requireMatrix(a: Tensor) =
  if a == nil or a.shape.len != 2:
    raise newException(ValueError,"decomposition: expected a matrix")

proc toF32(a: TensorOf[float64]): Tensor =
  result = empty(a.shape)
  for i in 0..<a.numel: result.basePtr[i] = checkedF32(a.basePtr[i])

proc factorQr(a: Tensor): QrWork =
  requireMatrix(a)
  let ac = a.contiguous
  let m = a.shape[0]; let n = a.shape[1]; let k = min(m,n)
  result.m = m; result.n = n; result.k = k
  result.a = emptyOf[float64]([n,m])
  result.tau = zerosOf[float64]([k])
  let p = result.a.basePtr; let ta = result.tau.basePtr
  for i in 0..<m:
    for j in 0..<n:
      let v = float64(ac.basePtr[i*n+j])
      if not finite64(v): raise newException(ValueError,"QR: non-finite matrix")
      p[j*m+i] = v
  for j in 0..<k:
    let base = j*m
    var ss = 0.0
    for i in j..<m: ss += p[base+i]*p[base+i]
    let norm = sqrt(ss)
    if norm == 0: continue
    let x0 = p[base+j]
    let beta = if x0>=0: -norm else: norm
    let tau = (beta-x0)/beta
    let den = x0-beta
    for i in j+1..<m: p[base+i] /= den
    p[base+j] = beta
    ta[j] = tau
    # Each trailing column is independent, preserving inner dot order.
    let first = j+1
    parallelForWork(n-first,float64(n-first)*float64(m-j)*2.0,
      proc(t0,t1:int) {.gcsafe.} =
        for c in first+t0..<first+t1:
          let off = c*m
          var dot = p[off+j]
          for i in j+1..<m: dot += p[base+i]*p[off+i]
          dot *= tau
          p[off+j] -= dot
          for i in j+1..<m: p[off+i] -= dot*p[base+i])

proc qrThin*(a: Tensor): QrFactors =
  ## A = Q R, Q shape [m,min(m,n)], R [min(m,n),n].
  ## Rank-deficient and empty matrices are supported; no pivoting.
  let f = factorQr(a)
  let m=f.m; let n=f.n; let k=f.k
  let p=f.a.basePtr; let ta=f.tau.basePtr
  let q = zerosOf[float64]([k,m])
  let pq=q.basePtr
  for j in 0..<k: pq[j*m+j]=1.0
  for j in countdown(k-1,0):
    let tau=ta[j]
    if tau==0: continue
    for c in j..<k:
      let off=c*m
      var dot=pq[off+j]
      for i in j+1..<m: dot+=p[j*m+i]*pq[off+i]
      dot*=tau
      pq[off+j]-=dot
      for i in j+1..<m: pq[off+i]-=dot*p[j*m+i]
  result.q=empty([m,k])
  result.r=zeros([k,n])
  for i in 0..<m:
    for j in 0..<k: result.q.basePtr[i*k+j]=checkedF32(pq[j*m+i])
  for i in 0..<k:
    for j in i..<n: result.r.basePtr[i*n+j]=checkedF32(p[j*m+i])

proc svdWork(a: Tensor; maxSweeps: int; tol: float64): SvdWork =
  requireMatrix(a)
  if maxSweeps<1 or not finite64(tol) or tol<=0 or tol>=1:
    raise newException(ValueError,"SVD: invalid sweeps/tolerance")
  let ac=a.contiguous
  let rows=a.shape[0]; let cols=a.shape[1]
  let m=max(rows,cols); let n=min(rows,cols)
  let transposed=rows<cols
  let b=emptyOf[float64]([n,m])
  let v=zerosOf[float64]([n,n])
  let pb=b.basePtr; let pv=v.basePtr
  var scale=0.0
  for i in 0..<m:
    for j in 0..<n:
      let x=float64(ac.basePtr[if transposed: j*cols+i else: i*cols+j])
      if not finite64(x): raise newException(ValueError,"SVD: non-finite matrix")
      pb[j*m+i]=x
      scale=max(scale,abs(x))
  for j in 0..<n: pv[j*n+j]=1.0
  if scale>0:
    for i in 0..<b.numel: pb[i]/=scale
  var converged=n<=1 or scale==0
  var maxNorm=0.0
  for j in 0..<n:
    var ss=0.0
    for i in 0..<m: ss+=pb[j*m+i]*pb[j*m+i]
    maxNorm=max(maxNorm,ss)
  # Below this FP64-scale floor the singular direction is numerically zero.
  let floor=maxNorm*1e-30
  for _ in 0..<maxSweeps:
    if converged: break
    converged=true
    for p in 0..<n:
      for q in p+1..<n:
        let po=p*m; let qo=q*m
        var aa=0.0; var bb=0.0; var ab=0.0
        for i in 0..<m:
          let x=pb[po+i]; let y=pb[qo+i]
          aa+=x*x; bb+=y*y; ab+=x*y
        if aa<=floor or bb<=floor or abs(ab)<=tol*sqrt(aa)*sqrt(bb): continue
        converged=false
        let z=(bb-aa)/(2.0*ab)
        let az=abs(z)
        let sign=(if z>=0: 1.0 else: -1.0)
        let t=if az>1: sign*(1.0/az)/(1.0+sqrt(1.0+(1.0/az)*(1.0/az)))
              else: sign/(az+sqrt(1.0+az*az))
        let c=1.0/sqrt(1.0+t*t); let s=t*c
        for i in 0..<m:
          let x=pb[po+i]; let y=pb[qo+i]
          pb[po+i]=c*x-s*y; pb[qo+i]=s*x+c*y
        for i in 0..<n:
          let x=pv[p*n+i]; let y=pv[q*n+i]
          pv[p*n+i]=c*x-s*y; pv[q*n+i]=s*x+c*y
  if not converged:
    raise newException(ValueError,"SVD: Jacobi did not converge")
  var sigma=newSeq[float64](n)
  var order=newSeq[int](n)
  for j in 0..<n:
    var ss=0.0
    for i in 0..<m: ss+=pb[j*m+i]*pb[j*m+i]
    sigma[j]=sqrt(ss)
    order[j]=j
  order.sort(proc(x,y:int):int = cmp(sigma[y],sigma[x]))
  result.u=zerosOf[float64]([rows,n])
  result.s=zerosOf[float64]([n])
  result.vt=zerosOf[float64]([n,cols])
  let pu=result.u.basePtr; let ps=result.s.basePtr; let pt=result.vt.basePtr
  # Orthonormal completion for zero singular directions on the tall side.
  let basis=zerosOf[float64]([n,m])
  let pc=basis.basePtr
  for j in 0..<n:
    let src=order[j]
    let norm=sigma[src]
    if norm>sqrt(floor):
      ps[j]=norm*scale
      for i in 0..<m: pc[j*m+i]=pb[src*m+i]/norm
    else:
      var axis=0; var best=Inf
      for i in 0..<m:
        var used=0.0
        for h in 0..<j: used+=pc[h*m+i]*pc[h*m+i]
        if used<best: best=used; axis=i
      pc[j*m+axis]=1.0
      for _ in 0..<2:
        for h in 0..<j:
          var dot=0.0
          for i in 0..<m: dot+=pc[h*m+i]*pc[j*m+i]
          for i in 0..<m: pc[j*m+i]-=dot*pc[h*m+i]
      var ss=0.0
      for i in 0..<m: ss+=pc[j*m+i]*pc[j*m+i]
      if ss<=1e-24: raise newException(ValueError,"SVD: orthogonal completion failed")
      for i in 0..<m: pc[j*m+i]/=sqrt(ss)
    if transposed:
      for i in 0..<rows: pu[i*n+j]=pv[src*n+i]
      for i in 0..<cols: pt[j*cols+i]=pc[j*m+i]
    else:
      for i in 0..<rows: pu[i*n+j]=pc[j*m+i]
      for i in 0..<cols: pt[j*cols+i]=pv[src*n+i]

proc svdThin*(a: Tensor; maxSweeps=80; tol=1e-12): SvdFactors =
  ## A = U diag(s) Vt; sorted singular values, thin orthonormal factors.
  ## Direct Jacobi on A (not A^T A); raises if convergence fails.
  let f=svdWork(a,maxSweeps,tol)
  SvdFactors(u:toF32(f.u),s:toF32(f.s),vt:toF32(f.vt))

proc leastSquares*(a,b: Tensor; solver=lsAuto; rcond=1e-10): Tensor =
  ## min ||A X - B||_2; vector/matrix RHS. Auto uses Householder QR on
  ## full-rank tall matrices, direct SVD minimum-norm otherwise.
  requireMatrix(a)
  if b==nil or b.shape.len notin [1,2] or b.shape[0]!=a.shape[0] or
     not finite64(rcond) or rcond<0 or rcond>=1:
    raise newException(ValueError,"leastSquares: invalid RHS/rcond")
  let m=a.shape[0]; let n=a.shape[1]
  let nr=if b.shape.len==1: 1 else: b.shape[1]
  let bc=b.contiguous
  for i in 0..<bc.numel:
    if not finite64(float64(bc.basePtr[i])):
      raise newException(ValueError,"leastSquares: non-finite RHS")
  let shape=if b.shape.len==1: @[n] else: @[n,nr]
  if solver==lsQR and m<n: raise newException(ValueError,"leastSquares QR: requires m >= n")
  if n==0 or nr==0 or m==0: return zeros(shape)
  if solver!=lsSVD and m>=n:
    let f=factorQr(a)
    let p=f.a.basePtr; let ta=f.tau.basePtr
    var largest=0.0
    for j in 0..<n: largest=max(largest,abs(p[j*m+j]))
    var rankOk=largest>0
    for j in 0..<n:
      if abs(p[j*m+j])<=rcond*largest: rankOk=false
    if rankOk:
      let work=emptyOf[float64]([nr,m])
      let w=work.basePtr
      for j in 0..<nr:
        for i in 0..<m: w[j*m+i]=float64(bc.basePtr[i*nr+j])
      for j in 0..<n:
        for c in 0..<nr:
          let off=c*m
          var dot=w[off+j]
          for i in j+1..<m: dot+=p[j*m+i]*w[off+i]
          dot*=ta[j]
          w[off+j]-=dot
          for i in j+1..<m: w[off+i]-=dot*p[j*m+i]
      result=empty(shape)
      for c in 0..<nr:
        for i in countdown(n-1,0):
          var s=w[c*m+i]
          for j in i+1..<n: s-=p[j*m+i]*w[c*m+j]
          w[c*m+i]=s/p[i*m+i]
        for j in 0..<n: result.basePtr[j*nr+c]=checkedF32(w[c*m+j])
      return
    if solver==lsQR: raise newException(ValueError,"leastSquares QR: rank deficient")
  let f=svdWork(a,80,1e-12)
  let k=min(m,n)
  let pu=f.u.basePtr; let ps=f.s.basePtr; let pt=f.vt.basePtr
  let coefficients=zerosOf[float64]([k,nr])
  let pc=coefficients.basePtr
  let cutoff=ps[0]*rcond
  for j in 0..<k:
    if ps[j]<=cutoff or ps[j]==0: continue
    for c in 0..<nr:
      var dot=0.0
      for i in 0..<m: dot+=pu[i*k+j]*float64(bc.basePtr[i*nr+c])
      pc[j*nr+c]=dot/ps[j]
  result=empty(shape)
  for i in 0..<n:
    for c in 0..<nr:
      var sum=0.0
      for j in 0..<k: sum+=pt[j*n+i]*pc[j*nr+c]
      result.basePtr[i*nr+c]=checkedF32(sum)
