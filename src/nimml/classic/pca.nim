## PCA: scale-safe covariance or direct thin SVD, consistent centering in FP64.
import std/[math, algorithm]
import ../core/[alloc, tensor]
import ../ops/[gemm, linalg]
import ../parallel/pool
import ./persist_codec

type
  PcaSolver* = enum
    pcaAuto, pcaCovariance, pcaSVD
  PCA* = object
    mean*: Tensor          # [D] (public Float32 compatibility)
    components*: Tensor    # [D,k], columns
    explained*: seq[float]
    totalVar*: float
    preciseMean: TensorOf[float64] # preserve sub-ULP center on large offsets

proc centerAt(p: PCA,j:int): float64 {.inline.} =
  # Respect callers constructing PCA themselves or editing its public mean.
  if p.preciseMean!=nil and p.preciseMean.shape==p.mean.shape and
     Scalar(p.preciseMean.basePtr[j])==p.mean.basePtr[j]:
    p.preciseMean.basePtr[j]
  else: float64(p.mean.basePtr[j])

proc fitPCA*(X: Tensor,k:int; solver=pcaAuto): PCA =
  if X==nil or X.shape.len!=2 or X.shape[0]<=0 or k<1 or k>X.shape[1]:
    raise newException(ValueError,"PCA: expected nonempty matrix and valid k")
  let X=X.contiguous
  let N=X.shape[0]; let D=X.shape[1]
  if solver==pcaSVD and k>min(N,D):
    raise newException(ValueError,"PCA SVD: k exceeds thin factor size")
  let useSvd=solver==pcaSVD or (solver==pcaAuto and N<D and k<=N)
  result.mean=empty([D])
  result.preciseMean=zerosOf[float64]([D])
  let pm=result.preciseMean.basePtr
  let px=X.basePtr
  for i in 0..<N:
    for j in 0..<D:
      let v=float64(px[i*D+j])
      if classify(v) in {fcNan,fcInf,fcNegInf}:
        raise newException(ValueError,"PCA: non-finite matrix")
      pm[j]+=v
  for j in 0..<D:
    pm[j]/=float64(N)
    result.mean.basePtr[j]=Scalar(pm[j])
  var scale=0.0
  for i in 0..<N:
    for j in 0..<D: scale=max(scale,abs(float64(px[i*D+j])-pm[j]))
  let denom=if scale==0: 1.0 else: scale
  let factor=1.0/sqrt(float64(max(1,N-1)))
  let Xc=empty([N,D])
  let pc=Xc.basePtr
  parallelForWork(N,float64(N)*float64(D),proc(t0,t1:int) {.gcsafe.} =
    for i in t0..<t1:
      for j in 0..<D: pc[i*D+j]=Scalar(((float64(px[i*D+j])-pm[j])/denom)*factor))
  result.components=empty([D,k])
  let pcomp=result.components.basePtr
  result.explained=newSeq[float](k)
  var total=0.0
  if useSvd:
    let f=svdThin(Xc)
    for i in 0..<f.s.numel:
      let s=float64(f.s.basePtr[i])
      total+=s*s
    for j in 0..<k:
      let s=float64(f.s.basePtr[j])
      result.explained[j]=if total>0: s*s/total else: 0.0
      for i in 0..<D: pcomp[i*k+j]=f.vt.basePtr[j*D+i]
  else:
    let XcT=empty([D,N])
    transpose2D(XcT,Xc)
    let cov=zeros([D,D])
    matmul(cov,XcT,Xc)
    # Floating GEMM can reduce mirrored entries with distinct instruction
    # schedules. Symmetrize explicitly before the symmetric eigensolver.
    for i in 0..<D:
      for j in i+1..<D:
        let v=Scalar((float64(cov.basePtr[i*D+j])+float64(cov.basePtr[j*D+i]))*0.5)
        cov.basePtr[i*D+j]=v; cov.basePtr[j*D+i]=v
    var vals,vecs: Tensor
    eigh(cov,vals,vecs,maxSweeps=80,tol=1e-9)
    var order=newSeq[int](D)
    for i in 0..<D: order[i]=i
    let pv=vals.basePtr
    order.sort(proc(a,b:int):int = cmp(pv[b],pv[a]))
    for i in 0..<D: total+=float64(max(pv[i],0'f32))
    for j in 0..<k:
      let ei=order[j]
      result.explained[j]=if total>0: float64(max(pv[ei],0'f32))/total else: 0.0
      for i in 0..<D: pcomp[i*k+j]=vecs.basePtr[i*D+ei]
  result.totalVar=total*scale*scale

proc validatePca(p:PCA) =
  if p.mean==nil or p.components==nil or p.mean.shape.len!=1 or
     p.components.shape.len!=2 or p.mean.shape[0]!=p.components.shape[0]:
    raise newException(ValueError,"PCA: invalid model")

proc pcaTransform*(p:PCA,X:Tensor): Tensor =
  validatePca(p)
  if X==nil or X.shape.len!=2 or X.shape[1]!=p.mean.shape[0]:
    raise newException(ValueError,"PCA transform: incompatible features")
  let X=X.contiguous
  let N=X.shape[0]; let D=X.shape[1]; let k=p.components.shape[1]
  let Xc=empty([N,D])
  let mu=emptyOf[float64]([D])
  for j in 0..<D: mu.basePtr[j]=centerAt(p,j)
  let px=X.basePtr; let pc=Xc.basePtr; let pm=mu.basePtr
  parallelForWork(N,float64(N)*float64(D),proc(t0,t1:int) {.gcsafe.} =
    for i in t0..<t1:
      for j in 0..<D: pc[i*D+j]=Scalar(float64(px[i*D+j])-pm[j]))
  result=zeros([N,k])
  matmul(result,Xc,p.components)

proc pcaInverse*(p:PCA,Z:Tensor): Tensor =
  validatePca(p)
  if Z==nil or Z.shape.len!=2 or Z.shape[1]!=p.components.shape[1]:
    raise newException(ValueError,"PCA inverse: incompatible components")
  let N=Z.shape[0]; let D=p.components.shape[0]; let k=p.components.shape[1]
  let CT=empty([k,D])
  transpose2D(CT,p.components)
  result=zeros([N,D])
  matmul(result,Z,CT)
  let mu=emptyOf[float64]([D])
  for j in 0..<D: mu.basePtr[j]=centerAt(p,j)
  let pr=result.basePtr; let pm=mu.basePtr
  parallelForWork(N,float64(N)*float64(D),proc(t0,t1:int) {.gcsafe.} =
    for i in t0..<t1:
      for j in 0..<D: pr[i*D+j]=Scalar(float64(pr[i*D+j])+pm[j]))

proc classicWidth*(p:PCA):int =
  result=vectorWidth(p.mean)
  let k=matrixWidth(p.components)
  codecCheck(p.components.shape[0]==result and k<=result and p.explained.len==k and
    finiteNumber(p.totalVar) and p.totalVar>=0,"invalid PCA model")
  for v in p.explained: codecCheck(finiteNumber(v) and v>=0,"invalid PCA variance")
  if p.preciseMean!=nil: checkedShape(p.preciseMean,[result])
proc encodeClassicPayload*(w:var ClassicWriter;p:PCA) =
  discard classicWidth(p)
  w.putTensor(p.mean); w.putTensor(p.components); w.putSeq64(p.explained); w.putF64(p.totalVar)
  w.putBool(p.preciseMean!=nil)
  if p.preciseMean!=nil: w.putTensor(p.preciseMean)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[PCA]):PCA =
  result.mean=r.getTensor(float32); result.components=r.getTensor(float32)
  result.explained=r.getSeq64(); result.totalVar=r.getF64()
  if r.getBool(): result.preciseMean=r.getTensor(float64)
  discard classicWidth(result)
