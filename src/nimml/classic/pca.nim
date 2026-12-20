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

# Exact streaming covariance PCA. The accumulator never keeps input rows.
const
  DefaultIncrementalPcaBytes* = 64*1024*1024
  DefaultIncrementalPcaWork* = 500_000_000

type IncrementalPCA* = object
  count:int
  origin,mean,scatter:TensorOf[float64] # mean relative to origin
  maxBytes:int

proc pcaSampleCount*(s:IncrementalPCA):int = s.count
proc incrementalPcaWidth*(s:IncrementalPCA):int =
  if s.mean==nil: 0 else: s.mean.shape[0]

proc incrementalBudget(work:float64;maxWork:int) =
  if maxWork<0 or work>float64(maxWork):
    raise newException(ValueError,"incremental PCA work budget exceeded")

proc newIncrementalPCA*(width:int;maxCovarianceBytes=DefaultIncrementalPcaBytes):IncrementalPCA =
  ## Conservative workspace estimate (not process RSS): covariance matrices,
  ## batch/merge temporaries, eigensolver, model and vectors.
  if width<1 or maxCovarianceBytes<0 or width>maxCovarianceBytes div 64 div width:
    raise newException(ValueError,"incremental PCA covariance budget exceeded")
  result.maxBytes=maxCovarianceBytes
  result.origin=zerosOf[float64]([width])
  result.mean=zerosOf[float64]([width])
  result.scatter=zerosOf[float64]([width,width])

proc mergeIncrementalPCA*(s:var IncrementalPCA;other:IncrementalPCA) =
  ## Chan's parallel covariance merge. Copy-on-update: snapshots and
  ## finalized models do not alias mutable accumulator state.
  let d=s.incrementalPcaWidth
  if d<1 or other.incrementalPcaWidth!=d:
    raise newException(ValueError,"incremental PCA width mismatch")
  if other.count==0: return
  if other.count>high(int)-s.count or
     float64(s.count)+float64(other.count)>9007199254740991.0:
    raise newException(ValueError,"incremental PCA observation count exceeded")
  if s.count==0:
    # Statistics are immutable after publication; share until the next merge.
    s.origin=other.origin; s.mean=other.mean; s.scatter=other.scatter
    s.count=other.count
    return
  let n=s.count+other.count
  let a=float64(s.count); let b=float64(other.count)
  let weight=b/float64(n); let cross=a*weight
  let mu=emptyOf[float64]([d]); let scatter=emptyOf[float64]([d,d])
  let pm=mu.basePtr; let ps=scatter.basePtr
  let ma=s.mean.basePtr; let mb=other.mean.basePtr
  let oa=s.origin.basePtr; let ob=other.origin.basePtr
  let sa=s.scatter.basePtr; let sb=other.scatter.basePtr
  let delta=emptyOf[float64]([d]); let pd=delta.basePtr
  for i in 0..<d:
    pd[i]=(ob[i]-oa[i])+(mb[i]-ma[i])
    pm[i]=ma[i]+pd[i]*weight
  for i in 0..<d:
    for j in i..<d:
      let v=sa[i*d+j]+sb[i*d+j]+cross*pd[i]*pd[j]
      if not finiteNumber(v): raise newException(ValueError,"incremental PCA scatter overflow")
      ps[i*d+j]=v; ps[j*d+i]=v
  s.mean=mu; s.scatter=scatter; s.count=n

proc partialFitPCA*(s:var IncrementalPCA;x:Tensor;maxWork=DefaultIncrementalPcaWork) =
  ## One nonempty batch. Work is bounded before any batch copy or state update.
  let d=s.incrementalPcaWidth
  if d<1 or x==nil or x.shape.len!=2 or x.shape[1]!=d or x.shape[0]<=0:
    raise newException(ValueError,"incremental PCA requires a matching nonempty batch")
  let n=x.shape[0]
  incrementalBudget((float64(n)+1)*float64(d)*float64(d),maxWork)
  if n>high(int)-s.count or float64(s.count)+float64(n)>9007199254740991.0:
    raise newException(ValueError,"incremental PCA observation count exceeded")
  let t=x.contiguous; let p=t.basePtr
  for i in 0..<t.numel:
    if not finiteNumber(float64(p[i])): raise newException(ValueError,"incremental PCA nonfinite data")
  var batch=newIncrementalPCA(d,s.maxBytes)
  batch.count=n
  let pm=batch.mean.basePtr; let pc=batch.scatter.basePtr
  let pa=batch.origin.basePtr
  # Center relative to a real input to preserve small differences at offsets.
  for j in 0..<d:
    let anchor=float64(p[j])
    var v=0.0
    for i in 0..<n: v+=float64(p[i*d+j])-anchor
    pa[j]=anchor
    pm[j]=v/float64(n)
  parallelForWork(d,float64(n)*float64(d)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for j in i..<d:
        var v=0.0
        for r in 0..<n:
          v+=((float64(p[r*d+i])-pa[i])-pm[i])*((float64(p[r*d+j])-pa[j])-pm[j])
        pc[i*d+j]=v; pc[j*d+i]=v)
  s.mergeIncrementalPCA(batch)

proc finalizePCA*(s:IncrementalPCA;k:int;maxSweeps=80;maxWork=DefaultIncrementalPcaWork):PCA =
  ## Returns the existing PCA inference type and wire format.
  let d=s.incrementalPcaWidth
  if d<1 or s.count<2 or k<1 or k>d or maxSweeps<1:
    raise newException(ValueError,"incremental PCA requires at least two rows and valid components")
  incrementalBudget(float64(maxSweeps)*float64(d)*float64(d)*float64(d),maxWork)
  var vals,vecs:TensorOf[float64]
  eigh64(s.scatter,vals,vecs,maxSweeps)
  let pv=vals.basePtr; let pe=vecs.basePtr
  var order=newSeq[int](d)
  var total=0.0
  for i in 0..<d:
    order[i]=i; total+=max(pv[i],0.0)
  order.sort(proc(a,b:int):int =
    result=cmp(pv[b],pv[a])
    if result==0: result=cmp(a,b))
  result.mean=empty([d]); result.preciseMean=emptyOf[float64]([d])
  result.components=empty([d,k]); result.explained=newSeq[float64](k)
  result.totalVar=total/float64(s.count-1)
  for i in 0..<d:
    let mean=s.origin.basePtr[i]+s.mean.basePtr[i]
    result.preciseMean.basePtr[i]=mean
    result.mean.basePtr[i]=Scalar(mean)
  for c in 0..<k:
    let j=order[c]
    result.explained[c]=if total>0: max(pv[j],0.0)/total else: 0.0
    var anchor=0
    for i in 1..<d:
      if abs(pe[i*d+j])>abs(pe[anchor*d+j]): anchor=i
    let sign=if pe[anchor*d+j]<0: -1.0 else: 1.0
    for i in 0..<d: result.components.basePtr[i*k+c]=Scalar(sign*pe[i*d+j])

proc fitIncrementalPCA*(x:Tensor;k:int;batchSize=256;
                        maxCovarianceBytes=DefaultIncrementalPcaBytes;
                        maxSweeps=80;maxWork=DefaultIncrementalPcaWork):PCA =
  ## Streaming state is also available for genuinely out-of-core callers via
  ## newIncrementalPCA / partialFitPCA / finalizePCA.
  if x==nil or x.shape.len!=2 or x.shape[0]<2 or x.shape[1]<1 or
     k<1 or k>x.shape[1] or batchSize<1 or maxSweeps<1:
    raise newException(ValueError,"invalid incremental PCA parameters")
  let n=x.shape[0]; let d=x.shape[1]
  let batches=1+(n-1) div batchSize
  incrementalBudget((float64(n)+float64(batches)+float64(maxSweeps)*float64(d))*float64(d)*float64(d),maxWork)
  var state=newIncrementalPCA(d,maxCovarianceBytes)
  var start=0
  while start<n:
    let stop=start+min(batchSize,n-start)
    state.partialFitPCA(x.slice(0,start,stop),maxWork)
    start=stop
  state.finalizePCA(k,maxSweeps,maxWork)
