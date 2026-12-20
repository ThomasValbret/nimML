## Bounded Nyström kernel features using selected or explicit landmarks.
## This is an uncentered feature map, not the eigensystem of a centered kernel.
import std/[math,algorithm,sets]
import ../core/[alloc,tensor]
import ../data/rng
import ../ops/linalg
import ../parallel/pool
import ./[clustering,projections,persist_codec]

const
  DefaultNystromBytes* = 64*1024*1024
  NystromMaxF32 = 3.4028234663852886e38

type Nystrom* = object
  landmarks:Tensor
  basis:TensorOf[float64]
  kind:KernelPcaKind
  gamma:float64
  spectrum:seq[float64]

proc nystromWidth*(m:Nystrom):int =
  if m.landmarks==nil: 0 else: m.landmarks.shape[1]
proc nystromLandmarkCount*(m:Nystrom):int =
  if m.landmarks==nil: 0 else: m.landmarks.shape[0]
proc nystromComponents*(m:Nystrom):int = m.spectrum.len
proc nystromEigenvalues*(m:Nystrom):seq[float64] = m.spectrum

proc nystromKernel(a,b:ptr UncheckedArray[Scalar];i,j,d:int;kind:KernelPcaKind;gamma:float64):float64 {.inline.} =
  if kind==kpRbf: return exp(-gamma*squaredDistance(a,b,i,j,d))
  for f in 0..<d: result+=float64(a[i*d+f])*float64(b[j*d+f])

proc nysBudget(m,d,k,maxBytes,maxSweeps,maxWork:int) =
  if m<1 or d<1 or k<1 or k>m or maxBytes<0 or maxSweeps<1 or maxWork<0:
    raise newException(ValueError,"invalid Nyström dimensions or budgets")
  let mf=float64(m); let df=float64(d); let kf=float64(k)
  # Four dense FP64 m² matrices, owned landmark copy, basis and index scratch.
  if 32*mf*mf+8*mf*df+8*mf*kf+64*mf>float64(maxBytes):
    raise newException(ValueError,"Nyström fit memory budget exceeded")
  if mf*mf*(df+float64(maxSweeps)*mf)>float64(maxWork):
    raise newException(ValueError,"Nyström fit work budget exceeded")

proc fitNystromLandmarks*(landmarks:Tensor;k:int;kernel=kpRbf;gamma=1.0;
                         rankTolerance=1e-10;maxBytes=DefaultNystromBytes;
                         maxSweeps=80;maxWork=DefaultProjectionWork):Nystrom =
  ## Fit W=K(L,L), retain k positive modes and basis U / sqrt(lambda).
  if landmarks==nil or landmarks.shape.len!=2 or not finiteNumber(gamma) or gamma<=0 or
     not finiteNumber(rankTolerance) or rankTolerance<=0 or rankTolerance>=1:
    raise newException(ValueError,"invalid Nyström landmarks or kernel")
  let m=landmarks.shape[0]; let d=landmarks.shape[1]
  nysBudget(m,d,k,maxBytes,maxSweeps,maxWork)
  let t=finiteMatrix(landmarks)
  let w=emptyOf[float64]([m,m]); let pw=w.basePtr; let p=t.basePtr
  parallelForWork(m,float64(m)*float64(m)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for j in i..<m:
        let v=nystromKernel(p,p,i,j,d,kernel,gamma)
        pw[i*m+j]=v; pw[j*m+i]=v)
  var vals,vecs:TensorOf[float64]
  eigh64(w,vals,vecs,maxSweeps)
  let pv=vals.basePtr; let pe=vecs.basePtr
  var order=newSeq[int](m)
  for i in 0..<m: order[i]=i
  order.sort(proc(a,b:int):int =
    result=cmp(pv[b],pv[a])
    if result==0: result=cmp(a,b))
  let top=pv[order[0]]
  if top<=0 or pv[order[k-1]]<=rankTolerance*top:
    raise newException(ValueError,"Nyström: insufficient positive numerical rank")
  result.kind=kernel; result.gamma=gamma
  result.landmarks=empty(t.shape); result.landmarks.copyInto(t)
  result.basis=emptyOf[float64]([m,k])
  let pb=result.basis.basePtr
  for c in 0..<k:
    let j=order[c]; let eigen=pv[j]
    result.spectrum.add(eigen)
    var anchor=0
    for i in 1..<m:
      if abs(pe[i*m+j])>abs(pe[anchor*m+j]): anchor=i
    let scale=(if pe[anchor*m+j]<0: -1.0 else: 1.0)/sqrt(eigen)
    for i in 0..<m: pb[i*k+c]=pe[i*m+j]*scale

proc fitNystrom*(x:Tensor;landmarks,k:int;kernel=kpRbf;gamma=1.0;seed=0'u64;
                  rankTolerance=1e-10;maxBytes=DefaultNystromBytes;
                  maxSweeps=80;maxWork=DefaultProjectionWork):Nystrom =
  ## Floyd sampling: uniform without replacement, O(landmarks) auxiliary state.
  if x==nil or x.shape.len!=2 or landmarks<1 or landmarks>x.shape[0] or
     uint64(x.shape[0])>uint64(high(uint32)):
    raise newException(ValueError,"invalid Nyström landmark count")
  let n=x.shape[0]; let d=x.shape[1]
  nysBudget(landmarks,d,k,maxBytes,maxSweeps,maxWork)
  if not finiteNumber(gamma) or gamma<=0 or not finiteNumber(rankTolerance) or
     rankTolerance<=0 or rankTolerance>=1:
    raise newException(ValueError,"invalid Nyström kernel parameters")
  let scanWork=float64(n)*float64(d)
  if scanWork+float64(landmarks)*float64(landmarks)*(float64(d)+float64(maxSweeps)*float64(landmarks))>float64(maxWork):
    raise newException(ValueError,"Nyström fit work budget exceeded")
  # Scan strided training inputs directly rather than copying all observations.
  if x.isContiguous:
    for i in 0..<x.numel:
      if not finiteNumber(float64(x.basePtr[i])): raise newException(ValueError,"Nyström nonfinite training data")
  else:
    for i in 0..<n:
      for f in 0..<d:
        if not finiteNumber(float64(x[i,f])): raise newException(ValueError,"Nyström nonfinite training data")
  let r=newRng(seed)
  var chosen=initHashSet[int]()
  for j in n-landmarks..<n:
    let v=r.choice(j+1)
    if v in chosen: chosen.incl(j)
    else: chosen.incl(v)
  var rows=newSeqOfCap[int](landmarks)
  for i in chosen: rows.add(i)
  rows.sort()
  let selected=empty([landmarks,d])
  for i,row in rows:
    for f in 0..<d: selected.basePtr[i*d+f]=x[row,f]
  fitNystromLandmarks(selected,k,kernel,gamma,rankTolerance,maxBytes,maxSweeps,maxWork)

proc nystromTransform*(m:Nystrom;x:Tensor;maxWork=DefaultProjectionWork;
                       maxOutputBytes=256*1024*1024):Tensor =
  let d=m.nystromWidth; let l=m.nystromLandmarkCount; let k=m.nystromComponents
  if d<1 or k<1 or m.basis==nil or x==nil or x.shape.len!=2 or x.shape[1]!=d:
    raise newException(ValueError,"invalid Nyström model or query width")
  let n=x.shape[0]
  let work=float64(n)*float64(l)*(float64(d)+float64(k))
  if maxWork<0 or work>float64(maxWork) or maxOutputBytes<0 or n>maxOutputBytes div 4 div k:
    raise newException(ValueError,"Nyström transform budget exceeded")
  let t=finiteMatrix(x,true)
  result=empty([n,k])
  if n==0: return
  let p=t.basePtr; let pl=m.landmarks.basePtr; let pb=m.basis.basePtr; let po=result.basePtr
  let kind=m.kind; let gamma=m.gamma
  var invalid=newSeq[bool](n)
  let pi=cast[ptr UncheckedArray[bool]](addr invalid[0])
  parallelForWork(n,work,proc(lo,hi:int) {.gcsafe.} =
    var row=newSeq[float64](l)
    for i in lo..<hi:
      for j in 0..<l: row[j]=nystromKernel(p,pl,i,j,d,kind,gamma)
      for c in 0..<k:
        var v=0.0
        for j in 0..<l: v+=row[j]*pb[j*k+c]
        if not finiteNumber(v) or abs(v)>NystromMaxF32: pi[i]=true
        else: po[i*k+c]=Scalar(v))
  for bad in invalid:
    if bad: raise newException(ValueError,"Nyström output outside Float32")

proc validateNystrom(m:Nystrom) =
  discard matrixWidth(m.landmarks)
  let l=m.nystromLandmarkCount; let k=m.nystromComponents
  codecCheck(k>=1 and k<=l and m.basis!=nil and m.basis.shape== @[l,k] and
    finiteNumber(m.gamma) and m.gamma>0,"invalid Nyström state")
  var prev=Inf
  for e in m.spectrum:
    codecCheck(finiteNumber(e) and e>0 and e<=prev,"invalid Nyström spectrum")
    prev=e

proc encodeClassicPayload*(w:var ClassicWriter;m:Nystrom) =
  validateNystrom(m)
  w.putU32(uint32(ord(m.kind))); w.putF64(m.gamma)
  w.putTensor(m.landmarks); w.putTensor(m.basis); w.putSeq64(m.spectrum)

proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[Nystrom]):Nystrom =
  let kind=r.getU32()
  codecCheck(kind<=uint32(ord(high(KernelPcaKind))),"invalid Nyström kernel")
  result.kind=KernelPcaKind(kind); result.gamma=r.getF64()
  result.landmarks=r.getTensor(float32); result.basis=r.getTensor(float64)
  result.spectrum=r.getSeq64()
  validateNystrom(result)
