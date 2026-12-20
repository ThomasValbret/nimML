## Train-only nonlinear dimensionality reduction and seeded random feature maps.
## FP64 kernels, centering, eigensolve and dot products; public tensors stay FP32.
import std/[math,algorithm]
import ../core/[alloc,tensor]
import ../data/rng
import ../parallel/pool
import ../ops/linalg
import ./[clustering,persist_codec]

const
  DefaultProjectionWeights* = 1_000_000
  DefaultProjectionWork* = 500_000_000
  MaxF32 = 3.4028234663852886e38

type
  KernelPcaKind* = enum kpRbf,kpLinear
  KernelPCA* = object
    data:Tensor
    kind:KernelPcaKind
    gamma,grand:float64
    means,eigenvalues:seq[float64]
    alpha:TensorOf[float64]
  RandomProjectionKind* = enum rpGaussian,rpAchlioptas
  RandomProjection* = object
    kind:RandomProjectionKind
    weights:TensorOf[float64]
  RandomFourierFeatures* = object
    gamma:float64
    weights:TensorOf[float64]
    phases:seq[float64]

proc positive(v:float64):bool = finiteNumber(v) and v>0
proc workBound(work:float64;budget:int) =
  if budget<0 or work>float64(budget):
    raise newException(ValueError,"projection work budget exceeded")

proc kernelValue(a,b:ptr UncheckedArray[Scalar];i,j,d:int;kind:KernelPcaKind;gamma:float64):float64 {.inline.} =
  if kind==kpRbf:
    # Subtract a constant from all kernel entries (centering cancels it).
    # A short expm1 series avoids losing tiny RBF distances against 1.
    let z= -gamma*squaredDistance(a,b,i,j,d)
    if abs(z)<1e-5:
      z*(1.0+z*(0.5+z*(1.0/6.0+z/24.0)))
    else: exp(z)-1.0
  else:
    var dot=0.0
    # Anchor both inputs to the first TRAIN row; centering removes this
    # translation exactly and avoids catastrophic linear-kernel cancellation.
    for f in 0..<d:
      dot+=(float64(a[i*d+f])-float64(b[f]))*(float64(b[j*d+f])-float64(b[f]))
    dot

proc kernelPcaWidth*(m:KernelPCA):int =
  if m.data==nil: 0 else: m.data.shape[1]
proc kernelPcaComponents*(m:KernelPCA):int = m.eigenvalues.len
proc kernelPcaEigenvalues*(m:KernelPCA):seq[float64] = m.eigenvalues

proc fitKernelPCA*(x:Tensor;k:int;kernel=kpRbf;gamma=1.0;maxSamples=512;
                   maxKernelBytes=64*1024*1024;maxDistancePairs=DefaultDistancePairs;
                   maxSweeps=80;rankTolerance=1e-10;maxWork=DefaultProjectionWork):KernelPCA =
  ## Exact centered kernel eigensystem (not Nyström). Positive modes only.
  let t=finiteMatrix(x)
  let n=t.shape[0]; let d=t.shape[1]
  if k<1 or k>=n or n>maxSamples or not positive(gamma) or
     not positive(rankTolerance) or rankTolerance>=1 or maxSweeps<1:
    raise newException(ValueError,"invalid Kernel PCA parameters or sample budget")
  checkDistanceBudget(n,n,maxDistancePairs)
  # Four dense FP64 matrices conservatively cover K, eigensolver and alpha.
  if maxKernelBytes<0 or n>maxKernelBytes div 32 div n:
    raise newException(ValueError,"Kernel PCA matrix budget exceeded")
  workBound(float64(n)*float64(n)*float64(d),maxWork)
  let matrix=emptyOf[float64]([n,n]); let p=t.basePtr; let pk=matrix.basePtr
  parallelForWork(n,float64(n)*float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for j in i..<n:
        let v=kernelValue(p,p,i,j,d,kernel,gamma)
        pk[i*n+j]=v
        pk[j*n+i]=v)
  result.kind=kernel; result.gamma=gamma
  result.means=newSeq[float64](n)
  for i in 0..<n:
    for j in 0..<n: result.means[i]+=pk[i*n+j]
    result.means[i]/=float64(n)
    result.grand+=result.means[i]
  result.grand/=float64(n)
  for i in 0..<n:
    for j in i..<n:
      let v=pk[i*n+j]-result.means[i]-result.means[j]+result.grand
      pk[i*n+j]=v; pk[j*n+i]=v
  var vals,vecs:TensorOf[float64]
  eigh64(matrix,vals,vecs,maxSweeps)
  let pv=vals.basePtr
  var order=newSeq[int](n)
  for i in 0..<n: order[i]=i
  order.sort(proc(a,b:int):int =
    result=cmp(pv[b],pv[a])
    if result==0: result=cmp(a,b))
  let largest=pv[order[0]]
  if largest<=0 or pv[order[k-1]]<=rankTolerance*largest:
    raise newException(ValueError,"Kernel PCA: insufficient positive numerical rank")
  result.data=empty(t.shape); result.data.copyInto(t)
  result.alpha=emptyOf[float64]([n,k])
  let pa=result.alpha.basePtr; let pe=vecs.basePtr
  for c in 0..<k:
    let j=order[c]; let eigen=pv[j]
    result.eigenvalues.add(eigen)
    var anchor=0
    for i in 1..<n:
      if abs(pe[i*n+j])>abs(pe[anchor*n+j]): anchor=i
    let scale=(if pe[anchor*n+j]<0: -1.0 else: 1.0)/sqrt(eigen)
    for i in 0..<n: pa[i*k+c]=pe[i*n+j]*scale

proc kernelPcaTransform*(m:KernelPCA;x:Tensor;maxDistancePairs=DefaultDistancePairs;
                         maxWork=DefaultProjectionWork):Tensor =
  let t=finiteMatrix(x,true)
  let q=t.shape[0]; let d=t.shape[1]; let k=m.kernelPcaComponents
  if d!=m.kernelPcaWidth or k==0 or m.alpha==nil:
    raise newException(ValueError,"invalid Kernel PCA model or query width")
  let n=m.data.shape[0]
  checkDistanceBudget(q,n,maxDistancePairs)
  let work=float64(q)*float64(n)*(float64(d)+float64(k))
  workBound(work,maxWork)
  result=empty([q,k])
  if q==0: return
  let p=t.basePtr; let pt=m.data.basePtr; let pa=m.alpha.basePtr; let po=result.basePtr
  let pm=cast[ptr UncheckedArray[float64]](unsafeAddr m.means[0])
  let kind=m.kind; let gamma=m.gamma; let grand=m.grand
  var invalid=newSeq[bool](q)
  let pi=cast[ptr UncheckedArray[bool]](addr invalid[0])
  parallelForWork(q,work,proc(lo,hi:int) {.gcsafe.} =
    var row=newSeq[float64](n)
    for i in lo..<hi:
      var mean=0.0
      for j in 0..<n:
        row[j]=kernelValue(p,pt,i,j,d,kind,gamma)
        mean+=row[j]
      mean/=float64(n)
      for j in 0..<n: row[j]=row[j]-pm[j]-mean+grand
      for c in 0..<k:
        var v=0.0
        for j in 0..<n: v+=row[j]*pa[j*k+c]
        if not finiteNumber(v) or abs(v)>MaxF32: pi[i]=true
        else: po[i*k+c]=float32(v))
  for bad in invalid:
    if bad: raise newException(ValueError,"Kernel PCA output outside Float32")

proc checkWeights(width,components,maxWeights:int) =
  if width<1 or components<1 or maxWeights<0 or width>maxWeights div components:
    raise newException(ValueError,"invalid projection dimensions or weight budget")

proc projectionWidth*(m:RandomProjection):int =
  if m.weights==nil: 0 else: m.weights.shape[0]
proc projectionComponents*(m:RandomProjection):int =
  if m.weights==nil: 0 else: m.weights.shape[1]
proc fourierWidth*(m:RandomFourierFeatures):int =
  if m.weights==nil: 0 else: m.weights.shape[0]
proc fourierComponents*(m:RandomFourierFeatures):int = m.phases.len

proc newRandomProjection*(width,components:int;kind=rpGaussian;seed=0'u64;
                          maxWeights=DefaultProjectionWeights):RandomProjection =
  checkWeights(width,components,maxWeights)
  result.kind=kind; result.weights=emptyOf[float64]([width,components])
  let r=newRng(seed)
  let scale=1.0/sqrt(float64(components))
  for i in 0..<result.weights.numel:
    result.weights.basePtr[i]=case kind
      of rpGaussian: scale*float64(r.normal())
      of rpAchlioptas:
        case r.choice(6)
        of 0: scale*sqrt(3.0)
        of 1: -scale*sqrt(3.0)
        else: 0.0

proc fitRandomProjection*(x:Tensor;components:int;kind=rpGaussian;seed=0'u64;
                          maxWeights=DefaultProjectionWeights):RandomProjection =
  newRandomProjection(finiteMatrix(x).shape[1],components,kind,seed,maxWeights)

proc newRandomFourierFeatures*(width,components:int;gamma=1.0;seed=0'u64;
                               maxWeights=DefaultProjectionWeights):RandomFourierFeatures =
  checkWeights(width,components,maxWeights)
  if not positive(gamma): raise newException(ValueError,"invalid RBF gamma")
  result.gamma=gamma; result.weights=emptyOf[float64]([width,components])
  let r=newRng(seed); let scale=sqrt(gamma)*sqrt(2.0)
  for i in 0..<result.weights.numel:
    result.weights.basePtr[i]=scale*float64(r.normal())
  result.phases=newSeq[float64](components)
  for phase in result.phases.mitems: phase=2.0*PI*float64(r.nextF32())

proc fitRandomFourierFeatures*(x:Tensor;components:int;gamma=1.0;seed=0'u64;
                               maxWeights=DefaultProjectionWeights):RandomFourierFeatures =
  newRandomFourierFeatures(finiteMatrix(x).shape[1],components,gamma,seed,maxWeights)

proc mapFeatures(weights:TensorOf[float64];phases:seq[float64];x:Tensor;maxWork:int):Tensor =
  let t=finiteMatrix(x,true); let n=t.shape[0]; let d=t.shape[1]
  if weights==nil or weights.shape[0]!=d:
    raise newException(ValueError,"invalid random projection or query width")
  let k=weights.shape[1]; let useCos=phases.len>0
  let work=float64(n)*float64(d)*float64(k)
  workBound(work,maxWork)
  result=empty([n,k])
  if n==0: return
  let p=t.basePtr; let pw=weights.basePtr; let po=result.basePtr
  let pp=if useCos: cast[ptr UncheckedArray[float64]](unsafeAddr phases[0]) else: nil
  let scale=sqrt(2.0/float64(k))
  var invalid=newSeq[bool](n)
  let pi=cast[ptr UncheckedArray[bool]](addr invalid[0])
  parallelForWork(n,work,proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for c in 0..<k:
        var v=0.0
        for f in 0..<d: v+=float64(p[i*d+f])*pw[f*k+c]
        if useCos: v=scale*cos(v+pp[c])
        if not finiteNumber(v) or abs(v)>MaxF32: pi[i]=true
        else: po[i*k+c]=float32(v))
  for bad in invalid:
    if bad: raise newException(ValueError,"random projection output outside Float32")

proc randomProjectionTransform*(m:RandomProjection;x:Tensor;maxWork=DefaultProjectionWork):Tensor =
  mapFeatures(m.weights,@[],x,maxWork)
proc randomFourierTransform*(m:RandomFourierFeatures;x:Tensor;maxWork=DefaultProjectionWork):Tensor =
  mapFeatures(m.weights,m.phases,x,maxWork)

proc validateKernel(m:KernelPCA) =
  discard matrixWidth(m.data)
  let n=m.data.shape[0]; let k=m.kernelPcaComponents
  codecCheck(positive(m.gamma) and finiteNumber(m.grand) and k>0 and k<n and
             m.means.len==n and m.alpha!=nil and m.alpha.shape== @[n,k],"invalid Kernel PCA state")
  var prev=Inf
  for v in m.eigenvalues:
    codecCheck(positive(v) and v<=prev,"invalid Kernel PCA spectrum")
    prev=v

proc encodeClassicPayload*(w:var ClassicWriter;m:KernelPCA) =
  validateKernel(m)
  w.putU32(uint32(ord(m.kind))); w.putF64(m.gamma); w.putF64(m.grand)
  w.putTensor(m.data); w.putSeq64(m.means); w.putSeq64(m.eigenvalues); w.putTensor(m.alpha)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[KernelPCA]):KernelPCA =
  let kind=r.getU32()
  codecCheck(kind<=uint32(ord(high(KernelPcaKind))),"invalid Kernel PCA kind")
  result.kind=KernelPcaKind(kind); result.gamma=r.getF64(); result.grand=r.getF64()
  result.data=r.getTensor(float32); result.means=r.getSeq64()
  result.eigenvalues=r.getSeq64(); result.alpha=r.getTensor(float64)
  validateKernel(result)

proc encodeClassicPayload*(w:var ClassicWriter;m:RandomProjection) =
  discard matrixWidth(m.weights)
  w.putU32(uint32(ord(m.kind))); w.putTensor(m.weights)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[RandomProjection]):RandomProjection =
  let kind=r.getU32()
  codecCheck(kind<=uint32(ord(high(RandomProjectionKind))),"invalid random projection kind")
  result.kind=RandomProjectionKind(kind); result.weights=r.getTensor(float64)
  discard matrixWidth(result.weights)

proc validateFourier(m:RandomFourierFeatures) =
  let k=matrixWidth(m.weights)
  codecCheck(positive(m.gamma) and m.phases.len==k,"invalid Fourier state")
  for p in m.phases:
    codecCheck(finiteNumber(p) and p>=0 and p<2.0*PI,"invalid Fourier phase")
proc encodeClassicPayload*(w:var ClassicWriter;m:RandomFourierFeatures) =
  validateFourier(m)
  w.putF64(m.gamma); w.putTensor(m.weights); w.putSeq64(m.phases)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[RandomFourierFeatures]):RandomFourierFeatures =
  result.gamma=r.getF64(); result.weights=r.getTensor(float64); result.phases=r.getSeq64()
  validateFourier(result)
