## Transforms déterministes (calculés sur le train, appliqués partout).
import std/math
import ../core/[alloc, tensor]
import ./dataset
import ./sample_weights
import ../parallel/pool
import ../classic/persist_codec

type
  StandardizeParams* = object
    mean*, std*: Tensor        # shape = [D] (par feature), broadcastable
    preciseMean: TensorOf[float64]

  MinMaxParams* = object
    lo*, hi*: Tensor

proc sample(x:Tensor,d:int):Tensor =
  if x==nil or x.numel!=d:
    raise newException(ValueError,"transform fit: inconsistent sample size")
  result=x.contiguous

proc finite(v:float64):bool {.inline.} =
  classify(v) notin {fcNan,fcInf,fcNegInf}

proc checkWidth(x,a,b:Tensor):int =
  if x==nil or a==nil or b==nil or a.numel==0 or a.shape!=b.shape or
      x.numel mod a.numel!=0:
    raise newException(ValueError,"transform: incompatible tensor dimensions")
  a.numel

# ------- standardize
proc fitStandardize*(ds: Dataset): StandardizeParams =
  if ds==nil or ds.len<=0: raise newException(ValueError,"standardize: empty dataset")
  let (x0, _) = ds.get(0)
  let D = x0.numel
  if D<=0: raise newException(ValueError,"standardize: empty sample")
  result.mean=empty([D])
  result.std=empty([D])
  result.preciseMean=zerosOf[float64]([D])
  let m2=zerosOf[float64]([D])
  let pm=result.preciseMean.basePtr
  let pv=m2.basePtr
  for i in 0..<ds.len:
    let x=if i==0: sample(x0,D) else: sample(ds.get(i).x,D)
    for j in 0..<D:
      let v=float64(x.basePtr[j])
      if not finite(v): raise newException(ValueError,"standardize: non-finite value")
      let delta=v-pm[j]
      pm[j]+=delta/float64(i+1)
      pv[j]+=delta*(v-pm[j])
  for j in 0..<D:
    result.mean.basePtr[j]=Scalar(pm[j])
    let sd=sqrt(max(0.0,pv[j])/float64(ds.len))
    result.std.basePtr[j]=if sd<1e-7: 1'f32 else: Scalar(sd)

proc applyStandardize*(x: Tensor, p: StandardizeParams): Tensor =
  let D=checkWidth(x,p.mean,p.std)
  let x=x.contiguous
  let mean=p.mean.contiguous
  let sd=p.std.contiguous
  let mu=emptyOf[float64]([D])
  for j in 0..<D:
    if not finite(sd.basePtr[j]) or sd.basePtr[j]<=0:
      raise newException(ValueError,"standardize: invalid scale")
    mu.basePtr[j]=if p.preciseMean!=nil and p.preciseMean.shape==mean.shape and
       Scalar(p.preciseMean.basePtr[j])==mean.basePtr[j]: p.preciseMean.basePtr[j]
       else: float64(mean.basePtr[j])
  result=empty(x.shape)
  for i in 0..<x.numel div D:
    for j in 0..<D:
      result.basePtr[i*D+j]=Scalar((float64(x.basePtr[i*D+j])-mu.basePtr[j])/float64(sd.basePtr[j]))

# ------- minmax
proc fitMinMax*(ds: Dataset): MinMaxParams =
  if ds==nil or ds.len<=0: raise newException(ValueError,"minmax: empty dataset")
  let (x0, _) = ds.get(0)
  let D=x0.numel
  if D<=0: raise newException(ValueError,"minmax: empty sample")
  result.lo=empty([D])
  result.hi=empty([D])
  for j in 0..<D:
    result.lo.basePtr[j]=Inf
    result.hi.basePtr[j]= -Inf
  for i in 0..<ds.len:
    let x=if i==0: sample(x0,D) else: sample(ds.get(i).x,D)
    for j in 0..<D:
      let v=x.basePtr[j]
      if not finite(v): raise newException(ValueError,"minmax: non-finite value")
      if v<result.lo.basePtr[j]: result.lo.basePtr[j]=v
      if v>result.hi.basePtr[j]: result.hi.basePtr[j]=v
  for j in 0..<D:
    if float64(result.hi.basePtr[j])-float64(result.lo.basePtr[j])<1e-7:
      result.hi.basePtr[j]=result.lo.basePtr[j]+1'f32

proc applyMinMax*(x: Tensor, p: MinMaxParams): Tensor =
  let D=checkWidth(x,p.lo,p.hi)
  let x=x.contiguous
  let lo=p.lo.contiguous
  let hi=p.hi.contiguous
  let denom=emptyOf[float64]([D])
  for j in 0..<D:
    let span=float64(hi.basePtr[j])-float64(lo.basePtr[j])
    if not finite(span) or span<0: raise newException(ValueError,"minmax: invalid range")
    # At high offsets lo+1 can round to lo; constant features still map to zero.
    denom.basePtr[j]=if span<1e-7: 1.0 else: span
  result=empty(x.shape)
  for i in 0..<x.numel div D:
    for j in 0..<D:
      result.basePtr[i*D+j]=Scalar((float64(x.basePtr[i*D+j])-float64(lo.basePtr[j]))/denom.basePtr[j])

proc standardizeTransform*(p: StandardizeParams): TransformFn =
  result = proc(x: Tensor): Tensor {.gcsafe.} = applyStandardize(x, p)

proc minMaxTransform*(p: MinMaxParams): TransformFn =
  result = proc(x: Tensor): Tensor {.gcsafe.} = applyMinMax(x, p)

# Dense matrix fit paths: same statistics and order, no get(i) tensor copies.
proc fitStandardizeMatrix*(x:Tensor):StandardizeParams =
  if x==nil or x.shape.len!=2 or x.shape[0]<=0 or x.shape[1]<=0:
    raise newException(ValueError,"standardize: expected nonempty matrix")
  let x=x.contiguous
  let n=x.shape[0]; let d=x.shape[1]
  result.mean=empty([d]); result.std=empty([d])
  result.preciseMean=zerosOf[float64]([d])
  let m2=zerosOf[float64]([d])
  let pm=result.preciseMean.basePtr; let pv=m2.basePtr; let px=x.basePtr
  for i in 0..<n:
    for j in 0..<d:
      let v=float64(px[i*d+j])
      if not finite(v): raise newException(ValueError,"standardize: non-finite value")
      let delta=v-pm[j]
      pm[j]+=delta/float64(i+1)
      pv[j]+=delta*(v-pm[j])
  for j in 0..<d:
    result.mean.basePtr[j]=Scalar(pm[j])
    let sd=sqrt(max(0.0,pv[j])/float64(n))
    result.std.basePtr[j]=if sd<1e-7: 1'f32 else: Scalar(sd)

proc fitMinMaxMatrix*(x:Tensor):MinMaxParams =
  if x==nil or x.shape.len!=2 or x.shape[0]<=0 or x.shape[1]<=0:
    raise newException(ValueError,"minmax: expected nonempty matrix")
  let x=x.contiguous
  let n=x.shape[0]; let d=x.shape[1]
  result.lo=empty([d]); result.hi=empty([d])
  let lo=result.lo.basePtr; let hi=result.hi.basePtr; let px=x.basePtr
  for j in 0..<d: lo[j]=Inf; hi[j]= -Inf
  for i in 0..<n:
    for j in 0..<d:
      let v=px[i*d+j]
      if not finite(v): raise newException(ValueError,"minmax: non-finite value")
      if v<lo[j]: lo[j]=v
      if v>hi[j]: hi[j]=v
  for j in 0..<d:
    if float64(hi[j])-float64(lo[j])<1e-7: hi[j]=lo[j]+1'f32

proc fitStandardizeMatrix*(x,sampleWeight:Tensor):StandardizeParams =
  ## Weighted population moments; zero mass does not contribute to fit.
  if x==nil or x.shape.len!=2 or x.shape[0]<=0 or x.shape[1]<=0:
    raise newException(ValueError,"weighted standardize expects nonempty matrix")
  let n=x.shape[0]; let d=x.shape[1]; let t=x.contiguous
  let w=checkedSampleWeights(sampleWeight,n)
  let px=t.basePtr
  for i in 0..<t.numel:
    if not finite(px[i]): raise newException(ValueError,"standardize: non-finite value")
  var first=0
  while w.values[first]==0: inc first
  let anchor=first
  result.mean=empty([d]); result.std=empty([d]); result.preciseMean=emptyOf[float64]([d])
  let pm=result.preciseMean.basePtr; let mu=result.mean.basePtr; let sd=result.std.basePtr
  parallelForWork(d,float64(n)*float64(d)*2,proc(lo,hi:int) {.gcsafe.} =
    for j in lo..<hi:
      let a=float64(px[anchor*d+j])
      var offset=0.0
      for i in 0..<n: offset+=w.values[i]/w.total*(float64(px[i*d+j])-a)
      var variance=0.0
      for i in 0..<n:
        let delta=float64(px[i*d+j])-a-offset
        variance+=w.values[i]/w.total*delta*delta
      pm[j]=a+offset; mu[j]=Scalar(pm[j])
      let std=sqrt(max(0.0,variance))
      sd[j]=if std<1e-7: 1'f32 else: Scalar(std))
  for j in 0..<d:
    if not finite(mu[j]) or not finite(sd[j]) or sd[j]<=0:
      raise newException(ValueError,"weighted standardize outside Float32 range")

proc fitMinMaxMatrix*(x,sampleWeight:Tensor):MinMaxParams =
  ## Extrema of positive-mass observations only; all inputs must be finite.
  if x==nil or x.shape.len!=2 or x.shape[0]<=0 or x.shape[1]<=0:
    raise newException(ValueError,"weighted minmax expects nonempty matrix")
  let n=x.shape[0]; let d=x.shape[1]; let t=x.contiguous
  let w=checkedSampleWeights(sampleWeight,n)
  result.lo=empty([d]); result.hi=empty([d])
  let lo=result.lo.basePtr; let hi=result.hi.basePtr; let px=t.basePtr
  for j in 0..<d: lo[j]=Inf; hi[j]= -Inf
  for i in 0..<n:
    for j in 0..<d:
      let v=px[i*d+j]
      if not finite(v): raise newException(ValueError,"minmax: non-finite value")
      if w.values[i]>0:
        lo[j]=min(lo[j],v); hi[j]=max(hi[j],v)
  for j in 0..<d:
    if float64(hi[j])-float64(lo[j])<1e-7: hi[j]=lo[j]+1'f32

proc classicWidth*(p:StandardizeParams):int =
  result=vectorWidth(p.mean)
  checkedShape(p.std,[result])
  if p.preciseMean!=nil: checkedShape(p.preciseMean,[result])
  let s=p.std.contiguous
  for i in 0..<s.numel: codecCheck(finiteNumber(s.basePtr[i]) and s.basePtr[i]>0,"invalid standardize scale")
proc encodeClassicPayload*(w:var ClassicWriter;p:StandardizeParams) =
  discard classicWidth(p)
  w.putTensor(p.mean); w.putTensor(p.std)
  w.putBool(p.preciseMean!=nil)
  if p.preciseMean!=nil: w.putTensor(p.preciseMean)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[StandardizeParams]):StandardizeParams =
  result.mean=r.getTensor(float32); result.std=r.getTensor(float32)
  if r.getBool(): result.preciseMean=r.getTensor(float64)
  discard classicWidth(result)
proc classicWidth*(p:MinMaxParams):int =
  result=vectorWidth(p.lo)
  checkedShape(p.hi,[result])
  let lo=p.lo.contiguous; let hi=p.hi.contiguous
  for i in 0..<result:
    codecCheck(finiteNumber(lo.basePtr[i]) and finiteNumber(hi.basePtr[i]) and
      lo.basePtr[i]<=hi.basePtr[i],"invalid min-max bounds")
proc encodeClassicPayload*(w:var ClassicWriter;p:MinMaxParams) =
  discard classicWidth(p)
  w.putTensor(p.lo); w.putTensor(p.hi)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[MinMaxParams]):MinMaxParams =
  result.lo=r.getTensor(float32); result.hi=r.getTensor(float32)
  discard classicWidth(result)
