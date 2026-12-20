## Calibration of binary margins on independent held-out predictions.
import std/[math,algorithm]
import ../core/[alloc,tensor]
import ../data/class_labels
import ../parallel/pool
import ./persist_codec

type
  PlattCalibration* = object
    center,scale,slope,intercept:float64
    iterations*:int
    converged*:bool
    initialObjective*,finalObjective*:float64
  IsotonicCalibration* = object
    knots,probabilities:seq[float64]

proc scoresInput(raw:Tensor;training:bool):Tensor =
  if raw==nil or raw.shape.len notin [1,2] or
     (raw.shape.len==2 and raw.shape[1]!=1) or (training and raw.numel==0):
    raise newException(ValueError,"binary calibration requires scalar scores")
  result=raw.contiguous
  for i in 0..<result.numel:
    if not finiteNumber(float64(result.basePtr[i])):
      raise newException(ValueError,"nonfinite calibration score")

proc binaryLabels(y:Tensor;n:int):tuple[ids:seq[int],positives:int] =
  result.ids=classIds(y)
  if result.ids.len!=n: raise newException(ValueError,"calibration label count mismatch")
  for k in result.ids:
    if k notin [0,1]: raise newException(ValueError,"binary calibration labels must be 0 or 1")
    result.positives+=k
  if result.positives==0 or result.positives==n:
    raise newException(ValueError,"binary calibration requires both labels")

proc sigmoid(z:float64):float64 {.inline.} =
  if z>=0: 1.0/(1.0+exp(-z))
  else:
    let e=exp(z)
    e/(1.0+e)
proc softplus(z:float64):float64 {.inline.} =
  max(z,0.0)+ln(1.0+exp(-abs(z)))

type PlattStats=tuple[loss,ga,gb,haa,hab,hbb:float64]
proc stats(x:Tensor;y:seq[int];m:PlattCalibration;l2:float64):PlattStats =
  for i,k in y:
    let t=(float64(x.basePtr[i])-m.center)/m.scale
    let z=m.slope*t+m.intercept
    let p=sigmoid(z); let q=sigmoid(-z)
    let e=if k==1: -q else: p
    result.loss+=softplus(if k==1: -z else: z)
    result.ga+=e*t
    result.gb+=e
    result.haa+=p*q*t*t
    result.hab+=p*q*t
    result.hbb+=p*q
  let n=float64(y.len)
  result.loss=result.loss/n+0.5*l2*m.slope*m.slope
  result.ga=result.ga/n+l2*m.slope
  result.gb/=n
  result.haa=result.haa/n+l2
  result.hab/=n
  result.hbb/=n

proc fitPlattScaling*(raw,truth:Tensor;l2=1e-6;maxIter=100;tol=1e-8):PlattCalibration =
  ## Penalized mean binary log loss; slope only is regularized. Diagnostics
  ## refer to the regularized objective on calibration data, not test loss.
  if not finiteNumber(l2) or l2<1e-12 or l2>1e12 or maxIter<1 or
     not finiteNumber(tol) or tol<=0:
    raise newException(ValueError,"invalid Platt optimizer options")
  let x=scoresInput(raw,true)
  let (y,p)=binaryLabels(truth,x.numel)
  var lo=float64(x.basePtr[0]); var hi=lo
  for i in 1..<x.numel:
    lo=min(lo,float64(x.basePtr[i])); hi=max(hi,float64(x.basePtr[i]))
  result.center=(lo+hi)*0.5
  result.scale=max(hi-result.center,result.center-lo)
  if result.scale==0: result.scale=1
  result.intercept=ln(float64(p)/float64(y.len-p))
  var s=stats(x,y,result,l2)
  result.initialObjective=s.loss
  for _ in 0..<maxIter:
    if max(abs(s.ga),abs(s.gb))<=tol:
      result.converged=true
      break
    let det=s.haa*s.hbb-s.hab*s.hab
    if not finiteNumber(det) or det<=0: break
    let da=(s.hbb*s.ga-s.hab*s.gb)/det
    let db=(s.haa*s.gb-s.hab*s.ga)/det
    if not finiteNumber(da) or not finiteNumber(db): break
    var step=1.0; var accepted=false
    for _ in 0..<60:
      var trial=result
      trial.slope-=step*da; trial.intercept-=step*db
      let next=stats(x,y,trial,l2)
      if finiteNumber(next.loss) and next.loss<=s.loss:
        result=trial; s=next
        inc result.iterations
        accepted=true
        break
      step*=0.5
    if not accepted: break
  result.converged=max(abs(s.ga),abs(s.gb))<=tol
  result.finalObjective=s.loss

proc valid(m:PlattCalibration):bool =
  finiteNumber(m.center) and finiteNumber(m.scale) and m.scale>=1e-46 and m.scale<=3.5e38 and abs(m.center)<=3.5e38 and
  finiteNumber(m.slope) and abs(m.slope)<=1e100 and finiteNumber(m.intercept) and abs(m.intercept)<=1e100 and
  m.iterations>=0 and finiteNumber(m.initialObjective) and finiteNumber(m.finalObjective) and
  m.finalObjective>=0 and m.finalObjective<=m.initialObjective

proc applyPlattScaling*(m:PlattCalibration;raw:Tensor):Tensor =
  if not m.valid: raise newException(ValueError,"unfitted Platt calibration")
  let x=scoresInput(raw,false)
  let p=x.basePtr
  result=empty([x.numel,1]); let o=result.basePtr
  let (center,scale,a,b)=(m.center,m.scale,m.slope,m.intercept)
  parallelForWork(x.numel,float64(x.numel),proc(first,last:int) {.gcsafe.} =
    for i in first..<last:
      o[i]=Scalar(sigmoid(a*((float64(p[i])-center)/scale)+b)))

type
  Pair=tuple[score:float64,label:int]
  PavBlock=tuple[first,last,count,positives:int]

proc fitIsotonicCalibration*(raw,truth:Tensor):IsotonicCalibration =
  ## Pool adjacent violators, grouped ties, weighted by observation count.
  let x=scoresInput(raw,true)
  let (y,_)=binaryLabels(truth,x.numel)
  var pairs=newSeq[Pair](y.len)
  for i,k in y: pairs[i]=(float64(x.basePtr[i]),k)
  pairs.sort(proc(a,b:Pair):int=cmp(a.score,b.score))
  var blocks:seq[PavBlock]
  var i=0
  while i<pairs.len:
    var j=i; var p=0
    while j<pairs.len and pairs[j].score==pairs[i].score:
      p+=pairs[j].label
      inc j
    let k=result.knots.len
    result.knots.add(pairs[i].score)
    blocks.add((k,k,j-i,p))
    while blocks.len>=2:
      let a=blocks[^2]; let b=blocks[^1]
      if float64(a.positives)/float64(a.count)<=float64(b.positives)/float64(b.count): break
      blocks[^2]=(a.first,b.last,a.count+b.count,a.positives+b.positives)
      blocks.setLen(blocks.len-1)
    i=j
  result.probabilities=newSeq[float64](result.knots.len)
  for b in blocks:
    let p=float64(b.positives)/float64(b.count)
    for k in b.first..b.last: result.probabilities[k]=p

proc knotCount*(m:IsotonicCalibration):int = m.knots.len
proc applyIsotonicCalibration*(m:IsotonicCalibration;raw:Tensor):Tensor =
  ## Linear interpolation between knots, constant extrapolation.
  if m.knots.len==0: raise newException(ValueError,"unfitted isotonic calibration")
  let x=scoresInput(raw,false)
  result=empty([x.numel,1])
  for i in 0..<x.numel:
    let z=float64(x.basePtr[i])
    let k=lowerBound(m.knots,z)
    let p=if k==0: m.probabilities[0]
          elif k==m.knots.len: m.probabilities[^1]
          else:
            let t=(z-m.knots[k-1])/(m.knots[k]-m.knots[k-1])
            m.probabilities[k-1]+t*(m.probabilities[k]-m.probabilities[k-1])
    result.basePtr[i]=Scalar(p)

proc encodeClassicPayload*(w:var ClassicWriter;m:PlattCalibration) =
  codecCheck(m.valid,"invalid Platt calibration")
  w.putF64(m.center); w.putF64(m.scale); w.putF64(m.slope); w.putF64(m.intercept)
  w.putInt(m.iterations); w.putBool(m.converged)
  w.putF64(m.initialObjective); w.putF64(m.finalObjective)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[PlattCalibration]):PlattCalibration =
  result=PlattCalibration(center:r.getF64(),scale:r.getF64(),slope:r.getF64(),intercept:r.getF64(),
    iterations:r.getInt(),converged:r.getBool(),initialObjective:r.getF64(),finalObjective:r.getF64())
  codecCheck(result.valid,"invalid Platt calibration")
proc checkIsotonic(m:IsotonicCalibration) =
  codecCheck(m.knots.len>0 and m.knots.len==m.probabilities.len,"invalid isotonic shape")
  for i,k in m.knots:
    let p=m.probabilities[i]
    codecCheck(finiteNumber(k) and abs(k)<=3.5e38 and finiteNumber(p) and p>=0 and p<=1,"invalid isotonic knot")
    if i>0: codecCheck(k>m.knots[i-1] and p>=m.probabilities[i-1],"unordered isotonic knot")
proc encodeClassicPayload*(w:var ClassicWriter;m:IsotonicCalibration) =
  checkIsotonic(m)
  w.putCount(m.knots.len)
  for i,k in m.knots: w.putF64(k); w.putF64(m.probabilities[i])
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[IsotonicCalibration]):IsotonicCalibration =
  let n=r.getCount(16)
  result.knots=newSeq[float64](n); result.probabilities=newSeq[float64](n)
  for i in 0..<n: result.knots[i]=r.getF64(); result.probabilities[i]=r.getF64()
  checkIsotonic(result)
