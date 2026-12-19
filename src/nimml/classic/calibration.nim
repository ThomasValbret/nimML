## Held-out temperature scaling for multiclass logits.
## Optimize inverse temperature (convex NLL), never fit on training predictions.
import std/math
import ../core/[alloc,tensor]
import ../data/class_labels
import ../parallel/pool
import ./persist_codec

type TemperatureCalibration* = object
  width:int
  temperature*,beforeNll*,afterNll*:float64

proc finite(v:float64):bool {.inline.} = classify(v) notin {fcNan,fcInf,fcNegInf}
proc logitsInput(x:Tensor;training:bool):Tensor =
  if x==nil or x.shape.len!=2 or x.shape[1]<2 or (training and x.shape[0]<=0):
    raise newException(ValueError,"calibration requires logits [N,C], C>=2")
  result=x.contiguous
  for i in 0..<result.numel:
    if not finite(float64(result.basePtr[i])): raise newException(ValueError,"nonfinite logits")

proc evaluate(x:Tensor;labels:seq[int];beta:float64):tuple[nll,derivative:float64] =
  let n=x.shape[0]; let c=x.shape[1]; let p=x.basePtr
  for i in 0..<n:
    var hi=float64(p[i*c])
    for k in 1..<c: hi=max(hi,float64(p[i*c+k]))
    let correct=float64(p[i*c+labels[i]])-hi
    var sum=0.0; var weighted=0.0
    for k in 0..<c:
      let z=float64(p[i*c+k])-hi
      let e=exp(beta*z)
      sum+=e
      weighted+=e*z
    result.nll+=(ln(sum)-beta*correct)/float64(n)
    result.derivative+=(weighted/sum-correct)/float64(n)

proc fitTemperatureScaling*(raw,y:Tensor;minTemperature=0.05;maxTemperature=20.0):TemperatureCalibration =
  ## y contains column indices (0..C-1), not arbitrary original class IDs.
  let x=logitsInput(raw,true)
  let ids=classIds(y); let n=x.shape[0]; let c=x.shape[1]
  if ids.len!=n: raise newException(ValueError,"calibration label count mismatch")
  for k in ids:
    if k<0 or k>=c: raise newException(ValueError,"calibration label outside logit columns")
  if not finite(minTemperature) or not finite(maxTemperature) or minTemperature<1e-12 or
     minTemperature>1 or maxTemperature<1 or maxTemperature>1e12:
    raise newException(ValueError,"temperature interval must contain 1 and lie within [1e-12,1e12]")
  let base=evaluate(x,ids,1.0)
  var lo=1.0/maxTemperature; var hi=1.0/minTemperature
  var beta=1.0
  if base.derivative!=0:
    if evaluate(x,ids,lo).derivative>=0: beta=lo
    elif evaluate(x,ids,hi).derivative<=0: beta=hi
    else:
      for step in 0..<80:
        let mid=lo+(hi-lo)*0.5
        if evaluate(x,ids,mid).derivative>0: hi=mid
        else: lo=mid
      beta=lo+(hi-lo)*0.5
  let fitted=evaluate(x,ids,beta).nll
  # Retain identity in the event of round-off.
  if fitted>=base.nll:
    result=TemperatureCalibration(width:c,temperature:1.0,beforeNll:base.nll,afterNll:base.nll)
  else:
    result=TemperatureCalibration(width:c,temperature:1.0/beta,beforeNll:base.nll,afterNll:fitted)

proc applyTemperatureScaling*(m:TemperatureCalibration;raw:Tensor):Tensor =
  let x=logitsInput(raw,false)
  let n=x.shape[0]; let c=x.shape[1]; let p=x.basePtr
  if c!=m.width or not finite(m.temperature) or m.temperature<1e-12 or m.temperature>1e12:
    raise newException(ValueError,"unfitted or incompatible temperature model")
  result=empty([n,c]); let o=result.basePtr
  let beta=1.0/m.temperature
  parallelForWork(n,float64(n)*float64(c),proc(first,last:int) {.gcsafe.} =
    for i in first..<last:
      var hi=float64(p[i*c])
      for k in 1..<c: hi=max(hi,float64(p[i*c+k]))
      var sum=0.0
      for k in 0..<c: sum+=exp(beta*(float64(p[i*c+k])-hi))
      for k in 0..<c: o[i*c+k]=Scalar(exp(beta*(float64(p[i*c+k])-hi))/sum))

proc classicWidth*(m:TemperatureCalibration):int =
  codecCheck(m.width>=2 and finiteNumber(m.temperature) and m.temperature>=1e-12 and
    m.temperature<=1e12 and finiteNumber(m.beforeNll) and finiteNumber(m.afterNll) and
    m.beforeNll>=0 and m.afterNll>=0 and m.afterNll<=m.beforeNll,"invalid temperature calibration")
  m.width
proc encodeClassicPayload*(w:var ClassicWriter;m:TemperatureCalibration) =
  w.putInt(classicWidth(m)); w.putF64(m.temperature)
  w.putF64(m.beforeNll); w.putF64(m.afterNll)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[TemperatureCalibration]):TemperatureCalibration =
  result=TemperatureCalibration(width:r.getInt(),temperature:r.getF64(),
    beforeNll:r.getF64(),afterNll:r.getF64())
  discard classicWidth(result)
