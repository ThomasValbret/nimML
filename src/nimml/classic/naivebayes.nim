## GaussianNB : log-posterior vectorisé par classe (axpy/scale SIMD).
import std/[math, algorithm]
import ../core/[alloc, tensor]
import ../ops/simd
import ../data/sample_weights
import ../parallel/pool

type
  GaussianNB* = object
    classes*: seq[int]
    mean*, varr*: Tensor      # [C, D]
    logPrior*: seq[float64]
    smoothing*: float32

proc fitGaussianNB*(X, y: Tensor, smoothing = 1e-9'f32): GaussianNB =
  doAssert X.shape.len == 2 and y.shape[0] == X.shape[0]
  let N = X.shape[0]
  let D = X.shape[1]
  var cset: seq[int] = @[]
  let strideY = y.numel div N
  for i in 0..<N:
    let c = int(y.basePtr[i * strideY])
    if c notin cset: cset.add(c)
  cset.sort()
  result.classes = cset
  let C = cset.len
  doAssert C >= 1
  result.mean = zeros([C, D])
  result.varr = zeros([C, D])
  result.logPrior = newSeq[float64](C)
  result.smoothing = smoothing
  var counts = newSeq[int](C)
  let classIdx = cset
  for i in 0..<N:
    let lab = int(y.basePtr[i * strideY])
    var ci = 0
    while classIdx[ci] != lab: inc ci
    inc counts[ci]
    axpyPS(offsetPtr(result.mean.basePtr, ci * D),
           offsetPtr(X.basePtr, i * D), 1.0'f32, D)
  for ci in 0..<C:
    # classe absente : prior très bas, variance = smoothing
    if counts[ci] == 0:
      result.logPrior[ci] = ln(1e-12)
      let pv = offsetPtr(result.varr.basePtr, ci * D)
      for j in 0..<D: pv[j] = smoothing
      continue
    let inv = 1.0'f32 / Scalar(counts[ci])
    scalePS(offsetPtr(result.mean.basePtr, ci * D),
            offsetPtr(result.mean.basePtr, ci * D), inv, D)
    result.logPrior[ci] = ln(float64(counts[ci]) / float64(N))
  for i in 0..<N:
    let lab = int(y.basePtr[i * strideY])
    var ci = 0
    while classIdx[ci] != lab: inc ci
    let pm = offsetPtr(result.mean.basePtr, ci * D)
    let pv = offsetPtr(result.varr.basePtr, ci * D)
    let px = offsetPtr(X.basePtr, i * D)
    for j in 0..<D:
      let d = px[j] - pm[j]
      pv[j] += d * d
  for ci in 0..<C:
    if counts[ci] == 0: continue
    let inv = 1.0'f32 / Scalar(max(1, counts[ci] - 1))
    let pv = offsetPtr(result.varr.basePtr, ci * D)
    for j in 0..<D:
      pv[j] = pv[j] * inv + smoothing
      if pv[j] < smoothing: pv[j] = smoothing  # variance nulle → smoothing

proc finite64(v:float64):bool {.inline.} =
  classify(v) notin {fcNan,fcInf,fcNegInf}

proc compensated(sum,correction:var float64;v:float64) {.inline.} =
  let next=sum+v
  if abs(sum)>=abs(v): correction+=(sum-next)+v
  else: correction+=(v-next)+sum
  sum=next

proc fitGaussianNB*(raw,y:Tensor;sampleWeight:Tensor;smoothing=1e-9'f32):GaussianNB =
  ## Weighted population moments + absolute variance smoothing. Keep the
  ## historical unweighted sample-variance estimator and wire layout.
  if raw==nil or raw.shape.len!=2 or raw.shape[0]<=0 or raw.shape[1]<=0 or
     not finite64(float64(smoothing)) or smoothing<=0:
    raise newException(ValueError,"invalid weighted Gaussian NB features or smoothing")
  let x=raw.contiguous; let n=x.shape[0]; let d=x.shape[1]; let px=x.basePtr
  let weight=checkedSampleWeights(sampleWeight,n)
  let lab=weightedClassRows(y,weight.values,n); let nc=lab.ids.len
  for i in 0..<x.numel:
    if not finite64(float64(px[i])): raise newException(ValueError,"nonfinite Gaussian NB feature")
  result.classes=lab.ids
  result.smoothing=smoothing
  result.logPrior=newSeq[float64](nc)
  result.mean=empty([nc,d]); result.varr=empty([nc,d])
  let pm=result.mean.basePtr; let pv=result.varr.basePtr
  var grouped=newSeq[seq[int]](nc)
  for i in lab.active: grouped[lab.index[i]].add(i)
  for k in 0..<nc: result.logPrior[k]=ln(lab.mass[k]/weight.total)
  # Independent class/feature moments. No row copies or float32 sums;
  # second pass around the unrounded mean avoids cancellation of E[x²]-E[x]².
  parallelForWork(nc*d,float64(n)*float64(d)*4.0,
    proc(first,last:int) {.gcsafe.} =
      for at in first..<last:
        let k=at div d; let j=at mod d
        var sum=0.0; var correction=0.0
        for i in grouped[k]:
          compensated(sum,correction,weight.values[i]*float64(px[i*d+j]))
        let mean=(sum+correction)/lab.mass[k]
        sum=0; correction=0
        for i in grouped[k]:
          let delta=float64(px[i*d+j])-mean
          compensated(sum,correction,weight.values[i]*delta*delta)
        let variance=(sum+correction)/lab.mass[k]+float64(smoothing)
        if not finite64(mean) or abs(mean)>3.4028234663852886e38 or
           not finite64(variance) or variance>3.4028234663852886e38 or variance<=0:
          # Defer validation to the caller; a worker exception would
          # otherwise change ValueError into WorkerJobError.
          pm[at]=0; pv[at]=NaN.float32
        else:
          pm[at]=Scalar(mean); pv[at]=Scalar(variance))
  for at in 0..<result.varr.numel:
    if not finite64(float64(pv[at])) or pv[at]<=0:
      raise newException(ValueError,"Gaussian NB fitted moment outside Float32")

proc gaussianOutput(m:GaussianNB;raw:Tensor;probabilities:bool):Tensor =
  if raw==nil or raw.shape.len!=2 or m.mean==nil or m.varr==nil or m.classes.len<1 or
     m.mean.shape!= @[m.classes.len,raw.shape[1]] or m.varr.shape!=m.mean.shape or
     m.logPrior.len!=m.classes.len or not finite64(float64(m.smoothing)) or m.smoothing<=0:
    raise newException(ValueError,"Gaussian NB feature mismatch or invalid state")
  let x=raw.contiguous; let mean=m.mean.contiguous; let variance=m.varr.contiguous
  let n=x.shape[0]; let d=x.shape[1]; let nc=m.classes.len
  let px=x.basePtr; let pm=mean.basePtr; let pv=variance.basePtr
  for i in 0..<x.numel:
    if not finite64(float64(px[i])): raise newException(ValueError,"nonfinite Gaussian NB query")
  for i in 0..<mean.numel:
    if not finite64(float64(pm[i])) or not finite64(float64(pv[i])) or pv[i]<0:
      raise newException(ValueError,"invalid Gaussian NB parameter")
  for v in m.logPrior:
    if not finite64(v): raise newException(ValueError,"invalid Gaussian NB prior")
  result=empty([n,if probabilities: nc else: 1]); let pr=result.basePtr
  let floorVariance=float64(m.smoothing)
  # Compute scores in FP64: even a finite F32 query can overflow d*d
  # in the historic F32 predictor. Preserve sorted class tie-breaking.
  parallelForWork(n,float64(n)*float64(nc)*float64(d),
    proc(first,last:int) {.gcsafe.} =
      var scores=newSeq[float64](nc)
      for i in first..<last:
        var best=0
        for k in 0..<nc:
          var score=m.logPrior[k]
          for j in 0..<d:
            let v=max(float64(pv[k*d+j]),floorVariance)
            let delta=float64(px[i*d+j])-float64(pm[k*d+j])
            score-=0.5*(ln(2.0*PI)+ln(v)+delta*delta/v)
          scores[k]=score
          if score>scores[best]: best=k
        if probabilities:
          var total=0.0
          for k in 0..<nc: total+=exp(scores[k]-scores[best])
          for k in 0..<nc: pr[i*nc+k]=Scalar(exp(scores[k]-scores[best])/total)
        else: pr[i]=Scalar(m.classes[best]))

proc predictGaussianNB*(m:GaussianNB;X:Tensor):Tensor =
  gaussianOutput(m,X,false)

proc predictGaussianProba*(m:GaussianNB;X:Tensor):Tensor =
  ## Probability columns follow m.classes; this is not calibration.
  gaussianOutput(m,X,true)
