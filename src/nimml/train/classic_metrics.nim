## Metrics for scalar regression, scalar class IDs and binary ranking.
## Strict shape/finite validation; FP64 reductions, tie-aware AUC/AP.
import std/[math, tables, algorithm]
import ../core/tensor
import ../data/class_labels
import ./metrics

proc finiteMetric(v:float64):bool {.inline.} =
  classify(v) notin {fcNan,fcInf,fcNegInf}

proc paired(pred,truth:Tensor):tuple[p,y:Tensor] =
  if pred==nil or truth==nil or pred.shape!=truth.shape or pred.numel==0:
    raise newException(ValueError,"metric: equal nonempty tensor shapes required")
  (pred.contiguous,truth.contiguous)

proc scalarPairs(pred,truth:Tensor):tuple[p,y:Tensor] =
  if pred==nil or truth==nil or pred.shape.len notin [1,2] or
     truth.shape.len notin [1,2] or
     (pred.shape.len==2 and pred.shape[1]!=1) or
     (truth.shape.len==2 and truth.shape[1]!=1) or
     pred.numel!=truth.numel or pred.numel==0:
    raise newException(ValueError,"metric: scalar predictions and labels required")
  (pred.contiguous,truth.contiguous)

proc errorSum(pred,truth:Tensor; squared:bool):float64 =
  let (p,y)=paired(pred,truth)
  for i in 0..<p.numel:
    let a=float64(p.basePtr[i]); let b=float64(y.basePtr[i])
    if not finiteMetric(a) or not finiteMetric(b):
      raise newException(ValueError,"metric: non-finite observation")
    let d=a-b
    result+= (if squared: d*d else: abs(d))

proc meanAbsoluteError*(pred,truth:Tensor):float64 =
  errorSum(pred,truth,false)/float64(pred.numel)
proc meanSquaredError*(pred,truth:Tensor):float64 =
  errorSum(pred,truth,true)/float64(pred.numel)
proc rootMeanSquaredError*(pred,truth:Tensor):float64 =
  sqrt(meanSquaredError(pred,truth))

proc labelAccuracy*(pred,truth:Tensor):float64 =
  let (p,y)=scalarPairs(pred,truth)
  let a=classIds(p); let b=classIds(y)
  var hits=0
  for i in 0..<a.len:
    if a[i]==b[i]: inc hits
  float64(hits)/float64(a.len)

proc balancedAccuracy*(pred,truth:Tensor):float64 =
  ## Mean recall over classes present in truth (not over label ID range).
  let (p,y)=scalarPairs(pred,truth)
  let a=classIds(p); let b=classIds(y)
  var counts=initTable[int,tuple[n,hits:int]]()
  for i,c in b:
    var t=counts.mgetOrPut(c,(0,0))
    inc t.n
    if a[i]==c: inc t.hits
    counts[c]=t
  for _,t in counts: result+=float64(t.hits)/float64(t.n)
  result/=float64(counts.len)

proc binaryLabel(v:float64):bool =
  if v!=0 and v!=1: raise newException(ValueError,"binary metric: labels must be 0 or 1")
  v==1

proc binaryLogLoss*(prob,truth:Tensor; epsilon=1e-15):float64 =
  if not finiteMetric(epsilon) or epsilon<=0 or epsilon>=0.5:
    raise newException(ValueError,"invalid log-loss epsilon")
  let (p,y)=scalarPairs(prob,truth)
  for i in 0..<p.numel:
    let v=float64(p.basePtr[i])
    if not finiteMetric(v) or v<0 or v>1:
      raise newException(ValueError,"log loss requires probabilities in [0,1]")
    let positive=binaryLabel(float64(y.basePtr[i]))
    # Clip each probability directly, avoiding 1-epsilon rounding to 1.
    result-=ln(max(epsilon,min(1.0-epsilon,(if positive: v else: 1.0-v))))
  result/=float64(p.numel)

type RankingEntry=tuple[score:float64,positive:bool]
proc ranking(scores,truth:Tensor):tuple[rows:seq[RankingEntry],positives:int] =
  let (p,y)=scalarPairs(scores,truth)
  result.rows=newSeq[RankingEntry](p.numel)
  for i in 0..<p.numel:
    let s=float64(p.basePtr[i])
    if not finiteMetric(s): raise newException(ValueError,"non-finite ranking score")
    let positive=binaryLabel(float64(y.basePtr[i]))
    result.rows[i]=(s,positive)
    if positive: inc result.positives
  result.rows.sort(proc(a,b:RankingEntry):int=cmp(b.score,a.score))

proc rocAuc*(scores,truth:Tensor):float64 =
  ## Probability a positive outranks a negative; ties count one half.
  let (r,np)=ranking(scores,truth)
  let nn=r.len-np
  if np==0 or nn==0: raise newException(ValueError,"ROC AUC requires both classes")
  var i=0
  var positives=0
  while i<r.len:
    var j=i
    var p=0
    while j<r.len and r[j].score==r[i].score:
      if r[j].positive: inc p
      inc j
    let n=j-i-p
    result+=float64(n)*(float64(positives)+0.5*float64(p))
    positives+=p
    i=j
  result/=float64(np)*float64(nn)

proc averagePrecision*(scores,truth:Tensor):float64 =
  ## Step-wise precision-recall area (not trapezoidal interpolation).
  ## All equal scores form a single threshold; no positives is undefined.
  let (r,np)=ranking(scores,truth)
  if np==0: raise newException(ValueError,"average precision requires positives")
  var i=0
  var positives=0
  while i<r.len:
    var j=i
    var p=0
    while j<r.len and r[j].score==r[i].score:
      if r[j].positive: inc p
      inc j
    positives+=p
    result+=float64(p)/float64(np)*float64(positives)/float64(j)
    i=j

type
  RegressionErrorKind* = enum reMae,reMse,reRmse
  RegressionErrorMetric* = ref object of Metric
    kind:RegressionErrorKind
    total:float64
    count:int

proc metricMAE*(name="mae"):RegressionErrorMetric =
  RegressionErrorMetric(name:name,kind:reMae)
proc metricMSE*(name="mse"):RegressionErrorMetric =
  RegressionErrorMetric(name:name,kind:reMse)
proc metricRMSE*(name="rmse"):RegressionErrorMetric =
  RegressionErrorMetric(name:name,kind:reRmse)
method reset*(m:RegressionErrorMetric) =
  m.total=0; m.count=0
method update*(m:RegressionErrorMetric,pred,yb:Tensor,weight:int=1) =
  # Every element contributes once irrespective of batch size; RMSE is
  # computed only after merging all squared errors.
  m.total+=errorSum(pred,yb,m.kind!=reMae)
  m.count+=pred.numel
method result*(m:RegressionErrorMetric):float32 =
  if m.count==0: return 0
  let v=m.total/float64(m.count)
  float32(if m.kind==reRmse: sqrt(v) else: v)
