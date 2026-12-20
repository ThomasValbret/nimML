## Multiclass metrics with explicit class-column order and missing-class
## semantics. Existing binary / scalar metric contracts remain unchanged.
import std/[math,tables,algorithm]
import ../core/[alloc,tensor]
import ../data/class_labels

type
  ClassScores* = object
    precision*,recall*,f1*:float64
    precisionDefined*,recallDefined*,f1Defined*:bool
  ClassReportEntry* = object
    id*:int
    support*,predicted*,truePositive*:int64
    scores*:ClassScores
  ClassificationReport* = object
    classes*:seq[ClassReportEntry]
    confusion*:TensorOf[int64] # rows = truth, columns = predictions
    accuracy*,balancedAccuracy*:float64
    macroAverage*,microAverage*,weightedAverage*:ClassScores
  ProbabilityReport* = object
    logLoss*,brierScore*,accuracy*:float64
  ReliabilityBin* = object
    lower*,upper*:float64
    count*:int
    meanConfidence*,accuracy*:float64
  ReliabilityReport* = object
    bins*:seq[ReliabilityBin]
    ece*,mce*:float64
  RankingScores* = object
    rocAuc*,averagePrecision*:float64
    rocDefined*,apDefined*:bool
  ClassRankingEntry* = object
    id*:int
    support*:int
    scores*:RankingScores
  RankingAggregate* = object
    scores*:RankingScores
    rocClasses*,apClasses*:int # number of contributing classes
  MulticlassRankingReport* = object
    classes*:seq[ClassRankingEntry]
    macroAverage*,weightedAverage*:RankingAggregate
    microAverage*:RankingScores

proc finite(v:float64):bool {.inline.} = classify(v) notin {fcNan,fcInf,fcNegInf}
proc classMap(ids:openArray[int];minClasses:int):Table[int,int] =
  if ids.len<minClasses: raise newException(ValueError,"too few metric classes")
  result=initTable[int,int]()
  for k,id in ids:
    if checkedClassId(float64(Scalar(id)))!=id or id in result:
      raise newException(ValueError,"class order must have unique Float32-representable IDs")
    result[id]=k
proc mapped(y:Tensor;mapping:Table[int,int];n:int):seq[int] =
  let labels=classIds(y)
  if labels.len!=n or n==0: raise newException(ValueError,"metric label count mismatch")
  result=newSeq[int](n)
  for i,v in labels:
    if v notin mapping: raise newException(ValueError,"label absent from explicit class order")
    result[i]=mapping[v]

proc classColumnIndices*(truth:Tensor;classOrder:openArray[int]):Tensor =
  ## Convert arbitrary labels to [N,1] column indices, e.g. for temperature
  ## scaling. Column order is NOT sorted or inferred from the held-out set.
  let mapping=classMap(classOrder,1)
  if classOrder.len>16_777_217: raise newException(ValueError,"column index outside exact Float32")
  let n=if truth==nil: 0 else: truth.numel
  let values=mapped(truth,mapping,n)
  result=empty([n,1])
  for i,k in values: result.basePtr[i]=Scalar(k)

proc rates(tp,predicted,actual:int64):ClassScores =
  result.precisionDefined=predicted>0
  result.recallDefined=actual>0
  result.f1Defined=predicted>0 or actual>0
  if result.precisionDefined: result.precision=float64(tp)/float64(predicted)
  if result.recallDefined: result.recall=float64(tp)/float64(actual)
  if result.f1Defined:
    result.f1=2.0*float64(tp)/(float64(predicted)+float64(actual))

proc addRates(a:var ClassScores;b:ClassScores;weight:float64) =
  a.precision+=weight*b.precision
  a.recall+=weight*b.recall
  a.f1+=weight*b.f1

proc classificationReport*(pred,truth:Tensor;classOrder:openArray[int];
                           maxConfusionCells=4_000_000):ClassificationReport =
  ## Macro averages include ALL explicit classes with undefined rates
  ## treated as zero; per-class flags distinguish undefined from zero.
  ## Balanced accuracy uses only classes actually present in truth.
  let mapping=classMap(classOrder,1); let c=classOrder.len
  let n=if truth==nil: 0 else: truth.numel
  if maxConfusionCells<1 or c>maxConfusionCells div c:
    raise newException(ValueError,"confusion matrix exceeds cell budget")
  let y=mapped(truth,mapping,n); let p=mapped(pred,mapping,n)
  result.confusion=zerosOf[int64]([c,c])
  result.classes=newSeq[ClassReportEntry](c)
  for k,id in classOrder: result.classes[k].id=id
  for i,a in y:
    let b=p[i]
    inc result.confusion.basePtr[a*c+b]
    inc result.classes[a].support
    inc result.classes[b].predicted
    if a==b: inc result.classes[a].truePositive
  var hits=0'i64; var present=0
  for e in result.classes.mitems:
    e.scores=rates(e.truePositive,e.predicted,e.support)
    hits+=e.truePositive
    result.macroAverage.addRates(e.scores,1.0/float64(c))
    result.weightedAverage.addRates(e.scores,float64(e.support)/float64(n))
    if e.support>0:
      result.balancedAccuracy+=e.scores.recall
      inc present
  result.macroAverage.precisionDefined=true
  result.macroAverage.recallDefined=true
  result.macroAverage.f1Defined=true
  result.weightedAverage.precisionDefined=true
  result.weightedAverage.recallDefined=true
  result.weightedAverage.f1Defined=true
  result.microAverage=rates(hits,int64(n),int64(n))
  result.accuracy=float64(hits)/float64(n)
  result.balancedAccuracy/=float64(present)

proc matrix(scores,truth:Tensor;ids:openArray[int]):tuple[x:Tensor,y:seq[int]] =
  if scores==nil or scores.shape.len!=2 or scores.shape[0]<=0 or
     scores.shape[1]!=ids.len:
    raise newException(ValueError,"metric expects [N,C] score matrix matching class order")
  let mapping=classMap(ids,2)
  result=(scores.contiguous,mapped(truth,mapping,scores.shape[0]))
proc checkScore(v:float64):float64 {.inline.} =
  if not finite(v): raise newException(ValueError,"nonfinite multiclass score")
  v
proc checkProbability(v:float64):float64 {.inline.} =
  if not finite(v) or v<0 or v>1: raise newException(ValueError,"invalid probability")
  v
proc checkTolerance(t:float64) =
  if not finite(t) or t<0 or t>0.01: raise newException(ValueError,"invalid probability sum tolerance")
proc checkEpsilon(e:float64) =
  if not finite(e) or e<=0 or e>=0.5: raise newException(ValueError,"invalid log loss epsilon")
proc checkSum(sum,tol:float64) =
  if abs(sum-1)>tol: raise newException(ValueError,"probability row must sum to one")

proc multiclassProbabilityReport*(prob,truth:Tensor;classOrder:openArray[int];
                                  epsilon=1e-15;sumTolerance=1e-5):ProbabilityReport =
  ## Brier = mean over rows of SUM across classes of squared error (0..2
  ## for normalized rows), no division by C. No implicit renormalization.
  checkTolerance(sumTolerance); checkEpsilon(epsilon)
  let (x,y)=matrix(prob,truth,classOrder); let c=classOrder.len
  let p=x.basePtr
  var hits=0
  for i,a in y:
    var sum=0.0; var best=0; var bestValue= -1.0
    for k in 0..<c:
      let v=checkProbability(float64(p[i*c+k]))
      sum+=v
      if v>bestValue: best=k; bestValue=v
      let err=v-float64(ord(k==a))
      result.brierScore+=err*err
    checkSum(sum,sumTolerance)
    result.logLoss-=ln(max(epsilon,float64(p[i*c+a])))
    if best==a: inc hits
  result.logLoss/=float64(y.len)
  result.brierScore/=float64(y.len)
  result.accuracy=float64(hits)/float64(y.len)

proc multiclassLogLoss*(prob,truth:Tensor;classOrder:openArray[int];
                        epsilon=1e-15;sumTolerance=1e-5):float64 =
  multiclassProbabilityReport(prob,truth,classOrder,epsilon,sumTolerance).logLoss
proc multiclassBrierScore*(prob,truth:Tensor;classOrder:openArray[int];sumTolerance=1e-5):float64 =
  multiclassProbabilityReport(prob,truth,classOrder,sumTolerance=sumTolerance).brierScore

proc multiclassLogitNll*(logits,truth:Tensor;classOrder:openArray[int]):float64 =
  ## Stable log-sum-exp directly from logits, without probability clipping.
  let (x,y)=matrix(logits,truth,classOrder); let c=classOrder.len
  let p=x.basePtr
  for i,a in y:
    var hi=checkScore(float64(p[i*c]))
    for k in 1..<c: hi=max(hi,checkScore(float64(p[i*c+k])))
    var sum=0.0
    for k in 0..<c: sum+=exp(float64(p[i*c+k])-hi)
    result+=(hi-float64(p[i*c+a]))+ln(sum)
  result/=float64(y.len)

proc topKAccuracy*(scores,truth:Tensor;classOrder:openArray[int];k=1):float64 =
  ## Scores may be margins, logits or probabilities. Ties use column order;
  ## count the true class's rank in O(C) without sorting each row.
  let (x,y)=matrix(scores,truth,classOrder); let c=classOrder.len
  if k<1 or k>c: raise newException(ValueError,"invalid top-k")
  var hits=0
  for i,a in y:
    let target=checkScore(float64(x.basePtr[i*c+a]))
    var rank=0
    for j in 0..<c:
      let v=checkScore(float64(x.basePtr[i*c+j]))
      if v>target or (v==target and j<a): inc rank
    if rank<k: inc hits
  float64(hits)/float64(y.len)

proc newReliability(bins:int):ReliabilityReport =
  if bins<1 or bins>1_000_000: raise newException(ValueError,"invalid reliability bin count")
  result.bins=newSeq[ReliabilityBin](bins)
  for i in 0..<bins:
    result.bins[i].lower=float64(i)/float64(bins)
    result.bins[i].upper=float64(i+1)/float64(bins)
proc addReliability(r:var ReliabilityReport;confidence:float64;event:bool) =
  let k=min(r.bins.high,int(confidence*float64(r.bins.len)))
  inc r.bins[k].count
  r.bins[k].meanConfidence+=confidence
  r.bins[k].accuracy+=float64(ord(event))
proc finishReliability(r:var ReliabilityReport;n:int) =
  for b in r.bins.mitems:
    if b.count>0:
      b.meanConfidence/=float64(b.count)
      b.accuracy/=float64(b.count)
      let error=abs(b.meanConfidence-b.accuracy)
      r.ece+=float64(b.count)/float64(n)*error
      r.mce=max(r.mce,error)

proc multiclassReliability*(prob,truth:Tensor;classOrder:openArray[int];
                            bins=10;sumTolerance=1e-5):ReliabilityReport =
  ## Top-label confidence vs correctness. Tie resolves to first column.
  ## Empty bins have count 0 (mean/accuracy placeholders 0).
  checkTolerance(sumTolerance)
  let (x,y)=matrix(prob,truth,classOrder); let c=classOrder.len
  result=newReliability(bins)
  for i,a in y:
    var best=0; var confidence= -1.0; var sum=0.0
    for k in 0..<c:
      let v=checkProbability(float64(x.basePtr[i*c+k])); sum+=v
      if v>confidence: best=k; confidence=v
    checkSum(sum,sumTolerance)
    result.addReliability(confidence,best==a)
  result.finishReliability(y.len)

proc binaryReliability*(prob,truth:Tensor;bins=10):ReliabilityReport =
  ## Positive-class probability vs frequency of label 1, not top-label ECE.
  if prob==nil or prob.shape.len notin [1,2] or
     (prob.shape.len==2 and prob.shape[1]!=1) or prob.numel==0:
    raise newException(ValueError,"binary reliability needs scalar probabilities")
  let y=mapped(truth,classMap([0,1],2),prob.numel); let p=prob.contiguous
  result=newReliability(bins)
  for i,a in y: result.addReliability(checkProbability(float64(p.basePtr[i])),a==1)
  result.finishReliability(y.len)

type RankItem=tuple[score:Scalar,positive:bool]
proc rankBoth(rows:var seq[RankItem];positives:int):RankingScores =
  let negatives=rows.len-positives
  result.rocDefined=positives>0 and negatives>0
  result.apDefined=positives>0
  if not result.apDefined: return
  rows.sort(proc(a,b:RankItem):int=cmp(b.score,a.score))
  var i=0; var seenP=0
  while i<rows.len:
    var j=i; var p=0
    while j<rows.len and rows[j].score==rows[i].score:
      if rows[j].positive: inc p
      inc j
    if result.rocDefined:
      result.rocAuc+=float64(j-i-p)*(float64(seenP)+0.5*float64(p))
    seenP+=p
    result.averagePrecision+=float64(p)/float64(positives)*float64(seenP)/float64(j)
    i=j
  if result.rocDefined: result.rocAuc/=float64(positives)*float64(negatives)

proc multiclassRanking*(scores,truth:Tensor;classOrder:openArray[int];
                        includeMicro=true;maxRankingEntries=10_000_000):MulticlassRankingReport =
  ## One-vs-rest AUC and AP with grouped ties. Absent positives: both
  ## undefined; absent negatives: AUC undefined, AP defined. Macro and
  ## weighted average skip undefined classes per metric, expose counts.
  ## Micro flattens all (row,class) pairs; opt out to bound scratch to N.
  let (x,y)=matrix(scores,truth,classOrder); let c=classOrder.len; let n=y.len
  if maxRankingEntries<1 or n>maxRankingEntries or
     (includeMicro and n>maxRankingEntries div c):
    raise newException(ValueError,"ranking scratch exceeds entry budget")
  for i in 0..<x.numel: discard checkScore(float64(x.basePtr[i]))
  var counts=newSeq[int](c)
  for a in y: inc counts[a]
  var rows=newSeq[RankItem](n)
  var rocWeight=0.0; var apWeight=0.0
  for k,id in classOrder:
    for i,a in y: rows[i]=(x.basePtr[i*c+k],a==k)
    let s=rankBoth(rows,counts[k])
    result.classes.add(ClassRankingEntry(id:id,support:counts[k],scores:s))
    let weight=float64(counts[k])
    if s.rocDefined:
      inc result.macroAverage.rocClasses; inc result.weightedAverage.rocClasses
      result.macroAverage.scores.rocAuc+=s.rocAuc
      result.weightedAverage.scores.rocAuc+=weight*s.rocAuc
      rocWeight+=weight
    if s.apDefined:
      inc result.macroAverage.apClasses; inc result.weightedAverage.apClasses
      result.macroAverage.scores.averagePrecision+=s.averagePrecision
      result.weightedAverage.scores.averagePrecision+=weight*s.averagePrecision
      apWeight+=weight
  if result.macroAverage.rocClasses>0:
    result.macroAverage.scores.rocDefined=true; result.weightedAverage.scores.rocDefined=true
    result.macroAverage.scores.rocAuc/=float64(result.macroAverage.rocClasses)
    result.weightedAverage.scores.rocAuc/=rocWeight
  if result.macroAverage.apClasses>0:
    result.macroAverage.scores.apDefined=true; result.weightedAverage.scores.apDefined=true
    result.macroAverage.scores.averagePrecision/=float64(result.macroAverage.apClasses)
    result.weightedAverage.scores.averagePrecision/=apWeight
  if includeMicro:
    rows.setLen(n*c)
    for i,a in y:
      for k in 0..<c: rows[i*c+k]=(x.basePtr[i*c+k],a==k)
    result.microAverage=rankBoth(rows,n)
