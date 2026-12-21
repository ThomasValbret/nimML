## Additive weighted classic metrics. All observations (including zero
## weight) are validated; undefined classes use mass, not row count.
import std/[math,tables,algorithm]
import ../core/[alloc,tensor]
import ../data/[class_labels,sample_weights]
import ./multiclass_metrics

proc finite(v:float64):bool {.inline.} = classify(v) notin {fcNan,fcInf,fcNegInf}
proc require(ok:bool;msg:string) =
  if not ok: raise newException(ValueError,msg)
proc scalarVector(x:Tensor):bool =
  x!=nil and x.shape.len in [1,2] and (x.shape.len==1 or x.shape[1]==1) and x.numel>0
proc pairs(p,y:Tensor):tuple[p,y:Tensor] =
  require(scalarVector(p) and scalarVector(y) and p.numel==y.numel,"weighted metric requires matching scalar rows")
  (p.contiguous,y.contiguous)
proc checkValue(v:float64):float64 {.inline.} =
  require(finite(v),"nonfinite weighted metric observation")
  v

proc weightedError(p,y,sampleWeight:Tensor;squared:bool):float64 =
  let (a,b)=pairs(p,y)
  let w=checkedSampleWeights(sampleWeight,a.numel)
  for i in 0..<a.numel:
    let d=checkValue(float64(a.basePtr[i]))-checkValue(float64(b.basePtr[i]))
    result+=w.values[i]/w.total*(if squared: d*d else: abs(d))
proc weightedMeanAbsoluteError*(pred,truth,sampleWeight:Tensor):float64 =
  weightedError(pred,truth,sampleWeight,false)
proc weightedMeanSquaredError*(pred,truth,sampleWeight:Tensor):float64 =
  weightedError(pred,truth,sampleWeight,true)
proc weightedRootMeanSquaredError*(pred,truth,sampleWeight:Tensor):float64 =
  sqrt(weightedMeanSquaredError(pred,truth,sampleWeight))
proc weightedLabelAccuracy*(pred,truth,sampleWeight:Tensor):float64 =
  let (a,b)=pairs(pred,truth)
  let p=classIds(a); let y=classIds(b)
  let w=checkedSampleWeights(sampleWeight,p.len)
  var hits=0.0
  for i,v in y:
    if p[i]==v: hits+=w.values[i]
  hits/w.total
proc weightedBalancedAccuracy*(pred,truth,sampleWeight:Tensor):float64 =
  let (a,b)=pairs(pred,truth)
  let p=classIds(a); let y=classIds(b)
  let w=checkedSampleWeights(sampleWeight,p.len)
  var counts=initTable[int,tuple[total,hits:float64]]()
  var ids:seq[int]
  for i,c in y:
    if w.values[i]>0:
      if c notin counts: ids.add(c)
      var t=counts.mgetOrPut(c,(0.0,0.0))
      t.total+=w.values[i]
      if p[i]==c: t.hits+=w.values[i]
      counts[c]=t
  ids.sort()
  for c in ids: result+=counts[c].hits/counts[c].total/float64(ids.len)

proc checkProb(v:float64):float64 =
  require(finite(v) and v>=0 and v<=1,"invalid weighted probability")
  v
proc checkEpsilon(e:float64) =
  require(finite(e) and e>0 and e<0.5,"invalid log loss epsilon")
proc checkTol(t:float64) =
  require(finite(t) and t>=0 and t<=0.01,"invalid probability sum tolerance")
proc binary(v:float64):bool =
  require(v==0 or v==1,"weighted binary labels must be 0 or 1")
  v==1
proc weightedBinaryLogLoss*(prob,truth,sampleWeight:Tensor;epsilon=1e-15):float64 =
  checkEpsilon(epsilon)
  let (p,y)=pairs(prob,truth)
  let w=checkedSampleWeights(sampleWeight,p.numel)
  for i in 0..<p.numel:
    let v=checkProb(float64(p.basePtr[i]))
    let pos=binary(float64(y.basePtr[i]))
    result-=w.values[i]/w.total*ln(max(epsilon,min(1-epsilon,(if pos: v else: 1-v))))

type WeightedClassEntry* = object
  id*:int
  support*,predicted*,truePositive*:float64
  scores*:ClassScores
type WeightedClassificationReport* = object
  classes*:seq[WeightedClassEntry]
  confusion*:TensorOf[float64] # raw weight mass, not rounded counts
  totalWeight*,accuracy*,balancedAccuracy*:float64
  macroAverage*,microAverage*,weightedAverage*:ClassScores

proc weightedRates(tp,pred,actual:float64):ClassScores =
  result.precisionDefined=pred>0; result.recallDefined=actual>0
  result.f1Defined=pred>0 or actual>0
  if pred>0: result.precision=tp/pred
  if actual>0: result.recall=tp/actual
  if result.f1Defined: result.f1=2*tp/(pred+actual)
proc accum(a:var ClassScores;b:ClassScores;w:float64) =
  a.precision+=w*b.precision; a.recall+=w*b.recall; a.f1+=w*b.f1
proc weightedClassificationReport*(pred,truth:Tensor;classOrder:openArray[int];sampleWeight:Tensor;
                                   maxConfusionCells=4_000_000):WeightedClassificationReport =
  let (a,b)=pairs(pred,truth)
  let c=classOrder.len
  require(c>0 and maxConfusionCells>0 and c<=maxConfusionCells div c,"weighted confusion matrix exceeds cell budget")
  let p=classColumnIndices(a,classOrder); let y=classColumnIndices(b,classOrder)
  let w=checkedSampleWeights(sampleWeight,y.numel)
  result.totalWeight=w.total
  result.confusion=zerosOf[float64]([c,c])
  result.classes=newSeq[WeightedClassEntry](c)
  for k,id in classOrder: result.classes[k].id=id
  for i in 0..<y.numel:
    let r=int(y.basePtr[i]); let k=int(p.basePtr[i]); let mass=w.values[i]
    result.confusion.basePtr[r*c+k]+=mass
    result.classes[r].support+=mass; result.classes[k].predicted+=mass
    if r==k: result.classes[r].truePositive+=mass
  var hits=0.0; var present=0
  for e in result.classes.mitems:
    e.scores=weightedRates(e.truePositive,e.predicted,e.support)
    hits+=e.truePositive
    result.macroAverage.accum(e.scores,1.0/float64(c))
    result.weightedAverage.accum(e.scores,e.support/w.total)
    if e.support>0:
      inc present; result.balancedAccuracy+=e.scores.recall
  result.balancedAccuracy/=float64(present)
  result.accuracy=hits/w.total
  result.microAverage=weightedRates(hits,w.total,w.total)
  result.macroAverage.precisionDefined=true; result.macroAverage.recallDefined=true; result.macroAverage.f1Defined=true
  result.weightedAverage.precisionDefined=true; result.weightedAverage.recallDefined=true; result.weightedAverage.f1Defined=true

proc matrix(scores,y:Tensor;ids:openArray[int]):tuple[x,labels:Tensor] =
  require(scores!=nil and scores.shape.len==2 and scores.shape[0]>0 and ids.len>=2 and
    scores.shape[1]==ids.len and scalarVector(y) and y.numel==scores.shape[0],"invalid weighted multiclass dimensions")
  (scores.contiguous,classColumnIndices(y,ids))
proc weightedMulticlassProbabilityReport*(prob,truth:Tensor;classOrder:openArray[int];sampleWeight:Tensor;
    epsilon=1e-15;sumTolerance=1e-5):ProbabilityReport =
  checkEpsilon(epsilon); checkTol(sumTolerance)
  let (x,y)=matrix(prob,truth,classOrder); let c=classOrder.len
  let w=checkedSampleWeights(sampleWeight,y.numel)
  for i in 0..<y.numel:
    let a=int(y.basePtr[i]); let mass=w.values[i]/w.total
    var best=0; var peak= -1.0; var sum=0.0; var brier=0.0
    for j in 0..<c:
      let v=checkProb(float64(x.basePtr[i*c+j]))
      sum+=v
      if v>peak: peak=v; best=j
      let e=v-float64(ord(j==a)); brier+=e*e
    require(abs(sum-1)<=sumTolerance,"probability row must sum to one")
    result.brierScore+=mass*brier
    result.logLoss-=mass*ln(max(epsilon,float64(x.basePtr[i*c+a])))
    if best==a: result.accuracy+=mass
proc weightedMulticlassLogLoss*(prob,truth:Tensor;classOrder:openArray[int];sampleWeight:Tensor;
    epsilon=1e-15;sumTolerance=1e-5):float64 =
  weightedMulticlassProbabilityReport(prob,truth,classOrder,sampleWeight,epsilon,sumTolerance).logLoss
proc weightedMulticlassBrierScore*(prob,truth:Tensor;classOrder:openArray[int];sampleWeight:Tensor;
    sumTolerance=1e-5):float64 =
  weightedMulticlassProbabilityReport(prob,truth,classOrder,sampleWeight,sumTolerance=sumTolerance).brierScore
proc weightedMulticlassLogitNll*(logits,truth:Tensor;classOrder:openArray[int];sampleWeight:Tensor):float64 =
  let (x,y)=matrix(logits,truth,classOrder); let c=classOrder.len
  let w=checkedSampleWeights(sampleWeight,y.numel)
  for i in 0..<y.numel:
    var hi=checkValue(float64(x.basePtr[i*c]))
    for j in 1..<c: hi=max(hi,checkValue(float64(x.basePtr[i*c+j])))
    var total=0.0
    for j in 0..<c: total+=exp(float64(x.basePtr[i*c+j])-hi)
    result+=w.values[i]/w.total*((hi-float64(x.basePtr[i*c+int(y.basePtr[i])]))+ln(total))
proc weightedTopKAccuracy*(scores,truth:Tensor;classOrder:openArray[int];sampleWeight:Tensor;k=1):float64 =
  let (x,y)=matrix(scores,truth,classOrder); let c=classOrder.len
  require(k>=1 and k<=c,"invalid weighted top-k")
  let w=checkedSampleWeights(sampleWeight,y.numel)
  for i in 0..<y.numel:
    let a=int(y.basePtr[i]); let target=checkValue(float64(x.basePtr[i*c+a]))
    var rank=0
    for j in 0..<c:
      let v=checkValue(float64(x.basePtr[i*c+j]))
      if v>target or (v==target and j<a): inc rank
    if rank<k: result+=w.values[i]/w.total

type WeightedRankItem=tuple[score:float64,positive:bool,mass:float64]
proc rankBoth(rows:var seq[WeightedRankItem]):RankingScores =
  var positives=0.0; var negatives=0.0
  for r in rows:
    if r.positive: positives+=r.mass
    else: negatives+=r.mass
  result.rocDefined=positives>0 and negatives>0
  result.apDefined=positives>0
  if not result.apDefined: return
  rows.sort(proc(a,b:WeightedRankItem):int=cmp(b.score,a.score))
  var i=0; var seenP=0.0; var seenN=0.0
  while i<rows.len:
    var j=i; var p=0.0; var n=0.0
    while j<rows.len and rows[j].score==rows[i].score:
      if rows[j].positive: p+=rows[j].mass
      else: n+=rows[j].mass
      inc j
    if result.rocDefined: result.rocAuc+=(n/negatives)*(seenP/positives+0.5*(p/positives))
    seenP+=p; seenN+=n
    if p>0: result.averagePrecision+=p/positives*(seenP/(seenP+seenN))
    i=j

proc weightedBinaryRanking*(scores,truth,sampleWeight:Tensor):RankingScores =
  let (p,y)=pairs(scores,truth)
  let w=checkedSampleWeights(sampleWeight,p.numel)
  var rows=newSeqOfCap[WeightedRankItem](p.numel)
  for i in 0..<p.numel:
    let s=checkValue(float64(p.basePtr[i])); let pos=binary(float64(y.basePtr[i]))
    if w.values[i]>0: rows.add((s,pos,w.values[i]))
  rankBoth(rows)
proc weightedRocAuc*(scores,truth,sampleWeight:Tensor):float64 =
  let r=weightedBinaryRanking(scores,truth,sampleWeight)
  require(r.rocDefined,"weighted ROC AUC requires positive mass in both classes")
  r.rocAuc
proc weightedAveragePrecision*(scores,truth,sampleWeight:Tensor):float64 =
  let r=weightedBinaryRanking(scores,truth,sampleWeight)
  require(r.apDefined,"weighted average precision needs positive class mass")
  r.averagePrecision

type WeightedReliabilityBin* = object
  lower*,upper*,mass*,meanConfidence*,accuracy*:float64
  count*:int # raw rows, including zero weight
type WeightedReliabilityReport* = object
  bins*:seq[WeightedReliabilityBin]
  totalWeight*,ece*,mce*:float64
proc initReliability(bins:int;total:float64):WeightedReliabilityReport =
  require(bins>=1 and bins<=1_000_000,"invalid weighted reliability bin count")
  result.totalWeight=total
  result.bins=newSeq[WeightedReliabilityBin](bins)
  for i in 0..<bins:
    result.bins[i].lower=float64(i)/float64(bins)
    result.bins[i].upper=float64(i+1)/float64(bins)
proc addBin(r:var WeightedReliabilityReport;prob:float64;event:bool;mass:float64) =
  let k=min(r.bins.high,int(prob*float64(r.bins.len)))
  inc r.bins[k].count
  r.bins[k].mass+=mass
  r.bins[k].meanConfidence+=mass*prob
  if event: r.bins[k].accuracy+=mass
proc finish(r:var WeightedReliabilityReport) =
  for b in r.bins.mitems:
    if b.mass>0:
      b.meanConfidence/=b.mass; b.accuracy/=b.mass
      let err=abs(b.meanConfidence-b.accuracy)
      r.ece+=b.mass/r.totalWeight*err; r.mce=max(r.mce,err)
proc weightedBinaryReliability*(prob,truth,sampleWeight:Tensor;bins=10):WeightedReliabilityReport =
  let (x,y)=pairs(prob,truth)
  let w=checkedSampleWeights(sampleWeight,x.numel)
  result=initReliability(bins,w.total)
  for i in 0..<x.numel:
    result.addBin(checkProb(float64(x.basePtr[i])),binary(float64(y.basePtr[i])),w.values[i])
  result.finish()
proc weightedMulticlassReliability*(prob,truth:Tensor;classOrder:openArray[int];sampleWeight:Tensor;
    bins=10;sumTolerance=1e-5):WeightedReliabilityReport =
  checkTol(sumTolerance)
  let (x,y)=matrix(prob,truth,classOrder); let c=classOrder.len
  let w=checkedSampleWeights(sampleWeight,y.numel)
  result=initReliability(bins,w.total)
  for i in 0..<y.numel:
    var peak= -1.0; var best=0; var sum=0.0
    for j in 0..<c:
      let v=checkProb(float64(x.basePtr[i*c+j]))
      sum+=v
      if v>peak: peak=v; best=j
    require(abs(sum-1)<=sumTolerance,"probability row must sum to one")
    result.addBin(peak,best==int(y.basePtr[i]),w.values[i])
  result.finish()

type WeightedClassRankingEntry* = object
  id*:int
  support*:float64
  scores*:RankingScores
type WeightedMulticlassRankingReport* = object
  classes*:seq[WeightedClassRankingEntry]
  macroAverage*,weightedAverage*:RankingAggregate
  microAverage*:RankingScores

proc weightedMulticlassRanking*(scores,truth:Tensor;classOrder:openArray[int];sampleWeight:Tensor;
    includeMicro=true;maxRankingEntries=10_000_000):WeightedMulticlassRankingReport =
  let (x,y)=matrix(scores,truth,classOrder); let c=classOrder.len; let n=y.numel
  require(maxRankingEntries>=1 and n<=maxRankingEntries and
    (not includeMicro or n<=maxRankingEntries div c),"weighted ranking scratch exceeds entry budget")
  let w=checkedSampleWeights(sampleWeight,n)
  var counts=newSeq[float64](c)
  for i in 0..<n: counts[int(y.basePtr[i])]+=w.values[i]
  var rows=newSeqOfCap[WeightedRankItem](n)
  var rocMass=0.0; var apMass=0.0
  for k,id in classOrder:
    rows.setLen(0)
    for i in 0..<n:
      let v=checkValue(float64(x.basePtr[i*c+k]))
      if w.values[i]>0: rows.add((v,int(y.basePtr[i])==k,w.values[i]))
    let s=rankBoth(rows)
    result.classes.add(WeightedClassRankingEntry(id:id,support:counts[k],scores:s))
    if s.rocDefined:
      inc result.macroAverage.rocClasses; inc result.weightedAverage.rocClasses
      result.macroAverage.scores.rocAuc+=s.rocAuc
      result.weightedAverage.scores.rocAuc+=counts[k]*s.rocAuc
      rocMass+=counts[k]
    if s.apDefined:
      inc result.macroAverage.apClasses; inc result.weightedAverage.apClasses
      result.macroAverage.scores.averagePrecision+=s.averagePrecision
      result.weightedAverage.scores.averagePrecision+=counts[k]*s.averagePrecision
      apMass+=counts[k]
  if rocMass>0:
    result.macroAverage.scores.rocDefined=true; result.weightedAverage.scores.rocDefined=true
    result.macroAverage.scores.rocAuc/=float64(result.macroAverage.rocClasses)
    result.weightedAverage.scores.rocAuc/=rocMass
  if apMass>0:
    result.macroAverage.scores.apDefined=true; result.weightedAverage.scores.apDefined=true
    result.macroAverage.scores.averagePrecision/=float64(result.macroAverage.apClasses)
    result.weightedAverage.scores.averagePrecision/=apMass
  if includeMicro:
    rows=newSeqOfCap[WeightedRankItem](n*c)
    for i in 0..<n:
      if w.values[i]>0:
        for k in 0..<c: rows.add((float64(x.basePtr[i*c+k]),int(y.basePtr[i])==k,w.values[i]))
    result.microAverage=rankBoth(rows)
