## Train-only feature selection, original column order and stable top-k ties.
## Scores are FP64 variance, squared Pearson r, one-way ANOVA eta squared,
## or empirical mutual information (nats).
import std/[math,algorithm,tables]
import ../core/[alloc,tensor]
import ../data/class_labels
import ../parallel/pool
import ./[clustering,persist_codec,regularized_regression,regularized_logistic]

type
  FeatureSelectionKind* = enum fsVariance,fsRegression,fsClassification,
    fsMIClassification,fsMIRegression,fsMRMRClassification,fsMRMRRegression,fsElasticNetRegression,fsElasticNetClassification
  MutualInformationTarget* = enum miClassification,miRegression
  MutualInformationBinning* = enum miQuantile,miUniform,miDiscrete
  FeatureSelector* = object
    kind:FeatureSelectionKind
    width:int
    indices:seq[int]
    statistics:seq[float64]

proc selectedFeatures*(m:FeatureSelector):seq[int] = m.indices
proc featureScores*(m:FeatureSelector):seq[float64] = m.statistics
proc selectorKind*(m:FeatureSelector):FeatureSelectionKind = m.kind
proc selectorWidth*(m:FeatureSelector):int = m.width

proc targetVector(y:Tensor;n:int):Tensor =
  if y==nil or y.shape.len notin [1,2] or y.shape[0]!=n or
      (y.shape.len==2 and y.shape[1]!=1):
    raise newException(ValueError,"feature selection requires scalar targets")
  result=y.contiguous
  for i in 0..<n:
    if not finiteNumber(float64(result.basePtr[i])): raise newException(ValueError,"nonfinite target")

proc columnMoments(p:ptr UncheckedArray[Scalar];n,d,f:int):tuple[mean,m2:float64] =
  # Center relative to the first value, preserving large-offset differences.
  let anchor=float64(p[f])
  for i in 0..<n:
    let v=float64(p[i*d+f])-anchor
    let delta=v-result.mean
    result.mean+=delta/float64(i+1)
    result.m2+=delta*(v-result.mean)

proc varianceFeatureScores*(x:Tensor):seq[float64] =
  let t=finiteMatrix(x); let n=t.shape[0]; let d=t.shape[1]; let p=t.basePtr
  result=newSeq[float64](d)
  let po=cast[ptr UncheckedArray[float64]](addr result[0])
  parallelForWork(d,float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for f in lo..<hi: po[f]=max(0.0,columnMoments(p,n,d,f).m2/float64(n)))

proc regressionFeatureScores*(x,y:Tensor):seq[float64] =
  ## Squared Pearson correlation, same ranking as univariate linear F-test
  ## when degrees of freedom are equal. Constant columns/target score zero.
  let t=finiteMatrix(x); let n=t.shape[0]; let d=t.shape[1]; let p=t.basePtr
  let target=targetVector(y,n); let q=target.basePtr
  let ym=columnMoments(q,n,1,0); let ya=float64(q[0])
  result=newSeq[float64](d)
  if ym.m2<=0: return
  let po=cast[ptr UncheckedArray[float64]](addr result[0])
  parallelForWork(d,float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for f in lo..<hi:
      let xm=columnMoments(p,n,d,f)
      if xm.m2<=0: continue
      let xa=float64(p[f])
      var cov=0.0
      for i in 0..<n:
        cov+=(float64(p[i*d+f])-xa-xm.mean)*(float64(q[i])-ya-ym.mean)
      let r=cov/sqrt(xm.m2)/sqrt(ym.m2)
      po[f]=clamp(r*r,0.0,1.0))

proc classificationFeatureScores*(x,y:Tensor):seq[float64] =
  ## One-way ANOVA eta² = between-class SS / total SS.
  ## Arbitrary exact integer class IDs; same ranking as ANOVA F-statistic.
  let t=finiteMatrix(x); let n=t.shape[0]; let d=t.shape[1]; let p=t.basePtr
  let target=targetVector(y,n)
  let labels=classIds(target)
  var mapping=initTable[int,int]()
  var ids=newSeq[int](n); var counts:seq[int]
  for i,c in labels:
    if not mapping.hasKey(c):
      mapping[c]=counts.len; counts.add(0)
    ids[i]=mapping[c]; inc counts[ids[i]]
  let classes=counts.len
  result=newSeq[float64](d)
  if classes<2: return
  let pi=cast[ptr UncheckedArray[int]](addr ids[0])
  let pc=cast[ptr UncheckedArray[int]](addr counts[0])
  let po=cast[ptr UncheckedArray[float64]](addr result[0])
  parallelForWork(d,float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    var sums=newSeq[float64](classes)
    for f in lo..<hi:
      let moments=columnMoments(p,n,d,f)
      if moments.m2<=0: continue
      let anchor=float64(p[f])
      for j in 0..<classes: sums[j]=0
      for i in 0..<n: sums[pi[i]]+=float64(p[i*d+f])-anchor
      var between=0.0
      for j in 0..<classes:
        let delta=sums[j]/float64(pc[j])-moments.mean
        between+=float64(pc[j])*delta*delta
      po[f]=clamp(between/moments.m2,0.0,1.0))

proc fitVarianceSelector*(x:Tensor;threshold=0.0):FeatureSelector =
  if not finiteNumber(threshold) or threshold<0: raise newException(ValueError,"invalid variance threshold")
  let scores=varianceFeatureScores(x)
  result=FeatureSelector(kind:fsVariance,width:scores.len,statistics:scores)
  for i,v in scores:
    if v>threshold: result.indices.add(i)
  if result.indices.len==0: raise newException(ValueError,"no features above variance threshold")

proc fromScores(scores:seq[float64];k:int;kind:FeatureSelectionKind):FeatureSelector =
  if k<1 or k>scores.len: raise newException(ValueError,"invalid feature count")
  var ranked=newSeq[int](scores.len)
  for i in 0..<ranked.len: ranked[i]=i
  ranked.sort(proc(a,b:int):int =
    result=cmp(scores[b],scores[a])
    if result==0: result=cmp(a,b))
  ranked.setLen(k); ranked.sort()
  FeatureSelector(kind:kind,width:scores.len,indices:ranked,statistics:scores)

proc fitRegressionSelector*(x,y:Tensor;k:int):FeatureSelector =
  fromScores(regressionFeatureScores(x,y),k,fsRegression)
proc fitClassificationSelector*(x,y:Tensor;k:int):FeatureSelector =
  fromScores(classificationFeatureScores(x,y),k,fsClassification)

proc selectFeatures*(m:FeatureSelector;x:Tensor):Tensor =
  let t=finiteMatrix(x,true)
  if m.width<=0 or t.shape[1]!=m.width or m.indices.len==0:
    raise newException(ValueError,"invalid feature selector or query")
  let n=t.shape[0]; let d=m.width; let k=m.indices.len
  result=empty([n,k])
  if n==0: return
  let p=t.basePtr; let po=result.basePtr
  let pi=cast[ptr UncheckedArray[int]](unsafeAddr m.indices[0])
  parallelForWork(n,float64(n)*float64(k),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for j in 0..<k: po[i*k+j]=p[i*d+pi[j]])

const
  DefaultSelectionWork* = 500_000_000
  DefaultSelectionBytes* = 128*1024*1024
  DefaultMIClasses* = 4096
  MaxMIBins* = 256
  MITieTolerance = 1e-12

type
  BinnedFeatures = object
    n,d:int
    codes:seq[uint16] # feature-major; one disjoint column per worker
    levels:seq[int]
    target:seq[uint16]
    targetLevels:int
  BinItem = tuple[value:float32,row:int]

proc checkMIBudget(work,bytes:float64;maxWork,maxBytes:int) =
  if maxWork<0 or maxBytes<0 or work>float64(maxWork) or bytes>float64(maxBytes):
    raise newException(ValueError,"mutual information work or scratch budget exceeded")

proc binColumn(p:ptr UncheckedArray[Scalar];n,d,f,bins:int;
               mode:MutualInformationBinning;outp:ptr UncheckedArray[uint16];offset:int;
               items:var seq[BinItem]):int =
  ## Returns zero for too many exact discrete values, never raises on a worker.
  if mode==miUniform:
    var lo=float64(p[f]); var hi=lo
    for i in 1..<n:
      let v=float64(p[i*d+f])
      lo=min(lo,v); hi=max(hi,v)
    if lo==hi:
      for i in 0..<n: outp[offset+i]=0
      return 1
    for i in 0..<n:
      let v=(float64(p[i*d+f])-lo)/(hi-lo)
      outp[offset+i]=uint16(min(bins-1,int(v*float64(bins))))
    return bins
  # The sort is solely on training data. Equal values are never split.
  items.setLen(n)
  for i in 0..<n: items[i]=(p[i*d+f],i)
  items.sort(proc(a,b:BinItem):int =
    result=cmp(a.value,b.value)
    if result==0: result=cmp(a.row,b.row))
  var start=0; var distinctCount=0
  while start<n:
    var stop=start+1
    while stop<n and items[stop].value==items[start].value: inc stop
    if mode==miDiscrete and distinctCount>=bins: return 0
    let level=if mode==miDiscrete: distinctCount
              else: min(bins-1,int(float64(bins)*(float64(start)+float64(stop))/(2.0*float64(n))))
    for j in start..<stop: outp[offset+items[j].row]=uint16(level)
    inc distinctCount
    start=stop
  if distinctCount==1:
    for i in 0..<n: outp[offset+i]=0
    return 1
  if mode==miDiscrete: distinctCount else: bins

proc classCodes(y:Tensor;n,maxClasses:int):tuple[codes:seq[uint16],levels:int] =
  let labels=classIds(y)
  var mapping=initTable[int,int]()
  var keys:seq[int]
  for c in labels:
    if not mapping.hasKey(c):
      if keys.len==maxClasses: raise newException(ValueError,"mutual information class limit exceeded")
      mapping[c]=0; keys.add(c)
  keys.sort()
  for i,c in keys: mapping[c]=i
  result.codes=newSeq[uint16](n)
  for i,c in labels: result.codes[i]=uint16(mapping[c])
  result.levels=keys.len

proc prepareMI(x,y:Tensor;k,bins:int;targetKind:MutualInformationTarget;
               mode:MutualInformationBinning;mrmr:bool;maxClasses,maxWork,maxBytes:int):BinnedFeatures =
  if x==nil or x.shape.len!=2 or x.shape[0]<=0 or x.shape[1]<=0 or
     bins<2 or bins>MaxMIBins or maxClasses<1 or maxClasses>65536:
    raise newException(ValueError,"invalid mutual information input or bin/class limit")
  let n=x.shape[0]; let d=x.shape[1]
  if k<1 or k>d: raise newException(ValueError,"invalid feature count")
  let workers=min(d,parallelCapacity())
  let fn=float64(n); let fd=float64(d); let fb=float64(bins)
  # Conservative estimated live bytes: potential contiguous feature copy,
  # feature codes, target/category buffers, scores and per-worker sort/histogram.
  let baseBytes=fn*fd*6.0+fn*96.0+fd*64.0
  let sortWork=if mode==miUniform: fn else: fn*(1.0+ceil(log2(fn)))
  let targetWork=if targetKind==miClassification: fn*(1.0+ceil(log2(fn))) else: sortWork
  let binWork=fd*sortWork+targetWork
  checkMIBudget(binWork,baseBytes,maxWork,maxBytes)
  let t=finiteMatrix(x)
  let target=targetVector(y,n)
  result.n=n; result.d=d
  if targetKind==miClassification:
    let classes=classCodes(target,n,maxClasses)
    result.target=classes.codes; result.targetLevels=classes.levels
  else:
    result.target=newSeq[uint16](n)
    var scratch:seq[BinItem]
    let pt=cast[ptr UncheckedArray[uint16]](addr result.target[0])
    result.targetLevels=binColumn(target.basePtr,n,1,0,bins,mode,pt,0,scratch)
    if result.targetLevels==0: raise newException(ValueError,"too many discrete target values")
  let tc=float64(result.targetLevels)
  let pairWork=fn+fb*fb
  let redundancyWork=if mrmr: float64(k-1)*fd*pairWork else: 0.0
  let bytes=baseBytes+float64(workers)*(fn*48.0+16.0*(fb*max(fb,tc)+fb+max(fb,tc)))
  checkMIBudget(binWork+fd*(fn+fb*tc)+redundancyWork,bytes,maxWork,maxBytes)
  # The checked byte budget guarantees n*d fits an int on this host.
  result.codes=newSeq[uint16](n*d)
  result.levels=newSeq[int](d)
  let p=t.basePtr
  let pc=cast[ptr UncheckedArray[uint16]](addr result.codes[0])
  let pl=cast[ptr UncheckedArray[int]](addr result.levels[0])
  parallelForWork(d,fd*sortWork,proc(lo,hi:int) {.gcsafe.} =
    var scratch:seq[BinItem]
    for f in lo..<hi: pl[f]=binColumn(p,n,d,f,bins,mode,pc,f*n,scratch))
  for levels in result.levels:
    if levels==0: raise newException(ValueError,"too many discrete feature values")

proc mutualInfo(a,b:ptr UncheckedArray[uint16];ia,ib,n,na,nb:int;
                joint,ma,mb:var seq[int]):float64 =
  if na<=1 or nb<=1: return 0.0
  joint.setLen(na*nb); ma.setLen(na); mb.setLen(nb)
  for v in joint.mitems: v=0
  for v in ma.mitems: v=0
  for v in mb.mitems: v=0
  for i in 0..<n:
    let x=int(a[ia+i]); let y=int(b[ib+i])
    inc joint[x*nb+y]; inc ma[x]; inc mb[y]
  let fn=float64(n)
  for x in 0..<na:
    for y in 0..<nb:
      let c=joint[x*nb+y]
      if c>0:
        result+=(float64(c)/fn)*ln((float64(c)*fn)/(float64(ma[x])*float64(mb[y])))
  # Roundoff may make a truly independent table slightly negative.
  result=max(0.0,result)

proc relevance(data:BinnedFeatures):seq[float64] =
  let n=data.n; let d=data.d; let nt=data.targetLevels
  let p=cast[ptr UncheckedArray[uint16]](unsafeAddr data.codes[0])
  let pt=cast[ptr UncheckedArray[uint16]](unsafeAddr data.target[0])
  let pl=cast[ptr UncheckedArray[int]](unsafeAddr data.levels[0])
  result=newSeq[float64](d)
  let po=cast[ptr UncheckedArray[float64]](addr result[0])
  parallelForWork(d,float64(d)*(float64(n)+float64(MaxMIBins)*float64(nt)),proc(lo,hi:int) {.gcsafe.} =
    var joint,ma,mb:seq[int]
    for f in lo..<hi: po[f]=mutualInfo(p,pt,f*n,0,n,pl[f],nt,joint,ma,mb))

proc fromMIScores(scores:seq[float64];k:int;kind:FeatureSelectionKind):FeatureSelector =
  # Rank exact scores first, then resolve numerically tied groups against
  # their highest score. Never use a nontransitive epsilon sort comparator.
  var order=newSeq[int](scores.len)
  for i in 0..<order.len: order[i]=i
  order.sort(proc(a,b:int):int = cmp(scores[b],scores[a]))
  result=FeatureSelector(kind:kind,width:scores.len,statistics:scores)
  var start=0
  while result.indices.len<k:
    var stop=start+1
    while stop<order.len and scores[order[start]]-scores[order[stop]]<=MITieTolerance: inc stop
    var group=order[start..<stop]
    group.sort()
    for i in 0..<min(group.len,k-result.indices.len): result.indices.add(group[i])
    start=stop
  result.indices.sort()

proc mutualInformationFeatureScores*(x,y:Tensor;target=miClassification;bins=16;
                                    binning=miQuantile;maxClasses=DefaultMIClasses;
                                    maxWork=DefaultSelectionWork;maxBytes=DefaultSelectionBytes):seq[float64] =
  ## Empirical discrete MI in nats after optional binning, not a continuous
  ## k-nearest-neighbor estimator. Classification labels are not binned.
  relevance(prepareMI(x,y,1,bins,target,binning,false,maxClasses,maxWork,maxBytes))

proc fitMutualInformationSelector*(x,y:Tensor;k:int;target=miClassification;bins=16;
                                   binning=miQuantile;maxClasses=DefaultMIClasses;
                                   maxWork=DefaultSelectionWork;maxBytes=DefaultSelectionBytes):FeatureSelector =
  let data=prepareMI(x,y,k,bins,target,binning,false,maxClasses,maxWork,maxBytes)
  let kind=if target==miClassification: fsMIClassification else: fsMIRegression
  fromMIScores(relevance(data),k,kind)

proc fitMrmrSelector*(x,y:Tensor;k:int;target=miClassification;bins=16;
                      binning=miQuantile;redundancyWeight=1.0;maxClasses=DefaultMIClasses;
                      maxWork=DefaultSelectionWork;maxBytes=DefaultSelectionBytes):FeatureSelector =
  ## Greedy maximum relevance minus weighted mean redundancy (MID).
  ## Store relevance (not step-dependent scores) and ascending feature IDs.
  if not finiteNumber(redundancyWeight) or redundancyWeight<0:
    raise newException(ValueError,"invalid mRMR redundancy weight")
  let data=prepareMI(x,y,k,bins,target,binning,redundancyWeight!=0,maxClasses,maxWork,maxBytes)
  let n=data.n; let d=data.d; let scores=relevance(data)
  let kind=if target==miClassification: fsMRMRClassification else: fsMRMRRegression
  if redundancyWeight==0: return fromMIScores(scores,k,kind)
  result=FeatureSelector(kind:kind,width:d,statistics:scores)
  var picked=newSeq[bool](d); var redundant=newSeq[float64](d)
  let pp=cast[ptr UncheckedArray[bool]](addr picked[0])
  let ps=cast[ptr UncheckedArray[float64]](addr redundant[0])
  let pc=cast[ptr UncheckedArray[uint16]](unsafeAddr data.codes[0])
  let pl=cast[ptr UncheckedArray[int]](unsafeAddr data.levels[0])
  var candidateScores=newSeq[float64](d)
  for step in 0..<k:
    var best= -1; var bestScore= -Inf
    for f in 0..<d:
      if picked[f]: continue
      var score=scores[f]
      if step>0:
        let mean=redundant[f]/float64(step)
        # Equivalent rescaling avoids overflow for very large finite weights.
        if redundancyWeight>1: score=score/redundancyWeight-mean
        else: score-=redundancyWeight*mean
      candidateScores[f]=score
      bestScore=max(bestScore,score)
    for f in 0..<d:
      if not picked[f] and bestScore-candidateScores[f]<=MITieTolerance:
        best=f; break
    picked[best]=true
    result.indices.add(best)
    if step==k-1: break
    let selected=best
    parallelForWork(d,float64(d)*(float64(n)+float64(bins*bins)),proc(lo,hi:int) {.gcsafe.} =
      var joint,ma,mb:seq[int]
      for f in lo..<hi:
        if not pp[f]:
          ps[f]+=mutualInfo(pc,pc,f*n,selected*n,n,pl[f],pl[selected],joint,ma,mb))
  result.indices.sort()

proc fitElasticNetSelectorCore(x,y:Tensor;sampleWeight:Tensor;alpha=0.1;l1Ratio=0.5;maxFeatures=0;
                            minAbsCoefficient=0.0;maxSweeps=1000;tolerance=1e-7;
                            maxWork=DefaultRegularizedWork;maxBytes=DefaultRegularizedBytes):FeatureSelector =
  ## Embedded regression selection from fitted absolute coefficient sizes.
  ## maxFeatures=0 keeps all nonzero coefficients; otherwise it is an upper
  ## bound, not a request to pad with zero coefficients.
  if not finiteNumber(l1Ratio) or l1Ratio<=0 or l1Ratio>1 or maxFeatures<0 or
     not finiteNumber(minAbsCoefficient) or minAbsCoefficient<0:
    raise newException(ValueError,"invalid Elastic Net selector parameters")
  if x==nil or x.shape.len!=2 or maxFeatures>x.shape[1]:
    raise newException(ValueError,"invalid Elastic Net selector width")
  let m=if sampleWeight==nil: fitElasticNet(x,y,alpha,l1Ratio,true,maxSweeps,tolerance,maxWork,maxBytes)
        else: fitElasticNet(x,y,sampleWeight,alpha,l1Ratio,true,maxSweeps,tolerance,maxWork,maxBytes)
  if not m.regularizedConverged: raise newException(ValueError,"Elastic Net selector did not converge")
  var scores=m.regularizedCoefficients
  for v in scores.mitems: v=abs(v)
  var indices=m.regularizedSelectedFeatures(minAbsCoefficient)
  if indices.len==0: raise newException(ValueError,"Elastic Net selected no features")
  if maxFeatures>0 and indices.len>maxFeatures:
    indices.sort(proc(a,b:int):int =
      result=cmp(scores[b],scores[a])
      if result==0: result=cmp(a,b))
    indices.setLen(maxFeatures)
    indices.sort()
  FeatureSelector(kind:fsElasticNetRegression,width:scores.len,indices:indices,statistics:scores)

proc fitElasticNetSelector*(x,y:Tensor;alpha=0.1;l1Ratio=0.5;maxFeatures=0;
                            minAbsCoefficient=0.0;maxSweeps=1000;tolerance=1e-7;
                            maxWork=DefaultRegularizedWork;maxBytes=DefaultRegularizedBytes):FeatureSelector =
  fitElasticNetSelectorCore(x,y,nil,alpha,l1Ratio,maxFeatures,minAbsCoefficient,maxSweeps,tolerance,maxWork,maxBytes)

proc fitElasticNetSelector*(x,y:Tensor;sampleWeight:Tensor;alpha=0.1;l1Ratio=0.5;maxFeatures=0;
                            minAbsCoefficient=0.0;maxSweeps=1000;tolerance=1e-7;
                            maxWork=DefaultRegularizedWork;maxBytes=DefaultRegularizedBytes):FeatureSelector =
  fitElasticNetSelectorCore(x,y,sampleWeight,alpha,l1Ratio,maxFeatures,minAbsCoefficient,maxSweeps,tolerance,maxWork,maxBytes)

proc fitLassoSelector*(x,y:Tensor;alpha=0.1;maxFeatures=0;minAbsCoefficient=0.0;
                       maxSweeps=1000;tolerance=1e-7;maxWork=DefaultRegularizedWork;
                       maxBytes=DefaultRegularizedBytes):FeatureSelector =
  fitElasticNetSelector(x,y,alpha,1.0,maxFeatures,minAbsCoefficient,maxSweeps,tolerance,maxWork,maxBytes)


proc fitLassoSelector*(x,y:Tensor;sampleWeight:Tensor;alpha=0.1;maxFeatures=0;minAbsCoefficient=0.0;
                       maxSweeps=1000;tolerance=1e-7;maxWork=DefaultRegularizedWork;
                       maxBytes=DefaultRegularizedBytes):FeatureSelector =
  fitElasticNetSelector(x,y,sampleWeight,alpha,1.0,maxFeatures,minAbsCoefficient,maxSweeps,tolerance,maxWork,maxBytes)

proc fitRegularizedLogisticSelectorCore(x,y:Tensor;sampleWeight:Tensor;alpha=0.1;l1Ratio=0.5;maxFeatures=0;
                                       minAbsCoefficient=0.0;maxIterations=2000;tolerance=1e-7;
                                       maxWork=DefaultLogisticWork;maxBytes=DefaultLogisticBytes):FeatureSelector =
  ## Embedded classification selection by max absolute coefficient over heads.
  if not finiteNumber(l1Ratio) or l1Ratio<=0 or l1Ratio>1 or maxFeatures<0 or
     not finiteNumber(minAbsCoefficient) or minAbsCoefficient<0 or x==nil or
     x.shape.len!=2 or maxFeatures>x.shape[1]:
    raise newException(ValueError,"invalid regularized logistic selector parameters")
  let m=if sampleWeight==nil: fitRegularizedLogistic(x,y,alpha,l1Ratio,true,maxIterations,tolerance,maxWork,maxBytes)
        else: fitRegularizedLogistic(x,y,sampleWeight,alpha,l1Ratio,true,maxIterations,tolerance,maxWork,maxBytes)
  if not m.regularizedLogisticConverged: raise newException(ValueError,"logistic selector did not converge")
  let scores=m.regularizedLogisticFeatureScores
  var indices=m.regularizedLogisticSelectedFeatures(minAbsCoefficient)
  if indices.len==0: raise newException(ValueError,"regularized logistic selected no features")
  if maxFeatures>0 and indices.len>maxFeatures:
    indices.sort(proc(a,b:int):int =
      result=cmp(scores[b],scores[a])
      if result==0: result=cmp(a,b))
    indices.setLen(maxFeatures)
    indices.sort()
  FeatureSelector(kind:fsElasticNetClassification,width:scores.len,indices:indices,statistics:scores)

proc fitRegularizedLogisticSelector*(x,y:Tensor;alpha=0.1;l1Ratio=0.5;maxFeatures=0;
                                       minAbsCoefficient=0.0;maxIterations=2000;tolerance=1e-7;
                                       maxWork=DefaultLogisticWork;maxBytes=DefaultLogisticBytes):FeatureSelector =
  fitRegularizedLogisticSelectorCore(x,y,nil,alpha,l1Ratio,maxFeatures,minAbsCoefficient,maxIterations,tolerance,maxWork,maxBytes)

proc fitRegularizedLogisticSelector*(x,y:Tensor;sampleWeight:Tensor;alpha=0.1;l1Ratio=0.5;maxFeatures=0;
                                       minAbsCoefficient=0.0;maxIterations=2000;tolerance=1e-7;
                                       maxWork=DefaultLogisticWork;maxBytes=DefaultLogisticBytes):FeatureSelector =
  fitRegularizedLogisticSelectorCore(x,y,sampleWeight,alpha,l1Ratio,maxFeatures,minAbsCoefficient,maxIterations,tolerance,maxWork,maxBytes)

proc validateSelector(m:FeatureSelector) =
  codecCheck(m.width>0 and m.statistics.len==m.width and m.indices.len>0 and
             m.indices.len<=m.width,"invalid selector size")
  var prev= -1
  for i in m.indices:
    codecCheck(i>prev and i<m.width,"invalid selector indices")
    if m.kind in {fsElasticNetRegression,fsElasticNetClassification}: codecCheck(m.statistics[i]>0,"zero coefficient selected")
    prev=i
  for s in m.statistics:
    codecCheck(finiteNumber(s) and s>=0 and (m.kind notin {fsRegression,fsClassification} or s<=1),"invalid selector statistic")
    if m.kind in {fsMIClassification,fsMIRegression,fsMRMRClassification,fsMRMRRegression}:
      codecCheck(s<=ln(float64(MaxMIBins))+1e-10,"mutual information score exceeds bin entropy")

proc encodeClassicPayload*(w:var ClassicWriter;m:FeatureSelector) =
  validateSelector(m)
  w.putU32(uint32(ord(m.kind))); w.putInt(m.width); w.putCount(m.indices.len)
  for i in m.indices: w.putInt(i)
  w.putSeq64(m.statistics)

proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[FeatureSelector]):FeatureSelector =
  let kind=r.getU32()
  codecCheck(kind<=uint32(ord(high(FeatureSelectionKind))),"invalid selector kind")
  result.kind=FeatureSelectionKind(kind); result.width=r.getInt()
  result.indices=newSeq[int](r.getCount(8))
  for i in result.indices.mitems: i=r.getInt()
  result.statistics=r.getSeq64()
  validateSelector(result)
