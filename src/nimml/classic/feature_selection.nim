## Train-only feature selection, original column order and stable top-k ties.
## Scores are FP64 variance, squared Pearson r, or one-way ANOVA eta squared.
import std/[math,algorithm,tables]
import ../core/[alloc,tensor]
import ../data/class_labels
import ../parallel/pool
import ./[clustering,persist_codec]

type
  FeatureSelectionKind* = enum fsVariance,fsRegression,fsClassification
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

proc validateSelector(m:FeatureSelector) =
  codecCheck(m.width>0 and m.statistics.len==m.width and m.indices.len>0 and
             m.indices.len<=m.width,"invalid selector size")
  var prev= -1
  for i in m.indices:
    codecCheck(i>prev and i<m.width,"invalid selector indices")
    prev=i
  for s in m.statistics:
    codecCheck(finiteNumber(s) and s>=0 and (m.kind==fsVariance or s<=1),"invalid selector statistic")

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
