## Mergeable FP64 sufficient statistics: standardization and Naive Bayes.
## State never retains the observations. Partial fit and merge publish a
## fresh, validated value, leaving previous snapshots unchanged on failure.
import std/[math,algorithm,sets]
import ../core/[alloc,tensor]
import ../data/[class_labels,sample_weights]
import ../ops/sparse
import ../parallel/pool
import ./persist_codec

const
  DefaultStatisticsWork* = 500_000_000
  DefaultStatisticsBytes* = 128*1024*1024
  MaxStatisticsParameters* = 1_000_000
  MaxStatisticsClasses* = 4096
  MaxStatisticsCount = min(int64(high(int)),9_007_199_254_740_991'i64)
  MaxF32 = 3.4028234663852886e38
  Log2Pi = 1.83787706640934548356

type
  Moments = object
    width:int
    counts:seq[int]
    anchors,offsets,m2:seq[float64]
  IncrementalStandardizer* = object
    stats:Moments
    minScale:float64
  IncrementalGaussianNB* = object
    stats:Moments
    classList:seq[int]
    smoothing:float64
  IncrementalMultinomialNB* = object
    width:int
    classList,counts:seq[int]
    sums:seq[float64]
    alpha:float64
  WeightedMoments = object
    width:int
    counts:seq[int]
    masses,anchors,offsets,m2:seq[float64]
  WeightedIncrementalStandardizer* = object
    stats:WeightedMoments
    minScale:float64
  WeightedIncrementalGaussianNB* = object
    stats:WeightedMoments
    classList:seq[int]
    smoothing:float64
  WeightedIncrementalMultinomialNB* = object
    width:int
    classList,counts:seq[int]
    masses,sums:seq[float64]
    alpha:float64

proc require(ok:bool;message:string) =
  if not ok: raise newException(ValueError,message)
proc budget(work,bytes:float64;maxWork,maxBytes:int) =
  require(maxWork>=0 and maxBytes>=0 and work<=float64(maxWork) and bytes<=float64(maxBytes),
    "incremental statistics budget exceeded")
proc validSize(width,groups:int) =
  require(width>0 and groups>0 and groups<=MaxStatisticsClasses and
    width<=MaxStatisticsParameters div groups,"incremental statistics parameter limit exceeded")
proc positive(v:float64) =
  require(finiteNumber(v) and v>0,"invalid incremental statistics parameter")
proc totalCount(counts:openArray[int]):int =
  var count=0'i64
  for c in counts:
    require(c>=0 and int64(c)<=MaxStatisticsCount-count,"incremental statistics count limit exceeded")
    count+=int64(c)
  int(count)
proc checkAdd(count,n:int) =
  require(n>=0 and count>=0 and int64(count)<=MaxStatisticsCount-int64(n),
    "incremental statistics count limit exceeded")

proc sortedClasses(classes:openArray[int]):seq[int] =
  require(classes.len>0 and classes.len<=MaxStatisticsClasses,"invalid incremental class count")
  result= @classes
  result.sort()
  checkIds(result)

proc matrixRows(x:Tensor;width:int;allowEmpty=false):int =
  require(x!=nil and x.shape.len==2 and width>0 and x.shape[1]==width and
    (allowEmpty or x.shape[0]>0),"invalid incremental feature matrix")
  x.shape[0]

proc labelShape(y:Tensor;n:int) =
  require(y!=nil and y.shape.len in [1,2] and y.shape[0]==n and
    (y.shape.len==1 or y.shape[1]==1),"invalid incremental labels")
proc labelAt(y:Tensor;i:int):int =
  checkedClassId(float64(if y.shape.len==1: y[i] else: y[i,0]))
proc inferClasses(y:Tensor;n:int):seq[int] =
  labelShape(y,n)
  var seen=initHashSet[int]()
  for i in 0..<n:
    let id=labelAt(y,i)
    if id notin seen:
      require(seen.len<MaxStatisticsClasses,"incremental class count exceeded")
      seen.incl(id)
  for id in seen: result.add(id)
  result.sort()
  checkIds(result)

proc groupRows(y:Tensor;n:int;classes:seq[int]):seq[int] =
  labelShape(y,n)
  result=newSeq[int](n)
  for i in 0..<n:
    let id=labelAt(y,i)
    let k=classes.lowerBound(id)
    require(k<classes.len and classes[k]==id,"unknown incremental class")
    result[i]=k

proc finiteMatrix(x:Tensor;nonnegative=false):Tensor =
  result=x.contiguous
  for i in 0..<result.numel:
    let v=float64(result.basePtr[i])
    require(finiteNumber(v) and (not nonnegative or v>=0),"invalid incremental feature value")

proc newMoments(width,groups:int):Moments =
  validSize(width,groups)
  result.width=width
  result.counts=newSeq[int](groups)
  let p=width*groups
  result.anchors=newSeq[float64](p)
  result.offsets=newSeq[float64](p)
  result.m2=newSeq[float64](p)

proc validateMoments(s:Moments) =
  validSize(s.width,s.counts.len)
  let p=s.width*s.counts.len
  require(s.anchors.len==p and s.offsets.len==p and s.m2.len==p,"invalid incremental moments shape")
  discard totalCount(s.counts)
  for j in 0..<p:
    let c=s.counts[j div s.width]
    require(finiteNumber(s.anchors[j]) and abs(s.anchors[j])<=MaxF32 and
      finiteNumber(s.offsets[j]) and abs(s.offsets[j])<=2*MaxF32 and
      finiteNumber(s.m2[j]) and s.m2[j]>=0 and
      (c!=0 or (s.anchors[j]==0 and s.offsets[j]==0 and s.m2[j]==0)) and
      (c!=1 or (s.offsets[j]==0 and s.m2[j]==0)),"invalid incremental moment value")

proc updateMoments(s:Moments;a:Tensor;groups:seq[int]):Moments =
  let n=a.shape[0]; let d=s.width
  checkAdd(totalCount(s.counts),n)
  result=s
  var order=newSeq[int](n)
  for i in 0..<n:
    let g=if groups.len==0: 0 else: groups[i]
    inc result.counts[g]
    order[i]=result.counts[g]
  let pa=cast[ptr UncheckedArray[float64]](addr result.anchors[0])
  let pm=cast[ptr UncheckedArray[float64]](addr result.offsets[0])
  let pv=cast[ptr UncheckedArray[float64]](addr result.m2[0])
  let ords=cast[ptr UncheckedArray[int]](unsafeAddr order[0])
  let ids=if groups.len==0: nil else: cast[ptr UncheckedArray[int]](unsafeAddr groups[0])
  let x=a.basePtr
  # Each worker owns feature columns across all classes. Each individual
  # Welford accumulator sees exactly the original order of its class rows.
  parallelForWork(d,float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for f in lo..<hi:
      for i in 0..<n:
        let g=if ids==nil: 0 else: ids[i]
        let j=g*d+f
        let v=float64(x[i*d+f])
        let k=ords[i]
        if k==1:
          pa[j]=v; pm[j]=0; pv[j]=0
        else:
          let rel=v-pa[j]
          let delta=rel-pm[j]
          pm[j]+=delta/float64(k)
          pv[j]+=delta*(rel-pm[j]))
  result.validateMoments()

proc combineMoments(a,b:Moments;maxWork,maxBytes:int):Moments =
  require(a.width>0 and a.width==b.width and a.counts.len==b.counts.len,
    "incompatible incremental moments")
  checkAdd(totalCount(a.counts),totalCount(b.counts))
  let d=a.width; let p=a.anchors.len
  budget(8*float64(p),24*float64(p)+8*float64(a.counts.len),maxWork,maxBytes)
  result=a
  for g,c in b.counts: result.counts[g]+=c
  # Chan's merge, expressed relative to the left anchor to avoid loss of
  # precision at large common feature offsets.
  let qa=cast[ptr UncheckedArray[float64]](addr result.anchors[0])
  let qm=cast[ptr UncheckedArray[float64]](addr result.offsets[0])
  let qv=cast[ptr UncheckedArray[float64]](addr result.m2[0])
  let ba=cast[ptr UncheckedArray[float64]](unsafeAddr b.anchors[0])
  let bm=cast[ptr UncheckedArray[float64]](unsafeAddr b.offsets[0])
  let bv=cast[ptr UncheckedArray[float64]](unsafeAddr b.m2[0])
  let ac=cast[ptr UncheckedArray[int]](unsafeAddr a.counts[0])
  let bc=cast[ptr UncheckedArray[int]](unsafeAddr b.counts[0])
  parallelForWork(p,8*float64(p),proc(lo,hi:int) {.gcsafe.} =
    for j in lo..<hi:
      let g=j div d
      let na=ac[g]; let nb=bc[g]
      if nb==0: continue
      if na==0:
        qa[j]=ba[j]; qm[j]=bm[j]; qv[j]=bv[j]
      else:
        let af=float64(na); let bf=float64(nb); let n=af+bf
        let delta=(ba[j]-qa[j])+(bm[j]-qm[j])
        qm[j]+=delta*(bf/n)
        qv[j]+=bv[j]+delta*delta*(af*(bf/n)))
  result.validateMoments()

proc newIncrementalStandardizer*(width:int;minScale=1e-7):IncrementalStandardizer =
  positive(minScale)
  IncrementalStandardizer(stats:newMoments(width,1),minScale:minScale)

proc incrementalWidth*(m:IncrementalStandardizer):int = m.stats.width
proc incrementalSampleCount*(m:IncrementalStandardizer):int = totalCount(m.stats.counts)
proc incrementalMean*(m:IncrementalStandardizer):seq[float64] =
  require(m.incrementalSampleCount>0,"unfitted incremental standardizer")
  result=newSeq[float64](m.stats.width)
  for j in 0..<result.len: result[j]=m.stats.anchors[j]+m.stats.offsets[j]
proc incrementalVariance*(m:IncrementalStandardizer):seq[float64] =
  let n=m.incrementalSampleCount
  require(n>0,"unfitted incremental standardizer")
  result=newSeq[float64](m.stats.width)
  for j in 0..<result.len: result[j]=m.stats.m2[j]/float64(n)
proc incrementalScale*(m:IncrementalStandardizer):seq[float64] =
  result=m.incrementalVariance
  for v in result.mitems:
    let sd=sqrt(v)
    v=if sd<m.minScale: 1.0 else: sd

proc partialFitStandardizer*(m:var IncrementalStandardizer;x:Tensor;
                            maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  let d=m.incrementalWidth; let n=matrixRows(x,d); let nd=float64(n)*float64(d)
  budget(4*nd+4*float64(d),4*nd+8*float64(n)+24*float64(d),maxWork,maxBytes)
  m.stats=updateMoments(m.stats,finiteMatrix(x),@[])

proc mergeStandardizers*(m:var IncrementalStandardizer;other:IncrementalStandardizer;
                         maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  require(m.minScale==other.minScale,"incompatible standardizer scales")
  m.stats=combineMoments(m.stats,other.stats,maxWork,maxBytes)

proc incrementalStandardize*(m:IncrementalStandardizer;x:Tensor;
                             maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):Tensor =
  let d=m.incrementalWidth; let n=matrixRows(x,d,true); let nd=float64(n)*float64(d)
  budget(3*nd+float64(d),8*nd+8*float64(d),maxWork,maxBytes)
  let scale=m.incrementalScale; let a=finiteMatrix(x); let p=a.basePtr
  result=empty([n,d])
  let q=result.basePtr
  let pa=cast[ptr UncheckedArray[float64]](unsafeAddr m.stats.anchors[0])
  let pm=cast[ptr UncheckedArray[float64]](unsafeAddr m.stats.offsets[0])
  let ps=cast[ptr UncheckedArray[float64]](unsafeAddr scale[0])
  parallelForWork(n,nd,proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for j in 0..<d:
        let v=(float64(p[i*d+j])-pa[j]-pm[j])/ps[j]
        q[i*d+j]=if finiteNumber(v) and abs(v)<=MaxF32: Scalar(v) else: Scalar(NaN))
  for i in 0..<result.numel: require(finiteNumber(float64(q[i])),"standardized value outside Float32 range")

proc fitIncrementalStandardizer*(x:Tensor;batchSize=256;minScale=1e-7;
                                maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):IncrementalStandardizer =
  require(x!=nil and x.shape.len==2 and batchSize>0,"invalid incremental standardizer fit")
  let n=matrixRows(x,x.shape[1]); let d=x.shape[1]
  let batches=1+(n-1) div batchSize
  budget(4*float64(n)*float64(d)+4*float64(batches)*float64(d),24*float64(d),maxWork,maxBytes)
  result=newIncrementalStandardizer(d,minScale)
  var start=0
  while start<n:
    let stop=start+min(batchSize,n-start)
    result.partialFitStandardizer(x.slice(0,start,stop),maxWork,maxBytes)
    start=stop

proc newIncrementalGaussianNB*(width:int;classes:openArray[int];smoothing=1e-9):IncrementalGaussianNB =
  positive(smoothing)
  let ids=sortedClasses(classes)
  IncrementalGaussianNB(stats:newMoments(width,ids.len),classList:ids,smoothing:smoothing)

proc incrementalWidth*(m:IncrementalGaussianNB):int = m.stats.width
proc incrementalClasses*(m:IncrementalGaussianNB):seq[int] = m.classList
proc incrementalCounts*(m:IncrementalGaussianNB):seq[int] = m.stats.counts
proc incrementalSampleCount*(m:IncrementalGaussianNB):int = totalCount(m.stats.counts)
proc incrementalGaussianMeans*(m:IncrementalGaussianNB):TensorOf[float64] =
  require(m.incrementalWidth>0,"uninitialized Gaussian NB")
  result=emptyOf[float64]([m.classList.len,m.stats.width])
  for j in 0..<result.numel: result.basePtr[j]=m.stats.anchors[j]+m.stats.offsets[j]
proc incrementalGaussianVariances*(m:IncrementalGaussianNB):TensorOf[float64] =
  ## Population variance without smoothing; unseen classes return zero.
  require(m.incrementalWidth>0,"uninitialized Gaussian NB")
  result=zerosOf[float64]([m.classList.len,m.stats.width])
  for j in 0..<result.numel:
    let n=m.stats.counts[j div m.stats.width]
    if n>0: result.basePtr[j]=m.stats.m2[j]/float64(n)

proc partialFitGaussianNB*(m:var IncrementalGaussianNB;x,y:Tensor;
                          maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  let d=m.incrementalWidth; let n=matrixRows(x,d)
  let nd=float64(n)*float64(d); let cd=float64(d)*float64(m.classList.len)
  budget(4*nd+16*float64(n)+4*cd,4*nd+16*float64(n)+24*cd+8*float64(m.classList.len),maxWork,maxBytes)
  let ids=groupRows(y,n,m.classList)
  m.stats=updateMoments(m.stats,finiteMatrix(x),ids)

proc mergeGaussianNB*(m:var IncrementalGaussianNB;other:IncrementalGaussianNB;
                      maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  require(m.classList==other.classList and m.smoothing==other.smoothing,"incompatible incremental Gaussian NB")
  m.stats=combineMoments(m.stats,other.stats,maxWork,maxBytes)

proc fitIncrementalGaussianNB*(x,y:Tensor;batchSize=256;smoothing=1e-9;
                               maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes;classes:seq[int]= @[]):IncrementalGaussianNB =
  require(x!=nil and x.shape.len==2 and batchSize>0,"invalid incremental Gaussian fit")
  let n=matrixRows(x,x.shape[1]); let d=x.shape[1]
  budget(16*float64(n),0,maxWork,maxBytes)
  let ids=if classes.len==0: inferClasses(y,n) else: sortedClasses(classes)
  validSize(d,ids.len)
  let cd=float64(d)*float64(ids.len); let batches=1+(n-1) div batchSize
  budget(4*float64(n)*float64(d)+32*float64(n)+4*cd*float64(batches),24*cd,maxWork,maxBytes)
  result=newIncrementalGaussianNB(d,ids,smoothing)
  var start=0
  while start<n:
    let stop=start+min(batchSize,n-start)
    result.partialFitGaussianNB(x.slice(0,start,stop),y.slice(0,start,stop),maxWork,maxBytes)
    start=stop

proc newIncrementalMultinomialNB*(width:int;classes:openArray[int];alpha=1.0):IncrementalMultinomialNB =
  positive(alpha)
  let ids=sortedClasses(classes)
  validSize(width,ids.len)
  IncrementalMultinomialNB(width:width,classList:ids,counts:newSeq[int](ids.len),
    sums:newSeq[float64](width*ids.len),alpha:alpha)

proc incrementalWidth*(m:IncrementalMultinomialNB):int = m.width
proc incrementalClasses*(m:IncrementalMultinomialNB):seq[int] = m.classList
proc incrementalCounts*(m:IncrementalMultinomialNB):seq[int] = m.counts
proc incrementalSampleCount*(m:IncrementalMultinomialNB):int = totalCount(m.counts)
proc incrementalFeatureCounts*(m:IncrementalMultinomialNB):TensorOf[float64] =
  require(m.width>0,"uninitialized incremental multinomial NB")
  result=emptyOf[float64]([m.classList.len,m.width])
  for j,v in m.sums: result.basePtr[j]=v

proc validateMultinomial(m:IncrementalMultinomialNB) =
  positive(m.alpha)
  checkIds(m.classList)
  validSize(m.width,m.classList.len)
  require(m.counts.len==m.classList.len and m.sums.len==m.width*m.classList.len,
    "invalid incremental multinomial shape")
  discard totalCount(m.counts)
  for j,s in m.sums:
    let n=m.counts[j div m.width]
    require(finiteNumber(s) and s>=0 and s<=float64(n)*MaxF32,"invalid incremental feature sum")

proc partialFitMultinomialNB*(m:var IncrementalMultinomialNB;x,y:Tensor;
                              maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  let d=m.width; let n=matrixRows(x,d)
  let nd=float64(n)*float64(d); let cd=float64(d)*float64(m.classList.len)
  checkAdd(m.incrementalSampleCount,n)
  budget(3*nd+16*float64(n)+2*cd,4*nd+8*float64(n)+8*cd+8*float64(m.counts.len),maxWork,maxBytes)
  let ids=groupRows(y,n,m.classList); let a=finiteMatrix(x,true)
  var next=m
  for g in ids: inc next.counts[g]
  let p=a.basePtr
  let q=cast[ptr UncheckedArray[float64]](addr next.sums[0])
  let pi=cast[ptr UncheckedArray[int]](unsafeAddr ids[0])
  parallelForWork(d,nd,proc(lo,hi:int) {.gcsafe.} =
    for j in lo..<hi:
      for i in 0..<n: q[pi[i]*d+j]+=float64(p[i*d+j]))
  next.validateMultinomial()
  m=next

proc partialFitMultinomialNB*(m:var IncrementalMultinomialNB;x:CsrMatrix;y:Tensor;
                              maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  require(x!=nil and x.rows>0 and m.width>0 and x.cols==m.width,"invalid incremental CSR input")
  let n=x.rows; let d=m.width; let cd=float64(d)*float64(m.classList.len)
  checkAdd(m.incrementalSampleCount,n)
  budget(3*float64(x.nnz)+16*float64(n)+2*cd,8*float64(n)+8*cd+8*float64(m.counts.len),maxWork,maxBytes)
  let ids=groupRows(y,n,m.classList)
  for i in 0..<x.nnz: require(x.valueAt(i)>=0,"incremental multinomial expects nonnegative features")
  var next=m
  for r,g in ids:
    inc next.counts[g]
    for i in x.rowStart(r)..<x.rowEnd(r): next.sums[g*d+x.columnAt(i)]+=float64(x.valueAt(i))
  next.validateMultinomial()
  m=next

proc mergeMultinomialNB*(m:var IncrementalMultinomialNB;other:IncrementalMultinomialNB;
                         maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  require(m.width>0 and m.width==other.width and m.classList==other.classList and m.alpha==other.alpha,
    "incompatible incremental multinomial NB")
  checkAdd(m.incrementalSampleCount,other.incrementalSampleCount)
  budget(2*float64(m.sums.len),8*float64(m.sums.len)+8*float64(m.counts.len),maxWork,maxBytes)
  var next=m
  for g,n in other.counts: next.counts[g]+=n
  for j,v in other.sums: next.sums[j]+=v
  next.validateMultinomial()
  m=next

proc fitIncrementalMultinomialNB*(x,y:Tensor;batchSize=256;alpha=1.0;
                                  maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes;classes:seq[int]= @[]):IncrementalMultinomialNB =
  require(x!=nil and x.shape.len==2 and batchSize>0,"invalid incremental multinomial fit")
  let n=matrixRows(x,x.shape[1]); let d=x.shape[1]
  budget(16*float64(n),0,maxWork,maxBytes)
  let ids=if classes.len==0: inferClasses(y,n) else: sortedClasses(classes)
  validSize(d,ids.len)
  let cd=float64(d)*float64(ids.len); let batches=1+(n-1) div batchSize
  budget(3*float64(n)*float64(d)+32*float64(n)+2*cd*float64(batches),8*cd,maxWork,maxBytes)
  result=newIncrementalMultinomialNB(d,ids,alpha)
  var start=0
  while start<n:
    let stop=start+min(batchSize,n-start)
    result.partialFitMultinomialNB(x.slice(0,start,stop),y.slice(0,start,stop),maxWork,maxBytes)
    start=stop

proc fitIncrementalMultinomialNB*(x:CsrMatrix;y:Tensor;alpha=1.0;
                                  maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes;classes:seq[int]= @[]):IncrementalMultinomialNB =
  require(x!=nil and x.rows>0 and x.cols>0,"invalid incremental CSR fit")
  budget(16*float64(x.rows),0,maxWork,maxBytes)
  let ids=if classes.len==0: inferClasses(y,x.rows) else: sortedClasses(classes)
  let cd=float64(x.cols)*float64(ids.len)
  budget(3*float64(x.nnz)+32*float64(x.rows)+2*cd,8*cd,maxWork,maxBytes)
  result=newIncrementalMultinomialNB(x.cols,ids,alpha)
  result.partialFitMultinomialNB(x,y,maxWork,maxBytes)

proc logPriors(counts:seq[int]):seq[float64] =
  let n=totalCount(counts)
  require(n>0,"unfitted incremental Naive Bayes")
  result=newSeq[float64](counts.len)
  for i,c in counts: result[i]=if c==0: -Inf else: ln(float64(c)/float64(n))

proc scoreOutput(scores:TensorOf[float64];ids:seq[int];probabilities:bool):Tensor =
  let n=scores.shape[0]; let c=ids.len; let p=scores.basePtr
  result=empty([n,if probabilities: c else: 1])
  let q=result.basePtr
  let labels=cast[ptr UncheckedArray[int]](unsafeAddr ids[0])
  parallelForWork(n,float64(n)*float64(c),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      var best=0; var invalid=false
      for j in 0..<c:
        let v=p[i*c+j]
        if classify(v) in {fcNan,fcInf}: invalid=true
        if v>p[i*c+best]: best=j
      if invalid or not finiteNumber(p[i*c+best]):
        q[i*(if probabilities: c else: 1)]=Scalar(NaN)
        continue
      if probabilities:
        var denom=0.0
        for j in 0..<c: denom+=exp(p[i*c+j]-p[i*c+best])
        for j in 0..<c: q[i*c+j]=Scalar(exp(p[i*c+j]-p[i*c+best])/denom)
      else: q[i]=Scalar(labels[best]))
  # First cell is an explicit error sentinel for each invalid row. Check
  # just that cell first; no uninitialized cells are read on invalid rows.
  for i in 0..<n: require(finiteNumber(float64(q[i*(if probabilities:c else:1)])),"nonfinite incremental NB score")

proc logPriors(masses:seq[float64]):seq[float64] =
  var total=0.0
  for mass in masses: total+=mass
  require(finiteNumber(total) and total>0,"unfitted weighted incremental Naive Bayes")
  result=newSeq[float64](masses.len)
  for i,mass in masses: result[i]=if mass==0: -Inf else: ln(mass)-ln(total)

proc gaussianScores(m:IncrementalGaussianNB|WeightedIncrementalGaussianNB;x:Tensor;maxWork,maxBytes:int):TensorOf[float64] =
  let d=m.stats.width; let n=matrixRows(x,d,true); let c=m.classList.len
  let nd=float64(n)*float64(d); let nc=float64(n)*float64(c); let cd=float64(c)*float64(d)
  budget(3*nd+6*nc*float64(d)+4*cd+4*nc,4*nd+12*nc+16*cd+8*float64(c),maxWork,maxBytes)
  let priors=when m is WeightedIncrementalGaussianNB: logPriors(m.stats.masses)
             else: logPriors(m.stats.counts)
  let a=finiteMatrix(x); let p=a.basePtr
  let sigma=emptyOf[float64]([c,d]); let logNorm=emptyOf[float64]([c,d])
  let ps=sigma.basePtr; let pl=logNorm.basePtr
  for g,count in m.stats.counts:
    let mass=when m is WeightedIncrementalGaussianNB: m.stats.masses[g]
             else: float64(count)
    for f in 0..<d:
      let j=g*d+f
      let v=if mass==0: m.smoothing else: m.stats.m2[j]/mass+m.smoothing
      require(finiteNumber(v) and v>0,"invalid incremental Gaussian variance")
      ps[j]=sqrt(v); pl[j]= -0.5*(Log2Pi+ln(v))
  result=emptyOf[float64]([n,c]); let q=result.basePtr
  let pa=cast[ptr UncheckedArray[float64]](unsafeAddr m.stats.anchors[0])
  let pm=cast[ptr UncheckedArray[float64]](unsafeAddr m.stats.offsets[0])
  let pp=cast[ptr UncheckedArray[float64]](unsafeAddr priors[0])
  parallelForWork(n,nc*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for g in 0..<c:
        var v=pp[g]
        if v!= -Inf:
          for f in 0..<d:
            let j=g*d+f
            let z=(float64(p[i*d+f])-pa[j]-pm[j])/ps[j]
            v+=pl[j]-0.5*z*z
        q[i*c+g]=v)

proc predictIncrementalGaussianNB*(m:IncrementalGaussianNB;x:Tensor;
                                    maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):Tensor =
  scoreOutput(gaussianScores(m,x,maxWork,maxBytes),m.classList,false)
proc predictIncrementalGaussianProba*(m:IncrementalGaussianNB;x:Tensor;
                                       maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):Tensor =
  scoreOutput(gaussianScores(m,x,maxWork,maxBytes),m.classList,true)

proc multinomialLogProb(m:IncrementalMultinomialNB|WeightedIncrementalMultinomialNB):TensorOf[float64] =
  let c=m.classList.len; let d=m.width
  result=emptyOf[float64]([c,d])
  for g in 0..<c:
    var sum=0.0
    for f in 0..<d: sum+=m.sums[g*d+f]
    let scale=max(m.alpha,sum)
    let logDen=ln(scale)+ln(sum/scale+float64(d)*(m.alpha/scale))
    for f in 0..<d:
      let v=m.sums[g*d+f]; let s=max(v,m.alpha)
      result.basePtr[g*d+f]=min(0.0,ln(s)+ln(v/s+m.alpha/s)-logDen)

proc multinomialScores(m:IncrementalMultinomialNB|WeightedIncrementalMultinomialNB;x:Tensor;maxWork,maxBytes:int):TensorOf[float64] =
  let d=m.width; let n=matrixRows(x,d,true); let c=m.classList.len
  let nd=float64(n)*float64(d); let nc=float64(n)*float64(c); let cd=float64(c)*float64(d)
  budget(2*nd+2*nc*float64(d)+4*cd+4*nc,4*nd+12*nc+8*cd+8*float64(c),maxWork,maxBytes)
  let priors=when m is WeightedIncrementalMultinomialNB: logPriors(m.masses)
             else: logPriors(m.counts)
  let lp=multinomialLogProb(m); let a=finiteMatrix(x,true)
  let p=a.basePtr; let pl=lp.basePtr; let pp=cast[ptr UncheckedArray[float64]](unsafeAddr priors[0])
  result=emptyOf[float64]([n,c]); let q=result.basePtr
  parallelForWork(n,nc*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for g in 0..<c:
        var v=pp[g]
        if v!= -Inf:
          for f in 0..<d: v+=float64(p[i*d+f])*pl[g*d+f]
        q[i*c+g]=v)

proc multinomialScores(m:IncrementalMultinomialNB|WeightedIncrementalMultinomialNB;x:CsrMatrix;maxWork,maxBytes:int):TensorOf[float64] =
  require(x!=nil and m.width>0 and x.cols==m.width,"invalid incremental CSR query")
  let d=m.width; let n=x.rows; let c=m.classList.len
  let nc=float64(n)*float64(c); let cd=float64(c)*float64(d)
  budget(2*float64(x.nnz)*float64(c)+4*cd+4*nc,12*nc+8*cd+8*float64(c),maxWork,maxBytes)
  for i in 0..<x.nnz: require(x.valueAt(i)>=0,"incremental multinomial expects nonnegative features")
  let priors=when m is WeightedIncrementalMultinomialNB: logPriors(m.masses)
             else: logPriors(m.counts)
  let lp=multinomialLogProb(m)
  let pl=lp.basePtr; let pp=cast[ptr UncheckedArray[float64]](unsafeAddr priors[0])
  result=emptyOf[float64]([n,c]); let q=result.basePtr
  parallelForWork(n,float64(x.nnz)*float64(c),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for g in 0..<c:
        var v=pp[g]
        if v!= -Inf:
          for j in x.rowStart(i)..<x.rowEnd(i): v+=float64(x.valueAt(j))*pl[g*d+x.columnAt(j)]
        q[i*c+g]=v)

proc predictIncrementalMultinomialNB*(m:IncrementalMultinomialNB;x:Tensor|CsrMatrix;
                                       maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):Tensor =
  scoreOutput(multinomialScores(m,x,maxWork,maxBytes),m.classList,false)
proc predictIncrementalMultinomialProba*(m:IncrementalMultinomialNB;x:Tensor|CsrMatrix;
                                          maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):Tensor =
  scoreOutput(multinomialScores(m,x,maxWork,maxBytes),m.classList,true)

proc putCounts(w:var ClassicWriter;counts:seq[int]) =
  discard totalCount(counts)
  w.putCount(counts.len)
  for n in counts: w.putInt(n)
proc getCounts(r:var ClassicReader):seq[int] =
  let n=r.getCount(8)
  codecCheck(n>0 and n<=MaxStatisticsClasses,"invalid incremental group count")
  result=newSeq[int](n)
  for i in 0..<n: result[i]=r.getInt()
  discard totalCount(result)

proc putMoments(w:var ClassicWriter;s:Moments) =
  s.validateMoments()
  w.putInt(s.width); w.putCounts(s.counts)
  w.putSeq64(s.anchors); w.putSeq64(s.offsets); w.putSeq64(s.m2)
proc getMoments(r:var ClassicReader):Moments =
  result.width=r.getInt(); result.counts=r.getCounts()
  validSize(result.width,result.counts.len)
  result.anchors=r.getSeq64(); result.offsets=r.getSeq64(); result.m2=r.getSeq64()
  result.validateMoments()

proc encodeClassicPayload*(w:var ClassicWriter;m:IncrementalStandardizer) =
  positive(m.minScale)
  codecCheck(m.stats.counts.len==1,"invalid incremental standardizer groups")
  w.putF64(m.minScale); w.putMoments(m.stats)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[IncrementalStandardizer]):IncrementalStandardizer =
  result.minScale=r.getF64(); positive(result.minScale)
  result.stats=r.getMoments()
  codecCheck(result.stats.counts.len==1,"invalid incremental standardizer groups")

proc encodeClassicPayload*(w:var ClassicWriter;m:IncrementalGaussianNB) =
  positive(m.smoothing)
  codecCheck(m.classList.len==m.stats.counts.len,"invalid Gaussian NB vocabulary")
  w.putF64(m.smoothing); w.putIds(m.classList); w.putMoments(m.stats)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[IncrementalGaussianNB]):IncrementalGaussianNB =
  result.smoothing=r.getF64(); positive(result.smoothing)
  result.classList=r.getIds(); result.stats=r.getMoments()
  codecCheck(result.classList.len==result.stats.counts.len,"invalid Gaussian NB vocabulary")

proc encodeClassicPayload*(w:var ClassicWriter;m:IncrementalMultinomialNB) =
  m.validateMultinomial()
  w.putInt(m.width); w.putF64(m.alpha); w.putIds(m.classList)
  w.putCounts(m.counts); w.putSeq64(m.sums)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[IncrementalMultinomialNB]):IncrementalMultinomialNB =
  result.width=r.getInt(); result.alpha=r.getF64(); result.classList=r.getIds()
  result.counts=r.getCounts()
  validSize(result.width,result.classList.len)
  result.sums=r.getSeq64()
  result.validateMultinomial()

# Weighted states have their own wire tags. A positive row contributes one
# observation and a raw FP64 mass; a zero-weight row is still validated.
proc validateMass(counts:seq[int];masses:seq[float64]) =
  require(counts.len==masses.len,"invalid weighted incremental masses shape")
  discard totalCount(counts)
  for g,n in counts:
    let mass=masses[g]
    require(finiteNumber(mass) and mass>=0 and mass<=float64(n)*MaxF32*(1+1e-12) and
      (n==0 or mass>=float64(n)*1.401298464324817e-45*(1-1e-12)) and
      ((mass==0)==(n==0)),"invalid weighted incremental mass")

proc sumMass(masses:seq[float64]):float64 =
  for mass in masses: result+=mass

proc newWeightedMoments(width,groups:int):WeightedMoments =
  validSize(width,groups)
  result.width=width
  result.counts=newSeq[int](groups)
  result.masses=newSeq[float64](groups)
  let p=width*groups
  result.anchors=newSeq[float64](p)
  result.offsets=newSeq[float64](p)
  result.m2=newSeq[float64](p)

proc validateWeightedMoments(s:WeightedMoments) =
  validSize(s.width,s.counts.len)
  validateMass(s.counts,s.masses)
  let p=s.width*s.counts.len
  require(s.anchors.len==p and s.offsets.len==p and s.m2.len==p,"invalid weighted moment shape")
  for j in 0..<p:
    let c=s.counts[j div s.width]
    require(finiteNumber(s.anchors[j]) and abs(s.anchors[j])<=MaxF32 and
      finiteNumber(s.offsets[j]) and abs(s.offsets[j])<=2*MaxF32 and
      finiteNumber(s.m2[j]) and s.m2[j]>=0 and
      s.m2[j]<=s.masses[j div s.width]*(2*MaxF32)*(2*MaxF32)*(1+1e-12) and
      abs(s.anchors[j]+s.offsets[j])<=MaxF32*(1+1e-12) and
      (c!=0 or (s.anchors[j]==0 and s.offsets[j]==0 and s.m2[j]==0)) and
      (c!=1 or (s.offsets[j]==0 and s.m2[j]==0)),"invalid weighted moment value")

proc weightedGroups(y:Tensor;weights:seq[float64];classes:seq[int]):seq[int] =
  labelShape(y,weights.len)
  result=newSeq[int](weights.len)
  for i,w in weights:
    let id=labelAt(y,i)
    if w==0: result[i]= -1; continue
    let k=classes.lowerBound(id)
    require(k<classes.len and classes[k]==id,"unknown positive-mass incremental class")
    result[i]=k

proc weightedClasses(y:Tensor;weights:seq[float64]):seq[int] =
  labelShape(y,weights.len)
  var seen=initHashSet[int]()
  for i,w in weights:
    let id=labelAt(y,i)
    if w>0 and id notin seen:
      require(seen.len<MaxStatisticsClasses,"weighted incremental class count exceeded")
      seen.incl(id)
  for id in seen: result.add(id)
  result.sort()
  checkIds(result)

proc addMass(counts:var seq[int];masses:var seq[float64];g:int;weight:float64) =
  inc counts[g]
  masses[g]+=weight

type WeightedUpdate = object
  group:int
  # The smaller/larger mass ratio is chosen explicitly, avoiding a
  # subtraction of nearly equal means when the new row dominates.
  ratio,cross:float64
  anchorRight:bool

proc updateWeightedMoments(s:WeightedMoments;a:Tensor;weights:seq[float64];
                           groups:seq[int]):WeightedMoments =
  let n=a.shape[0]; let d=s.width
  var active=0
  for w in weights:
    if w>0: inc active
  checkAdd(totalCount(s.counts),active)
  result=s
  var plan=newSeq[WeightedUpdate](n)
  for i,w in weights:
    if w==0: plan[i].group= -1; continue
    let g=if groups.len==0: 0 else: groups[i]
    let old=result.masses[g]
    let total=old+w
    let ratio=min(old,w)/total
    plan[i]=WeightedUpdate(group:g,ratio:ratio,cross:min(old,w)*(max(old,w)/total),anchorRight:w>old)
    addMass(result.counts,result.masses,g,w)
  let pa=cast[ptr UncheckedArray[float64]](addr result.anchors[0])
  let pm=cast[ptr UncheckedArray[float64]](addr result.offsets[0])
  let pv=cast[ptr UncheckedArray[float64]](addr result.m2[0])
  let p=cast[ptr UncheckedArray[WeightedUpdate]](unsafeAddr plan[0])
  let x=a.basePtr
  parallelForWork(d,float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for f in lo..<hi:
      for i in 0..<n:
        let u=p[i]
        if u.group<0: continue
        let j=u.group*d+f
        let v=float64(x[i*d+f])
        let delta=(v-pa[j])-pm[j]
        pv[j]+=delta*delta*u.cross
        if u.anchorRight:
          pa[j]=v
          pm[j]= -delta*u.ratio
        else: pm[j]+=delta*u.ratio)
  result.validateWeightedMoments()

proc combineWeightedMoments(a,b:WeightedMoments;maxWork,maxBytes:int):WeightedMoments =
  require(a.width>0 and a.width==b.width and a.counts.len==b.counts.len,
    "incompatible weighted incremental moments")
  checkAdd(totalCount(a.counts),totalCount(b.counts))
  let d=a.width; let p=a.anchors.len
  budget(12*float64(p),24*float64(p)+16*float64(a.counts.len),maxWork,maxBytes)
  result=a
  for g,c in b.counts:
    result.counts[g]+=c
    result.masses[g]+=b.masses[g]
  let qa=cast[ptr UncheckedArray[float64]](addr result.anchors[0])
  let qm=cast[ptr UncheckedArray[float64]](addr result.offsets[0])
  let qv=cast[ptr UncheckedArray[float64]](addr result.m2[0])
  let ba=cast[ptr UncheckedArray[float64]](unsafeAddr b.anchors[0])
  let bm=cast[ptr UncheckedArray[float64]](unsafeAddr b.offsets[0])
  let bv=cast[ptr UncheckedArray[float64]](unsafeAddr b.m2[0])
  let ac=cast[ptr UncheckedArray[float64]](unsafeAddr a.masses[0])
  let bc=cast[ptr UncheckedArray[float64]](unsafeAddr b.masses[0])
  parallelForWork(p,12*float64(p),proc(lo,hi:int) {.gcsafe.} =
    for j in lo..<hi:
      let g=j div d
      let na=ac[g]; let nb=bc[g]
      if nb==0: continue
      if na==0:
        qa[j]=ba[j]; qm[j]=bm[j]; qv[j]=bv[j]
      else:
        let total=na+nb
        let delta=(ba[j]-qa[j])+(bm[j]-qm[j])
        qv[j]+=bv[j]+delta*delta*(min(na,nb)*(max(na,nb)/total))
        if nb>na:
          qa[j]=ba[j]; qm[j]=bm[j]-delta*(na/total)
        else: qm[j]+=delta*(nb/total))
  result.validateWeightedMoments()

proc newWeightedIncrementalStandardizer*(width:int;minScale=1e-7):WeightedIncrementalStandardizer =
  positive(minScale)
  WeightedIncrementalStandardizer(stats:newWeightedMoments(width,1),minScale:minScale)

proc incrementalWidth*(m:WeightedIncrementalStandardizer|WeightedIncrementalGaussianNB):int = m.stats.width
proc incrementalSampleCount*(m:WeightedIncrementalStandardizer|WeightedIncrementalGaussianNB):int = totalCount(m.stats.counts)
proc incrementalMass*(m:WeightedIncrementalStandardizer|WeightedIncrementalGaussianNB):float64 = sumMass(m.stats.masses)
proc incrementalMean*(m:WeightedIncrementalStandardizer):seq[float64] =
  require(m.incrementalMass>0,"unfitted weighted incremental standardizer")
  result=newSeq[float64](m.stats.width)
  for j in 0..<result.len: result[j]=m.stats.anchors[j]+m.stats.offsets[j]
proc incrementalVariance*(m:WeightedIncrementalStandardizer):seq[float64] =
  let mass=m.incrementalMass
  require(mass>0,"unfitted weighted incremental standardizer")
  result=newSeq[float64](m.stats.width)
  for j in 0..<result.len: result[j]=m.stats.m2[j]/mass
proc incrementalScale*(m:WeightedIncrementalStandardizer):seq[float64] =
  result=m.incrementalVariance
  for v in result.mitems:
    let sd=sqrt(v)
    v=if sd<m.minScale: 1.0 else: sd

proc partialFitStandardizer*(m:var WeightedIncrementalStandardizer;x,sampleWeight:Tensor;
                            maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  let d=m.incrementalWidth; let n=matrixRows(x,d); let nd=float64(n)*float64(d)
  budget(12*nd+12*float64(n)+4*float64(d),4*nd+48*float64(n)+24*float64(d)+16,maxWork,maxBytes)
  let weights=checkedSampleWeights(sampleWeight,n,allowZero=true)
  let a=finiteMatrix(x)
  if weights.total>0: m.stats=updateWeightedMoments(m.stats,a,weights.values,@[])

proc mergeStandardizers*(m:var WeightedIncrementalStandardizer;other:WeightedIncrementalStandardizer;
                         maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  require(m.minScale==other.minScale,"incompatible weighted standardizer scales")
  m.stats=combineWeightedMoments(m.stats,other.stats,maxWork,maxBytes)

proc incrementalStandardize*(m:WeightedIncrementalStandardizer;x:Tensor;
                             maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):Tensor =
  let d=m.incrementalWidth; let n=matrixRows(x,d,true); let nd=float64(n)*float64(d)
  budget(3*nd+float64(d),8*nd+8*float64(d),maxWork,maxBytes)
  let scale=m.incrementalScale; let a=finiteMatrix(x); let p=a.basePtr
  result=empty([n,d])
  let q=result.basePtr
  let pa=cast[ptr UncheckedArray[float64]](unsafeAddr m.stats.anchors[0])
  let pm=cast[ptr UncheckedArray[float64]](unsafeAddr m.stats.offsets[0])
  let ps=cast[ptr UncheckedArray[float64]](unsafeAddr scale[0])
  parallelForWork(n,nd,proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for j in 0..<d:
        let v=(float64(p[i*d+j])-pa[j]-pm[j])/ps[j]
        q[i*d+j]=if finiteNumber(v) and abs(v)<=MaxF32: Scalar(v) else: Scalar(NaN))
  for i in 0..<result.numel: require(finiteNumber(float64(q[i])),"standardized value outside Float32 range")

proc fitWeightedIncrementalStandardizer*(x,sampleWeight:Tensor;batchSize=256;minScale=1e-7;
                                maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):WeightedIncrementalStandardizer =
  require(x!=nil and x.shape.len==2 and batchSize>0,"invalid weighted incremental standardizer fit")
  let n=matrixRows(x,x.shape[1]); let d=x.shape[1]
  let batches=1+(n-1) div batchSize
  budget(12*float64(n)*float64(d)+12*float64(n)+4*float64(batches)*float64(d),
    12*float64(n)+24*float64(d),maxWork,maxBytes)
  discard checkedSampleWeights(sampleWeight,n)
  result=newWeightedIncrementalStandardizer(d,minScale)
  var start=0
  while start<n:
    let stop=start+min(batchSize,n-start)
    result.partialFitStandardizer(x.slice(0,start,stop),sampleWeight.slice(0,start,stop),maxWork,maxBytes)
    start=stop

proc newWeightedIncrementalGaussianNB*(width:int;classes:openArray[int];smoothing=1e-9):WeightedIncrementalGaussianNB =
  positive(smoothing)
  let ids=sortedClasses(classes)
  WeightedIncrementalGaussianNB(stats:newWeightedMoments(width,ids.len),classList:ids,smoothing:smoothing)

proc incrementalClasses*(m:WeightedIncrementalGaussianNB):seq[int] = m.classList
proc incrementalCounts*(m:WeightedIncrementalGaussianNB):seq[int] = m.stats.counts
proc incrementalClassMasses*(m:WeightedIncrementalGaussianNB):seq[float64] = m.stats.masses
proc incrementalGaussianMeans*(m:WeightedIncrementalGaussianNB):TensorOf[float64] =
  require(m.incrementalWidth>0,"uninitialized weighted Gaussian NB")
  result=emptyOf[float64]([m.classList.len,m.stats.width])
  for j in 0..<result.numel: result.basePtr[j]=m.stats.anchors[j]+m.stats.offsets[j]
proc incrementalGaussianVariances*(m:WeightedIncrementalGaussianNB):TensorOf[float64] =
  require(m.incrementalWidth>0,"uninitialized weighted Gaussian NB")
  result=zerosOf[float64]([m.classList.len,m.stats.width])
  for j in 0..<result.numel:
    let mass=m.stats.masses[j div m.stats.width]
    if mass>0: result.basePtr[j]=m.stats.m2[j]/mass

proc partialFitGaussianNB*(m:var WeightedIncrementalGaussianNB;x,y,sampleWeight:Tensor;
                          maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  let d=m.incrementalWidth; let n=matrixRows(x,d)
  let nd=float64(n)*float64(d); let cd=float64(d)*float64(m.classList.len)
  budget(12*nd+24*float64(n)+4*cd,4*nd+56*float64(n)+24*cd+16*float64(m.classList.len),maxWork,maxBytes)
  let weights=checkedSampleWeights(sampleWeight,n,allowZero=true)
  let ids=weightedGroups(y,weights.values,m.classList); let a=finiteMatrix(x)
  if weights.total>0: m.stats=updateWeightedMoments(m.stats,a,weights.values,ids)

proc mergeGaussianNB*(m:var WeightedIncrementalGaussianNB;other:WeightedIncrementalGaussianNB;
                      maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  require(m.classList==other.classList and m.smoothing==other.smoothing,"incompatible weighted incremental Gaussian NB")
  m.stats=combineWeightedMoments(m.stats,other.stats,maxWork,maxBytes)

proc fitWeightedIncrementalGaussianNB*(x,y,sampleWeight:Tensor;batchSize=256;smoothing=1e-9;
                               maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes;classes:seq[int]= @[]):WeightedIncrementalGaussianNB =
  require(x!=nil and x.shape.len==2 and batchSize>0,"invalid weighted incremental Gaussian fit")
  let n=matrixRows(x,x.shape[1]); let d=x.shape[1]
  budget(24*float64(n),12*float64(n),maxWork,maxBytes)
  let ids=block:
    let weights=checkedSampleWeights(sampleWeight,n)
    if classes.len==0: weightedClasses(y,weights.values) else: sortedClasses(classes)
  validSize(d,ids.len)
  let cd=float64(d)*float64(ids.len); let batches=1+(n-1) div batchSize
  budget(12*float64(n)*float64(d)+48*float64(n)+4*cd*float64(batches),24*cd+12*float64(n),maxWork,maxBytes)
  result=newWeightedIncrementalGaussianNB(d,ids,smoothing)
  var start=0
  while start<n:
    let stop=start+min(batchSize,n-start)
    result.partialFitGaussianNB(x.slice(0,start,stop),y.slice(0,start,stop),sampleWeight.slice(0,start,stop),maxWork,maxBytes)
    start=stop

proc predictIncrementalGaussianNB*(m:WeightedIncrementalGaussianNB;x:Tensor;
                                    maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):Tensor =
  scoreOutput(gaussianScores(m,x,maxWork,maxBytes),m.classList,false)
proc predictIncrementalGaussianProba*(m:WeightedIncrementalGaussianNB;x:Tensor;
                                       maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):Tensor =
  scoreOutput(gaussianScores(m,x,maxWork,maxBytes),m.classList,true)

proc newWeightedIncrementalMultinomialNB*(width:int;classes:openArray[int];alpha=1.0):WeightedIncrementalMultinomialNB =
  positive(alpha)
  let ids=sortedClasses(classes)
  validSize(width,ids.len)
  WeightedIncrementalMultinomialNB(width:width,classList:ids,counts:newSeq[int](ids.len),
    masses:newSeq[float64](ids.len),sums:newSeq[float64](width*ids.len),alpha:alpha)

proc incrementalWidth*(m:WeightedIncrementalMultinomialNB):int = m.width
proc incrementalClasses*(m:WeightedIncrementalMultinomialNB):seq[int] = m.classList
proc incrementalCounts*(m:WeightedIncrementalMultinomialNB):seq[int] = m.counts
proc incrementalSampleCount*(m:WeightedIncrementalMultinomialNB):int = totalCount(m.counts)
proc incrementalMass*(m:WeightedIncrementalMultinomialNB):float64 = sumMass(m.masses)
proc incrementalClassMasses*(m:WeightedIncrementalMultinomialNB):seq[float64] = m.masses
proc incrementalFeatureCounts*(m:WeightedIncrementalMultinomialNB):TensorOf[float64] =
  require(m.width>0,"uninitialized weighted incremental multinomial NB")
  result=emptyOf[float64]([m.classList.len,m.width])
  for j,v in m.sums: result.basePtr[j]=v

proc validateWeightedMultinomial(m:WeightedIncrementalMultinomialNB) =
  positive(m.alpha)
  checkIds(m.classList)
  validSize(m.width,m.classList.len)
  require(m.counts.len==m.classList.len and m.sums.len==m.width*m.classList.len,
    "invalid weighted incremental multinomial shape")
  validateMass(m.counts,m.masses)
  for j,s in m.sums:
    let mass=m.masses[j div m.width]
    require(finiteNumber(s) and s>=0 and s<=mass*MaxF32*(1+1e-12),"invalid weighted incremental feature sum")

proc partialFitMultinomialNB*(m:var WeightedIncrementalMultinomialNB;x,y,sampleWeight:Tensor;
                              maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  let d=m.width; let n=matrixRows(x,d)
  let nd=float64(n)*float64(d); let cd=float64(d)*float64(m.classList.len)
  budget(4*nd+24*float64(n)+2*cd,4*nd+24*float64(n)+8*cd+16*float64(m.counts.len),maxWork,maxBytes)
  let weights=checkedSampleWeights(sampleWeight,n,allowZero=true)
  let ids=weightedGroups(y,weights.values,m.classList); let a=finiteMatrix(x,true)
  if weights.total==0: return
  var active=0
  for g in ids:
    if g>=0: inc active
  checkAdd(m.incrementalSampleCount,active)
  var next=m
  for i,g in ids:
    if g>=0: addMass(next.counts,next.masses,g,weights.values[i])
  let p=a.basePtr
  let q=cast[ptr UncheckedArray[float64]](addr next.sums[0])
  let pi=cast[ptr UncheckedArray[int]](unsafeAddr ids[0])
  let pw=cast[ptr UncheckedArray[float64]](unsafeAddr weights.values[0])
  parallelForWork(d,nd,proc(lo,hi:int) {.gcsafe.} =
    for j in lo..<hi:
      for i in 0..<n:
        if pi[i]>=0: q[pi[i]*d+j]+=float64(p[i*d+j])*pw[i])
  next.validateWeightedMultinomial()
  m=next

proc partialFitMultinomialNB*(m:var WeightedIncrementalMultinomialNB;x:CsrMatrix;y,sampleWeight:Tensor;
                              maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  require(x!=nil and x.rows>0 and m.width>0 and x.cols==m.width,"invalid weighted incremental CSR input")
  let n=x.rows; let d=m.width; let cd=float64(d)*float64(m.classList.len)
  budget(4*float64(x.nnz)+24*float64(n)+2*cd,24*float64(n)+8*cd+16*float64(m.counts.len),maxWork,maxBytes)
  let weights=checkedSampleWeights(sampleWeight,n,allowZero=true)
  let ids=weightedGroups(y,weights.values,m.classList)
  for i in 0..<x.nnz: require(x.valueAt(i)>=0,"weighted incremental multinomial expects nonnegative features")
  if weights.total==0: return
  var active=0
  for g in ids:
    if g>=0: inc active
  checkAdd(m.incrementalSampleCount,active)
  var next=m
  for r,g in ids:
    if g<0: continue
    addMass(next.counts,next.masses,g,weights.values[r])
    for i in x.rowStart(r)..<x.rowEnd(r): next.sums[g*d+x.columnAt(i)]+=float64(x.valueAt(i))*weights.values[r]
  next.validateWeightedMultinomial()
  m=next

proc mergeMultinomialNB*(m:var WeightedIncrementalMultinomialNB;other:WeightedIncrementalMultinomialNB;
                         maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes) =
  require(m.width>0 and m.width==other.width and m.classList==other.classList and m.alpha==other.alpha,
    "incompatible weighted incremental multinomial NB")
  checkAdd(m.incrementalSampleCount,other.incrementalSampleCount)
  budget(2*float64(m.sums.len),8*float64(m.sums.len)+16*float64(m.counts.len),maxWork,maxBytes)
  var next=m
  for g,n in other.counts:
    next.counts[g]+=n
    next.masses[g]+=other.masses[g]
  for j,v in other.sums: next.sums[j]+=v
  next.validateWeightedMultinomial()
  m=next

proc fitWeightedIncrementalMultinomialNB*(x,y,sampleWeight:Tensor;batchSize=256;alpha=1.0;
                                  maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes;classes:seq[int]= @[]):WeightedIncrementalMultinomialNB =
  require(x!=nil and x.shape.len==2 and batchSize>0,"invalid weighted incremental multinomial fit")
  let n=matrixRows(x,x.shape[1]); let d=x.shape[1]
  budget(24*float64(n),12*float64(n),maxWork,maxBytes)
  let ids=block:
    let weights=checkedSampleWeights(sampleWeight,n)
    if classes.len==0: weightedClasses(y,weights.values) else: sortedClasses(classes)
  validSize(d,ids.len)
  let cd=float64(d)*float64(ids.len); let batches=1+(n-1) div batchSize
  budget(4*float64(n)*float64(d)+48*float64(n)+2*cd*float64(batches),8*cd+12*float64(n),maxWork,maxBytes)
  result=newWeightedIncrementalMultinomialNB(d,ids,alpha)
  var start=0
  while start<n:
    let stop=start+min(batchSize,n-start)
    result.partialFitMultinomialNB(x.slice(0,start,stop),y.slice(0,start,stop),sampleWeight.slice(0,start,stop),maxWork,maxBytes)
    start=stop

proc fitWeightedIncrementalMultinomialNB*(x:CsrMatrix;y,sampleWeight:Tensor;alpha=1.0;
                                  maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes;classes:seq[int]= @[]):WeightedIncrementalMultinomialNB =
  require(x!=nil and x.rows>0 and x.cols>0,"invalid weighted incremental CSR fit")
  budget(24*float64(x.rows),12*float64(x.rows),maxWork,maxBytes)
  let ids=block:
    let weights=checkedSampleWeights(sampleWeight,x.rows)
    if classes.len==0: weightedClasses(y,weights.values) else: sortedClasses(classes)
  let cd=float64(x.cols)*float64(ids.len)
  budget(4*float64(x.nnz)+48*float64(x.rows)+2*cd,8*cd+36*float64(x.rows)+16*float64(ids.len),maxWork,maxBytes)
  result=newWeightedIncrementalMultinomialNB(x.cols,ids,alpha)
  result.partialFitMultinomialNB(x,y,sampleWeight,maxWork,maxBytes)

proc predictIncrementalMultinomialNB*(m:WeightedIncrementalMultinomialNB;x:Tensor|CsrMatrix;
                                       maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):Tensor =
  scoreOutput(multinomialScores(m,x,maxWork,maxBytes),m.classList,false)
proc predictIncrementalMultinomialProba*(m:WeightedIncrementalMultinomialNB;x:Tensor|CsrMatrix;
                                          maxWork=DefaultStatisticsWork;maxBytes=DefaultStatisticsBytes):Tensor =
  scoreOutput(multinomialScores(m,x,maxWork,maxBytes),m.classList,true)

proc putWeightedMoments(w:var ClassicWriter;s:WeightedMoments) =
  s.validateWeightedMoments()
  w.putInt(s.width); w.putCounts(s.counts); w.putSeq64(s.masses)
  w.putSeq64(s.anchors); w.putSeq64(s.offsets); w.putSeq64(s.m2)
proc getWeightedMoments(r:var ClassicReader):WeightedMoments =
  result.width=r.getInt(); result.counts=r.getCounts()
  validSize(result.width,result.counts.len)
  result.masses=r.getSeq64()
  result.anchors=r.getSeq64(); result.offsets=r.getSeq64(); result.m2=r.getSeq64()
  result.validateWeightedMoments()

proc encodeClassicPayload*(w:var ClassicWriter;m:WeightedIncrementalStandardizer) =
  positive(m.minScale)
  codecCheck(m.stats.counts.len==1,"invalid weighted incremental standardizer groups")
  w.putF64(m.minScale); w.putWeightedMoments(m.stats)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[WeightedIncrementalStandardizer]):WeightedIncrementalStandardizer =
  result.minScale=r.getF64(); positive(result.minScale)
  result.stats=r.getWeightedMoments()
  codecCheck(result.stats.counts.len==1,"invalid weighted incremental standardizer groups")

proc encodeClassicPayload*(w:var ClassicWriter;m:WeightedIncrementalGaussianNB) =
  positive(m.smoothing)
  codecCheck(m.classList.len==m.stats.counts.len,"invalid weighted Gaussian NB vocabulary")
  w.putF64(m.smoothing); w.putIds(m.classList); w.putWeightedMoments(m.stats)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[WeightedIncrementalGaussianNB]):WeightedIncrementalGaussianNB =
  result.smoothing=r.getF64(); positive(result.smoothing)
  result.classList=r.getIds(); result.stats=r.getWeightedMoments()
  codecCheck(result.classList.len==result.stats.counts.len,"invalid weighted Gaussian NB vocabulary")

proc encodeClassicPayload*(w:var ClassicWriter;m:WeightedIncrementalMultinomialNB) =
  m.validateWeightedMultinomial()
  w.putInt(m.width); w.putF64(m.alpha); w.putIds(m.classList)
  w.putCounts(m.counts); w.putSeq64(m.masses); w.putSeq64(m.sums)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[WeightedIncrementalMultinomialNB]):WeightedIncrementalMultinomialNB =
  result.width=r.getInt(); result.alpha=r.getF64(); result.classList=r.getIds()
  result.counts=r.getCounts()
  validSize(result.width,result.classList.len)
  result.masses=r.getSeq64(); result.sums=r.getSeq64()
  result.validateWeightedMultinomial()
