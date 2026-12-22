## Stateful mini-batch learning with owned FP64 state and deterministic reductions.
import std/[math,algorithm,sets]
import ../core/[alloc,tensor]
import ../data/[class_labels,rng,sample_weights]
import ../parallel/pool
import ../ops/sparse
import ./persist_codec

const
  DefaultOnlineWork* = 500_000_000
  DefaultOnlineBytes* = 128*1024*1024
  MaxOnlineParameters* = 1_000_000
  MaxOnlineClasses* = 4096
  MaxOnlineCount = min(int64(high(int)), 9_007_199_254_740_991'i64)
  MaxF32 = 3.4028234663852886e38

type
  OnlineLinear* = object
    weights: TensorOf[float64] # last row: intercept
    classes: seq[int] # empty for regression, sorted for classification
    rate, l2, decay: float64
    updates, samples: int
  MiniBatchKMeans* = object
    centers: TensorOf[float64]
    counts: seq[int]
    updates, samples: int

proc require(ok:bool;message:string) =
  if not ok: raise newException(ValueError,message)

proc bounded(work,bytes:float64;maxWork,maxBytes:int) =
  require(maxWork>=0 and maxBytes>=0 and work<=float64(maxWork) and
    bytes<=float64(maxBytes),"online learning work or memory budget exceeded")

proc dimensions(x:Tensor;d:int;allowEmpty=false):int =
  require(x!=nil and x.shape.len==2 and d>0 and x.shape[1]==d and
    (allowEmpty or x.shape[0]>0),"invalid online feature matrix")
  x.shape[0]

proc finiteInput(x:Tensor):Tensor =
  result=x.contiguous
  for i in 0..<result.numel:
    require(finiteNumber(float64(result.basePtr[i])),"nonfinite online input")

proc checkCounter(updates,samples:int;n=0) =
  require(updates>=0 and samples>=updates and int64(samples)<=MaxOnlineCount and
    int64(n)<=MaxOnlineCount-int64(samples),"online counter limit exceeded")
  if n>0: require(int64(updates)<MaxOnlineCount,"online update limit exceeded")

proc checkHyper(rate,l2,decay:float64) =
  require(finiteNumber(rate) and rate>0 and finiteNumber(l2) and l2>=0 and
    finiteNumber(decay) and decay>=0,"invalid online learning hyperparameters")

proc newOnlineLinear(width:int;ids:seq[int];learningRate,l2,decay:float64):OnlineLinear =
  checkHyper(learningRate,l2,decay)
  let c=max(1,ids.len)
  require(width>0 and width<MaxOnlineParameters and c<=MaxOnlineClasses and
    width+1<=MaxOnlineParameters div c,"online parameter limit exceeded")
  if ids.len>0: checkIds(ids,2)
  result=OnlineLinear(weights:zerosOf[float64]([width+1,c]),classes:ids,
    rate:learningRate,l2:l2,decay:decay)

proc newOnlineRegressor*(width:int;learningRate=0.01;l2=0.0;decay=0.0):OnlineLinear =
  newOnlineLinear(width,@[],learningRate,l2,decay)

proc newOnlineClassifier*(width:int;classes:openArray[int];learningRate=0.1;
                          l2=0.0;decay=0.0):OnlineLinear =
  require(classes.len>=2 and classes.len<=MaxOnlineClasses,"invalid online class count")
  var ids= @classes
  ids.sort()
  newOnlineLinear(width,ids,learningRate,l2,decay)

proc onlineWidth*(m:OnlineLinear):int =
  if m.weights==nil: 0 else: m.weights.shape[0]-1
proc onlineClassOrder*(m:OnlineLinear):seq[int] = m.classes
proc onlineUpdates*(m:OnlineLinear):int = m.updates
proc onlineSampleCount*(m:OnlineLinear):int = m.samples
proc onlineWeights*(m:OnlineLinear):TensorOf[float64] =
  require(m.onlineWidth>0,"uninitialized online model")
  result=emptyOf[float64](m.weights.shape)
  result.copyInto(m.weights)

proc logits(m:OnlineLinear;x:Tensor):TensorOf[float64] =
  let n=x.shape[0]; let d=m.onlineWidth; let c=m.weights.shape[1]
  result=emptyOf[float64]([n,c])
  let p=x.basePtr; let w=m.weights.basePtr; let q=result.basePtr
  parallelForWork(n,float64(n)*float64(d)*float64(c),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for j in 0..<c:
        var v=w[d*c+j]
        for f in 0..<d: v+=float64(p[i*d+f])*w[f*c+j]
        q[i*c+j]=v)
  for i in 0..<result.numel:
    require(finiteNumber(q[i]),"nonfinite online score")

proc softmaxInPlace(s:TensorOf[float64]) =
  let n=s.shape[0]; let c=s.shape[1]; let q=s.basePtr
  parallelForWork(n,float64(n)*float64(c),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      var top=q[i*c]
      for j in 1..<c: top=max(top,q[i*c+j])
      var total=0.0
      for j in 0..<c:
        q[i*c+j]=exp(q[i*c+j]-top)
        total+=q[i*c+j]
      for j in 0..<c: q[i*c+j]/=total)

proc partialFitOnline*(m:var OnlineLinear;x,y:Tensor;maxWork=DefaultOnlineWork;
                       maxBytes=DefaultOnlineBytes) =
  ## One simultaneous mean-gradient update. Failure never publishes partial state.
  let d=m.onlineWidth; let n=dimensions(x,d); let c=m.weights.shape[1]
  require(y!=nil and y.shape.len in [1,2] and y.shape[0]==n and
    (y.shape.len==1 or y.shape[1]==1),"invalid online targets")
  checkCounter(m.updates,m.samples,n)
  let nf=float64(n); let df=float64(d); let cf=float64(c)
  bounded(nf*(2*(df+1)*cf+4*cf+df),nf*(4*df+8*cf+12)+8*(df+1)*cf,maxWork,maxBytes)
  let a=finiteInput(x); let b=finiteInput(y)
  var targets:seq[int]
  if m.classes.len>0:
    targets=newSeq[int](n)
    for i in 0..<n:
      let id=checkedClassId(float64(b.basePtr[i]))
      let j=m.classes.lowerBound(id)
      require(j<c and m.classes[j]==id,"unknown online class")
      targets[i]=j
  let residual=m.logits(a)
  let r=residual.basePtr
  if c>1:
    softmaxInPlace(residual)
    for i in 0..<n: r[i*c+targets[i]]-=1
  else:
    for i in 0..<n: r[i]-=float64(b.basePtr[i])
  let step=m.rate/sqrt(1+m.decay*float64(m.updates))
  require(finiteNumber(step) and step>0,"invalid online learning step")
  let next=emptyOf[float64]([d+1,c])
  let p=a.basePtr; let w=m.weights.basePtr; let q=next.basePtr; let penalty=m.l2
  parallelForWork(next.numel,nf*df*cf,proc(lo,hi:int) {.gcsafe.} =
    for k in lo..<hi:
      let f=k div c; let j=k mod c
      var g=0.0
      for i in 0..<n:
        let v=if f==d: 1.0 else: float64(p[i*d+f])
        g+=v*r[i*c+j]
      g/=nf
      if f!=d: g+=penalty*w[k]
      q[k]=w[k]-step*g)
  for k in 0..<next.numel: require(finiteNumber(q[k]),"nonfinite online update")
  m.weights=next
  inc m.updates
  m.samples+=n

proc queryScores(m:OnlineLinear;x:Tensor;maxWork,maxBytes:int):TensorOf[float64] =
  let d=m.onlineWidth; let n=dimensions(x,d,true); let c=m.weights.shape[1]
  let nf=float64(n); let df=float64(d); let cf=float64(c)
  bounded(nf*(df*cf+4*cf+df),nf*(4*df+12*cf+4),maxWork,maxBytes)
  result=m.logits(finiteInput(x))

proc weightedScoreAdd(score, feature, weight:float64):float64 {.noinline.} =
  # Both layouts must round the same expression using the same compiled kernel.
  score + feature * weight

proc weightedDenseLogits(m:OnlineLinear;x:Tensor):TensorOf[float64] =
  let n=x.shape[0]; let d=m.onlineWidth; let c=m.weights.shape[1]
  result=emptyOf[float64]([n,c])
  let p=x.basePtr; let w=m.weights.basePtr; let q=result.basePtr
  parallelForWork(n,float64(n)*float64(d)*float64(c),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for j in 0..<c:
        var score=w[d*c+j]
        for f in 0..<d:
          let feature=float64(p[i*d+f])
          if feature!=0:
            score=weightedScoreAdd(score,feature,w[f*c+j])
        q[i*c+j]=score)
  for i in 0..<result.numel:
    require(finiteNumber(q[i]),"nonfinite weighted online score")

proc weightedQueryScores(m:OnlineLinear;x:Tensor;maxWork,maxBytes:int):TensorOf[float64] =
  let d=m.onlineWidth; let n=dimensions(x,d,true); let c=m.weights.shape[1]
  let nf=float64(n); let df=float64(d); let cf=float64(c)
  bounded(nf*(df*cf+4*cf+df),nf*(4*df+12*cf+4),maxWork,maxBytes)
  m.weightedDenseLogits(finiteInput(x))

proc sparseLogits(m:OnlineLinear;x:CsrMatrix;rows:openArray[int];start,n:int):TensorOf[float64] =
  # Empty indices denote a full query. Training passes only positive rows.
  let d=m.onlineWidth; let c=m.weights.shape[1]
  result=emptyOf[float64]([n,c])
  let w=m.weights.basePtr; let q=result.basePtr
  for i in 0..<n:
    let row=if rows.len==0: i else: start+rows[i]
    for j in 0..<c: q[i*c+j]=w[d*c+j]
    for t in x.rowStart(row)..<x.rowEnd(row):
      let k=x.columnAt(t)*c; let v=float64(x.valueAt(t))
      for j in 0..<c: q[i*c+j]=weightedScoreAdd(q[i*c+j],v,w[k+j])
  for i in 0..<result.numel:
    require(finiteNumber(q[i]),"nonfinite sparse online score")

proc queryScores(m:OnlineLinear;x:CsrMatrix;maxWork,maxBytes:int):TensorOf[float64] =
  require(m.onlineWidth>0 and x.cols==m.onlineWidth,"invalid sparse online query")
  let n=float64(x.rows); let c=float64(m.weights.shape[1])
  bounded((float64(x.nnz)+5*n)*c,n*12*c,maxWork,maxBytes)
  m.sparseLogits(x,[],0,x.rows)

proc probabilities(m:OnlineLinear;s:TensorOf[float64]):Tensor =
  softmaxInPlace(s)
  result=empty(s.shape)
  for i in 0..<s.numel: result.basePtr[i]=Scalar(s.basePtr[i])

proc onlineProbabilities*(m:OnlineLinear;x:Tensor;maxWork=DefaultOnlineWork;
                          maxBytes=DefaultOnlineBytes):Tensor =
  require(m.classes.len>=2,"online probabilities require a classifier")
  m.probabilities(queryScores(m,x,maxWork,maxBytes))

proc predictions(m:OnlineLinear;s:TensorOf[float64]):Tensor =
  let n=s.shape[0]; let c=s.shape[1]
  result=empty([n,1])
  for i in 0..<n:
    if c==1:
      let v=s.basePtr[i]
      require(abs(v)<=MaxF32,"online prediction outside Float32 range")
      result.basePtr[i]=Scalar(v)
    else:
      var best=0
      for j in 1..<c:
        if s.basePtr[i*c+j]>s.basePtr[i*c+best]: best=j
      result.basePtr[i]=Scalar(m.classes[best])

proc onlinePredict*(m:OnlineLinear;x:Tensor;maxWork=DefaultOnlineWork;
                    maxBytes=DefaultOnlineBytes):Tensor =
  m.predictions(queryScores(m,x,maxWork,maxBytes))

proc trainOnline(m:var OnlineLinear;x,y:Tensor;batchSize,epochs,maxWork,maxBytes:int) =
  let n=dimensions(x,m.onlineWidth)
  require(batchSize>0 and epochs>0 and y!=nil and y.shape.len in [1,2] and
    y.shape[0]==n and (y.shape.len==1 or y.shape[1]==1),"invalid online fit")
  let d=float64(m.onlineWidth); let c=float64(m.weights.shape[1])
  bounded(float64(epochs)*float64(n)*(2*(d+1)*c+4*c+d),0,maxWork,maxBytes)
  for e in 0..<epochs:
    var start=0
    while start<n:
      let stop=start+min(batchSize,n-start)
      m.partialFitOnline(x.slice(0,start,stop),y.slice(0,start,stop),maxWork,maxBytes)
      start=stop

proc fitOnlineRegressor*(x,y:Tensor;batchSize=64;epochs=10;learningRate=0.01;l2=0.0;
                         decay=0.0;maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):OnlineLinear =
  require(x!=nil and x.shape.len==2,"invalid online features")
  result=newOnlineRegressor(x.shape[1],learningRate,l2,decay)
  result.trainOnline(x,y,batchSize,epochs,maxWork,maxBytes)

proc fitOnlineClassifier*(x,y:Tensor;classes:openArray[int];batchSize=64;epochs=10;
                         learningRate=0.1;l2=0.0;decay=0.0;maxWork=DefaultOnlineWork;
                         maxBytes=DefaultOnlineBytes):OnlineLinear =
  require(x!=nil and x.shape.len==2,"invalid online features")
  result=newOnlineClassifier(x.shape[1],classes,learningRate,l2,decay)
  result.trainOnline(x,y,batchSize,epochs,maxWork,maxBytes)

proc newMiniBatchKMeans*(initialCenters:Tensor):MiniBatchKMeans =
  require(initialCenters!=nil and initialCenters.shape.len==2 and initialCenters.shape[0]>0 and
    initialCenters.shape[1]>0 and initialCenters.numel<=MaxOnlineParameters,"invalid mini-batch centers")
  let a=finiteInput(initialCenters)
  result.centers=emptyOf[float64](a.shape)
  for i in 0..<a.numel: result.centers.basePtr[i]=float64(a.basePtr[i])
  result.counts=newSeq[int](a.shape[0])

proc miniBatchWidth*(m:MiniBatchKMeans):int =
  if m.centers==nil: 0 else: m.centers.shape[1]
proc miniBatchCounts*(m:MiniBatchKMeans):seq[int] = m.counts
proc miniBatchUpdates*(m:MiniBatchKMeans):int = m.updates
proc miniBatchSampleCount*(m:MiniBatchKMeans):int = m.samples
proc miniBatchCenters*(m:MiniBatchKMeans):TensorOf[float64] =
  require(m.miniBatchWidth>0,"uninitialized mini-batch model")
  result=emptyOf[float64](m.centers.shape)
  result.copyInto(m.centers)

proc assignments(m:MiniBatchKMeans;a:Tensor;labels:var seq[int];distances:var seq[float64]) =
  let n=a.shape[0]; let d=m.miniBatchWidth; let k=m.counts.len
  labels=newSeq[int](n); distances=newSeq[float64](n)
  if n==0: return
  let p=a.basePtr; let c=m.centers.basePtr
  let ids=cast[ptr UncheckedArray[int]](addr labels[0])
  let ds=cast[ptr UncheckedArray[float64]](addr distances[0])
  parallelForWork(n,float64(n)*float64(k)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      var best=Inf
      for j in 0..<k:
        var dist=0.0
        for f in 0..<d:
          let delta=float64(p[i*d+f])-c[j*d+f]
          dist+=delta*delta
        if dist<best:
          best=dist
          ids[i]=j
      ds[i]=best)
  for v in distances: require(finiteNumber(v),"nonfinite mini-batch distance")

proc partialFitMiniBatchKMeans*(m:var MiniBatchKMeans;x:Tensor;maxWork=DefaultOnlineWork;
                                maxBytes=DefaultOnlineBytes) =
  let d=m.miniBatchWidth; let n=dimensions(x,d); let k=m.counts.len
  checkCounter(m.updates,m.samples,n)
  let nf=float64(n); let df=float64(d); let kf=float64(k)
  bounded(nf*(kf+3)*df,nf*(4*df+16)+16*kf*df+24*kf,maxWork,maxBytes)
  let a=finiteInput(x)
  var labels:seq[int]; var distances:seq[float64]
  m.assignments(a,labels,distances)
  let next=m.miniBatchCenters
  let p=a.basePtr; let q=next.basePtr
  var counts=m.counts
  # Online means over frozen assignments, fixed row order.
  for i,j in labels:
    inc counts[j]
    if counts[j]==1:
      for f in 0..<d: q[j*d+f]=float64(p[i*d+f])
    else:
      for f in 0..<d: q[j*d+f]+=(float64(p[i*d+f])-q[j*d+f])/float64(counts[j])
  for i in 0..<next.numel: require(finiteNumber(q[i]),"nonfinite mini-batch center")
  m.centers=next; m.counts=counts
  inc m.updates
  m.samples+=n

proc queryClusters(m:MiniBatchKMeans;x:Tensor;maxWork,maxBytes:int;
                   labels:var seq[int];distances:var seq[float64]) =
  let d=m.miniBatchWidth; let n=dimensions(x,d,true); let k=m.counts.len
  bounded(float64(n)*float64(d)*(float64(k)+1),float64(n)*(4*float64(d)+16),maxWork,maxBytes)
  m.assignments(finiteInput(x),labels,distances)

proc predictMiniBatchKMeans*(m:MiniBatchKMeans;x:Tensor;maxWork=DefaultOnlineWork;
                             maxBytes=DefaultOnlineBytes):seq[int] =
  var ds:seq[float64]
  m.queryClusters(x,maxWork,maxBytes,result,ds)

proc miniBatchInertia*(m:MiniBatchKMeans;x:Tensor;maxWork=DefaultOnlineWork;
                       maxBytes=DefaultOnlineBytes):float64 =
  var ids:seq[int]; var ds:seq[float64]
  m.queryClusters(x,maxWork,maxBytes,ids,ds)
  for v in ds: result+=v

proc fitMiniBatchKMeans*(x:Tensor;k:int;batchSize=256;epochs=1;seed=0'u64;
                         maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):MiniBatchKMeans =
  require(x!=nil and x.shape.len==2 and k>0 and k<=x.shape[0] and x.shape[1]>0 and
    k<=MaxOnlineParameters div x.shape[1] and batchSize>0 and epochs>0 and
    uint64(x.shape[0])<=uint64(high(uint32)),"invalid mini-batch fit")
  let n=x.shape[0]; let d=x.shape[1]
  bounded(float64(epochs)*float64(n)*(float64(k)+3)*float64(d),
    12*float64(k)*float64(d)+64*float64(k),maxWork,maxBytes)
  # Uniform distinct rows, O(k) auxiliary state, independent of global RNG.
  let rng=newRng(seed)
  var selected=initHashSet[int]()
  for j in n-k..<n:
    let i=rng.choice(j+1)
    if i in selected: selected.incl(j)
    else: selected.incl(i)
  var rows:seq[int]
  for i in selected: rows.add(i)
  rows.sort()
  let initial=empty([k,d])
  for j,i in rows:
    for f in 0..<d: initial.basePtr[j*d+f]=x[i,f]
  result=newMiniBatchKMeans(initial)
  for e in 0..<epochs:
    var start=0
    while start<n:
      let stop=start+min(batchSize,n-start)
      result.partialFitMiniBatchKMeans(x.slice(0,start,stop),maxWork,maxBytes)
      start=stop

proc checkState(m:OnlineLinear) =
  let d=m.onlineWidth
  require(d>0 and m.weights.numel<=MaxOnlineParameters and m.classes.len<=MaxOnlineClasses and
    m.weights.shape[1]==max(1,m.classes.len),"invalid online linear state")
  if m.classes.len>0: checkIds(m.classes,2)
  checkHyper(m.rate,m.l2,m.decay)
  checkCounter(m.updates,m.samples)
  require((m.updates==0)==(m.samples==0),"inconsistent online counters")
  if m.updates==0:
    for i in 0..<m.weights.numel: require(m.weights.basePtr[i]==0,"invalid untrained weights")

proc checkState(m:MiniBatchKMeans) =
  require(m.miniBatchWidth>0 and m.centers.shape[0]>0 and m.centers.numel<=MaxOnlineParameters and
    m.counts.len==m.centers.shape[0],"invalid mini-batch state")
  checkCounter(m.updates,m.samples)
  var total=0
  for count in m.counts:
    require(count>=0 and count<=m.samples-total,"invalid mini-batch count")
    total+=count
  require(total==m.samples and (m.updates==0)==(m.samples==0),"inconsistent mini-batch counts")
  for i in 0..<m.centers.numel:
    require(abs(m.centers.basePtr[i])<=MaxF32,"invalid mini-batch center")

proc encodeClassicPayload*(w:var ClassicWriter;m:OnlineLinear) =
  m.checkState()
  w.putTensor(m.weights)
  w.putIds(m.classes,0)
  w.putF64(m.rate); w.putF64(m.l2); w.putF64(m.decay)
  w.putInt(m.updates); w.putInt(m.samples)

proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[OnlineLinear]):OnlineLinear =
  result.weights=r.getTensor(float64)
  codecCheck(result.weights.shape.len==2,"invalid online weights rank")
  result.classes=r.getIds(0)
  result.rate=r.getF64(); result.l2=r.getF64(); result.decay=r.getF64()
  result.updates=r.getInt(); result.samples=r.getInt()
  result.checkState()

proc encodeClassicPayload*(w:var ClassicWriter;m:MiniBatchKMeans) =
  m.checkState()
  w.putTensor(m.centers)
  w.putCount(m.counts.len)
  for v in m.counts: w.putInt(v)
  w.putInt(m.updates); w.putInt(m.samples)

proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[MiniBatchKMeans]):MiniBatchKMeans =
  result.centers=r.getTensor(float64)
  codecCheck(result.centers.shape.len==2,"invalid mini-batch centers rank")
  let n=r.getCount(8)
  result.counts=newSeq[int](n)
  for i in 0..<n: result.counts[i]=r.getInt()
  result.updates=r.getInt(); result.samples=r.getInt()
  result.checkState()

# --- Weighted online states (additive; legacy paths and wire formats intact).
type
  WeightedOnlineLinear* = object
    core: OnlineLinear
    mass, massCorrection: float64
  WeightedMiniBatchKMeans* = object
    core: MiniBatchKMeans
    mass, massCorrection: seq[float64]
    sums, sumCorrection: TensorOf[float64]

proc accumulate(s,c:var float64;v:float64) {.inline.} =
  let t=s+v
  if abs(s)>=abs(v): c+=(s-t)+v
  else: c+=(v-t)+s
  s=t

proc scalarShape(v:Tensor;n:int):bool =
  v!=nil and v.shape.len in [1,2] and v.shape[0]==n and
    (v.shape.len==1 or v.shape[1]==1)

proc activeRows(raw:openArray[float64]):tuple[rows:seq[int],w:seq[float64],mass,correction:float64] =
  # x already validated, including zero-weight rows.
  for i,v in raw:
    if v>0:
      result.rows.add(i); result.w.add(v)
      accumulate(result.mass,result.correction,v)

proc activeBatch(x:Tensor;raw:openArray[float64]):tuple[x:Tensor,rows:seq[int],w:seq[float64],mass,correction:float64] =
  let active=activeRows(raw)
  result.rows=active.rows; result.w=active.w
  result.mass=active.mass; result.correction=active.correction
  let d=x.shape[1]
  result.x=empty([result.rows.len,d])
  for i,r in result.rows:
    copyMem(offsetPtr(result.x.basePtr,i*d),offsetPtr(x.basePtr,r*d),d*sizeof(Scalar))

proc validMass(s,c:float64;count:int):bool =
  let total=s+c
  finiteNumber(s) and finiteNumber(c) and finiteNumber(total) and
    (if count==0: s==0 and c==0 else:
      s>0 and total>=float64(count)*1.401298464324817e-45*(1-1e-12) and
      s<=float64(count)*MaxF32*(1+1e-12) and abs(c)<=float64(count)*MaxF32*(1+1e-12) and
      total<=float64(count)*MaxF32*(1+1e-12))

proc newWeightedOnlineRegressor*(width:int;learningRate=0.01;l2=0.0;decay=0.0):WeightedOnlineLinear =
  WeightedOnlineLinear(core:newOnlineRegressor(width,learningRate,l2,decay))

proc newWeightedOnlineClassifier*(width:int;classes:openArray[int];learningRate=0.1;
                                    l2=0.0;decay=0.0):WeightedOnlineLinear =
  WeightedOnlineLinear(core:newOnlineClassifier(width,classes,learningRate,l2,decay))

proc onlineWidth*(m:WeightedOnlineLinear):int = m.core.onlineWidth
proc onlineClassOrder*(m:WeightedOnlineLinear):seq[int] = m.core.onlineClassOrder
proc onlineUpdates*(m:WeightedOnlineLinear):int = m.core.onlineUpdates
proc onlineSampleCount*(m:WeightedOnlineLinear):int = m.core.onlineSampleCount
proc onlineMass*(m:WeightedOnlineLinear):float64 = m.mass+m.massCorrection
proc onlineWeights*(m:WeightedOnlineLinear):TensorOf[float64] = m.core.onlineWeights

proc onlinePredict*(m:WeightedOnlineLinear;x:Tensor;maxWork=DefaultOnlineWork;
                    maxBytes=DefaultOnlineBytes):Tensor =
  m.core.predictions(weightedQueryScores(m.core,x,maxWork,maxBytes))
proc onlineProbabilities*(m:WeightedOnlineLinear;x:Tensor;maxWork=DefaultOnlineWork;
                          maxBytes=DefaultOnlineBytes):Tensor =
  require(m.core.classes.len>=2,"online probabilities require a classifier")
  m.core.probabilities(weightedQueryScores(m.core,x,maxWork,maxBytes))

proc onlinePredict*(m:WeightedOnlineLinear;x:CsrMatrix;maxWork=DefaultOnlineWork;
                    maxBytes=DefaultOnlineBytes):Tensor =
  m.core.predictions(queryScores(m.core,x,maxWork,maxBytes))

proc onlineProbabilities*(m:WeightedOnlineLinear;x:CsrMatrix;maxWork=DefaultOnlineWork;
                          maxBytes=DefaultOnlineBytes):Tensor =
  require(m.core.classes.len>=2,"online probabilities require a classifier")
  m.core.probabilities(queryScores(m.core,x,maxWork,maxBytes))

proc sparseUpdateWork(n,nnz,d,c,batches:float64):float64 =
  2*nnz*c+n*(6*c+8)+4*batches*(d+1)*c

proc weightedGradientAdd(s,c:var float64;feature,residual:float64) {.noinline.} =
  # Skip implicit zeros identically and share compensated product arithmetic.
  if feature!=0: accumulate(s,c,feature*residual)

proc updatedParameter(weight,step,sum,correction,penalty:float64):float64 {.noinline.} =
  # Keep the error on the caller thread: the shared finite check rejects
  # overflow before publishing any parameters, even with Nim float checks.
  const maxFinite=1.7976931348623157e308
  var gradient=sum+correction
  if penalty!=0: gradient+=penalty*weight
  if step>1 and abs(gradient)>maxFinite/step: return Inf
  weight-step*gradient

proc weightedStep[X:Tensor|CsrMatrix](m:var WeightedOnlineLinear;x:X;y,sampleWeight:Tensor;
                                     start,n,maxWork,maxBytes:int) =
  let d=m.onlineWidth; let c=m.core.weights.shape[1]
  require(scalarShape(y,n),"invalid weighted online targets")
  let nf=float64(n); let df=float64(d); let cf=float64(c)
  when X is CsrMatrix:
    let nnz=x.rowEnd(start+n-1)-x.rowStart(start)
    bounded(sparseUpdateWork(nf,float64(nnz),df,cf,1),
      nf*(8*cf+96)+16*(df+1)*cf,maxWork,maxBytes)
  else:
    bounded(nf*(2*(df+1)*cf+4*cf+3*df+8),
      nf*(8*df+8*cf+64)+8*(df+1)*cf,maxWork,maxBytes)
    let a=finiteInput(x)
  let b=finiteInput(y)
  let raw=checkedSampleWeights(sampleWeight,n,true)
  var targets:seq[int]
  if m.core.classes.len>0:
    targets=newSeq[int](n)
    for i in 0..<n:
      let id=checkedClassId(float64(b.basePtr[i]))
      let j=m.core.classes.lowerBound(id)
      require(j<c and m.core.classes[j]==id,"unknown weighted online class")
      targets[i]=j
  if raw.total==0: return
  when X is CsrMatrix:
    let active=activeRows(raw.values)
  else:
    let active=activeBatch(a,raw.values)
  let count=active.rows.len
  checkCounter(m.core.updates,m.core.samples,count)
  var mass=m.mass; var massCorrection=m.massCorrection
  for v in active.w: accumulate(mass,massCorrection,v)
  require(validMass(mass,massCorrection,m.core.samples+count),"weighted online mass overflow")
  let total=active.mass+active.correction
  when X is CsrMatrix:
    let residual=m.core.sparseLogits(x,active.rows,start,count)
  else:
    let residual=m.core.weightedDenseLogits(active.x)
  let r=residual.basePtr
  if c>1:
    softmaxInPlace(residual)
    for i,row in active.rows: r[i*c+targets[row]]-=1
  else:
    for i,row in active.rows: r[i]-=float64(b.basePtr[row])
  for i in 0..<count:
    let alpha=active.w[i]/total
    for j in 0..<c: r[i*c+j]*=alpha
  let step=m.core.rate/sqrt(1+m.core.decay*float64(m.core.updates))
  require(finiteNumber(step) and step>0,"invalid weighted online learning step")
  let next=emptyOf[float64]([d+1,c])
  let w=m.core.weights.basePtr; let q=next.basePtr
  let penalty=m.core.l2
  when X is CsrMatrix:
    # Accumulate in input order. Reuse the gradient buffer for the next state.
    let correction=zerosOf[float64]([d+1,c])
    let comp=correction.basePtr
    for k in 0..<next.numel: q[k]=0
    for i,index in active.rows:
      let row=start+index
      for t in x.rowStart(row)..<x.rowEnd(row):
        let k=x.columnAt(t)*c; let v=float64(x.valueAt(t))
        for j in 0..<c: weightedGradientAdd(q[k+j],comp[k+j],v,r[i*c+j])
      for j in 0..<c: weightedGradientAdd(q[d*c+j],comp[d*c+j],1.0,r[i*c+j])
    for k in 0..<next.numel:
      q[k]=updatedParameter(w[k],step,q[k],comp[k],if k<d*c: penalty else: 0.0)
  else:
    let p=active.x.basePtr
    parallelForWork(next.numel,float64(count)*df*cf,proc(lo,hi:int) {.gcsafe.} =
      for k in lo..<hi:
        let f=k div c; let j=k mod c
        var g,correction:float64
        for i in 0..<count:
          let v=if f==d: 1.0 else: float64(p[i*d+f])
          weightedGradientAdd(g,correction,v,r[i*c+j])
        q[k]=updatedParameter(w[k],step,g,correction,if f!=d: penalty else: 0.0))
  for k in 0..<next.numel: require(finiteNumber(q[k]),"nonfinite weighted online update")
  m.core.weights=next
  inc m.core.updates
  m.core.samples+=count
  m.mass=mass; m.massCorrection=massCorrection

proc partialFitOnline*(m:var WeightedOnlineLinear;x,y,sampleWeight:Tensor;
                        maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes) =
  m.weightedStep(x,y,sampleWeight,0,dimensions(x,m.onlineWidth),maxWork,maxBytes)

proc partialFitOnline*(m:var WeightedOnlineLinear;x:CsrMatrix;y,sampleWeight:Tensor;
                        maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes) =
  require(x.rows>0 and m.onlineWidth>0 and x.cols==m.onlineWidth,"invalid sparse online features")
  m.weightedStep(x,y,sampleWeight,0,x.rows,maxWork,maxBytes)

proc trainWeightedOnline[X:Tensor|CsrMatrix](m:var WeightedOnlineLinear;x:X;y,sampleWeight:Tensor;batchSize,epochs,maxWork,maxBytes:int) =
  when X is CsrMatrix:
    let n=x.rows
    require(n>0,"empty sparse online fit")
  else:
    let n=dimensions(x,m.onlineWidth)
  require(batchSize>0 and epochs>0 and scalarShape(y,n) and scalarShape(sampleWeight,n),
    "invalid weighted online fit")
  let d=float64(m.onlineWidth); let c=float64(m.core.weights.shape[1])
  when X is CsrMatrix:
    let batches=1+(n-1) div batchSize
    bounded(float64(epochs)*sparseUpdateWork(float64(n),float64(x.nnz),d,c,float64(batches)),0,maxWork,maxBytes)
  else:
    bounded(float64(epochs)*float64(n)*(2*(d+1)*c+4*c+3*d+8),0,maxWork,maxBytes)
  for e in 0..<epochs:
    var start=0
    while start<n:
      let stop=start+min(batchSize,n-start)
      let yy=y.slice(0,start,stop); let ww=sampleWeight.slice(0,start,stop)
      when X is CsrMatrix:
        m.weightedStep(x,yy,ww,start,stop-start,maxWork,maxBytes)
      else:
        m.partialFitOnline(x.slice(0,start,stop),yy,ww,maxWork,maxBytes)
      start=stop
  require(m.onlineMass>0,"zero weighted online fit mass")

proc fitWeightedOnlineRegressor*(x,y,sampleWeight:Tensor;batchSize=64;epochs=10;
  learningRate=0.01;l2=0.0;decay=0.0;maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):WeightedOnlineLinear =
  require(x!=nil and x.shape.len==2,"invalid weighted online features")
  result=newWeightedOnlineRegressor(x.shape[1],learningRate,l2,decay)
  result.trainWeightedOnline(x,y,sampleWeight,batchSize,epochs,maxWork,maxBytes)

proc fitWeightedOnlineClassifier*(x,y,sampleWeight:Tensor;classes:openArray[int];
  batchSize=64;epochs=10;learningRate=0.1;l2=0.0;decay=0.0;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):WeightedOnlineLinear =
  require(x!=nil and x.shape.len==2,"invalid weighted online features")
  result=newWeightedOnlineClassifier(x.shape[1],classes,learningRate,l2,decay)
  result.trainWeightedOnline(x,y,sampleWeight,batchSize,epochs,maxWork,maxBytes)

proc fitWeightedOnlineRegressor*(x:CsrMatrix;y,sampleWeight:Tensor;batchSize=64;epochs=10;
  learningRate=0.01;l2=0.0;decay=0.0;maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):WeightedOnlineLinear =
  result=newWeightedOnlineRegressor(x.cols,learningRate,l2,decay)
  result.trainWeightedOnline(x,y,sampleWeight,batchSize,epochs,maxWork,maxBytes)

proc fitWeightedOnlineClassifier*(x:CsrMatrix;y,sampleWeight:Tensor;classes:openArray[int];
  batchSize=64;epochs=10;learningRate=0.1;l2=0.0;decay=0.0;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):WeightedOnlineLinear =
  result=newWeightedOnlineClassifier(x.cols,classes,learningRate,l2,decay)
  result.trainWeightedOnline(x,y,sampleWeight,batchSize,epochs,maxWork,maxBytes)

proc newWeightedMiniBatchKMeans*(initialCenters:Tensor):WeightedMiniBatchKMeans =
  result.core=newMiniBatchKMeans(initialCenters)
  result.mass=newSeq[float64](result.core.counts.len)
  result.massCorrection=newSeq[float64](result.mass.len)
  result.sums=zerosOf[float64](result.core.centers.shape)
  result.sumCorrection=zerosOf[float64](result.core.centers.shape)

proc miniBatchWidth*(m:WeightedMiniBatchKMeans):int = m.core.miniBatchWidth
proc miniBatchCounts*(m:WeightedMiniBatchKMeans):seq[int] = m.core.miniBatchCounts
proc miniBatchUpdates*(m:WeightedMiniBatchKMeans):int = m.core.miniBatchUpdates
proc miniBatchSampleCount*(m:WeightedMiniBatchKMeans):int = m.core.miniBatchSampleCount
proc miniBatchCenters*(m:WeightedMiniBatchKMeans):TensorOf[float64] = m.core.miniBatchCenters
proc miniBatchMasses*(m:WeightedMiniBatchKMeans):seq[float64] =
  result=newSeq[float64](m.mass.len)
  for j in 0..<result.len: result[j]=m.mass[j]+m.massCorrection[j]
proc miniBatchMass*(m:WeightedMiniBatchKMeans):float64 =
  var correction:float64
  for j in 0..<m.mass.len: accumulate(result,correction,m.mass[j]+m.massCorrection[j])
  result+=correction

proc centerFromMass(s,c,mass:float64):float64 {.inline.} =
  # The mathematical mean is in the Float32 training-data domain; clamp
  # only possible FP64 rounding at its representable extreme.
  clamp((s+c)/mass,-MaxF32,MaxF32)

proc weightedDistanceAdd(sum,feature,center:float64):float64 {.noinline.} =
  # Keep the same ordered arithmetic for both layouts. Do not subtract norms:
  # nearly equal large vectors would lose their small squared distance.
  let delta=feature-center
  sum+delta*delta

proc weightedDenseAssignments(m:MiniBatchKMeans;a:Tensor;labels:var seq[int];distances:var seq[float64]) =
  let n=a.shape[0]; let d=m.miniBatchWidth; let k=m.counts.len
  labels=newSeq[int](n); distances=newSeq[float64](n)
  if n==0: return
  let p=a.basePtr; let c=m.centers.basePtr
  let ids=cast[ptr UncheckedArray[int]](addr labels[0])
  let ds=cast[ptr UncheckedArray[float64]](addr distances[0])
  parallelForWork(n,float64(n)*float64(k)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      var best=Inf
      for j in 0..<k:
        var dist=0.0
        for f in 0..<d:
          dist=weightedDistanceAdd(dist,float64(p[i*d+f]),c[j*d+f])
        if dist<best:
          best=dist
          ids[i]=j
      ds[i]=best)
  for v in distances: require(finiteNumber(v),"nonfinite weighted mini-batch distance")

proc weightedSparseAssignments(m:MiniBatchKMeans;x:CsrMatrix;rows:openArray[int];
  start,n:int;labels:var seq[int];distances:var seq[float64]) =
  let d=m.miniBatchWidth; let k=m.counts.len
  labels=newSeq[int](n); distances=newSeq[float64](n)
  if n==0: return
  let centers=m.centers.basePtr
  let ids=cast[ptr UncheckedArray[int]](addr labels[0])
  let ds=cast[ptr UncheckedArray[float64]](addr distances[0])
  let indexed=rows.len!=0
  let indices=if indexed: cast[ptr UncheckedArray[int]](unsafeAddr rows[0]) else: nil
  # Precompute the all-zero row once, then use disjoint output ranges.
  # The source matrix, row index view and centers remain immutable until
  # parallelForWork returns; each worker preserves the exact coordinate order.
  var zeroCount=0
  for i in 0..<n:
    let row=if indexed: start+indices[i] else: start+i
    if x.rowStart(row)==x.rowEnd(row): inc zeroCount
  var zeroBest=Inf
  var zeroLabel=0
  if zeroCount>0:
    for j in 0..<k:
      var dist=0.0
      for f in 0..<d:
        dist=weightedDistanceAdd(dist,0.0,centers[j*d+f])
      if dist<zeroBest:
        zeroBest=dist
        zeroLabel=j
  let cachedBest=zeroBest; let cachedLabel=zeroLabel
  parallelForWork(n,float64(n-zeroCount)*float64(k)*float64(d),proc(first,last:int) {.gcsafe.} =
    for i in first..<last:
      let row=if indexed: start+indices[i] else: start+i
      let lo=x.rowStart(row); let hi=x.rowEnd(row)
      if lo==hi:
        ids[i]=cachedLabel; ds[i]=cachedBest
        continue
      var best=Inf
      for j in 0..<k:
        var dist=0.0
        var f=0
        let off=j*d
        for t in lo..<hi:
          let col=x.columnAt(t)
          while f<col:
            dist=weightedDistanceAdd(dist,0.0,centers[off+f])
            inc f
          dist=weightedDistanceAdd(dist,float64(x.valueAt(t)),centers[off+col])
          f=col+1
        while f<d:
          dist=weightedDistanceAdd(dist,0.0,centers[off+f])
          inc f
        if dist<best:
          best=dist
          ids[i]=j
      ds[i]=best)
  for v in distances: require(finiteNumber(v),"nonfinite sparse mini-batch distance")

proc sparseClusterWork(n,nnz,d,k,batches:float64):float64 =
  # Exact ordered distances visit implicit zeros. Accumulation is sparse.
  n*k*d+2*nnz+4*batches*k*d+16*n

proc weightedClusterStep[X:Tensor|CsrMatrix](m:var WeightedMiniBatchKMeans;x:X;
  sampleWeight:Tensor;start,n,maxWork,maxBytes:int) =
  let d=m.miniBatchWidth; let k=m.core.counts.len
  let nf=float64(n); let df=float64(d); let kf=float64(k)
  when X is CsrMatrix:
    let nnz=x.rowEnd(start+n-1)-x.rowStart(start)
    bounded(sparseClusterWork(nf,float64(nnz),df,kf,1),
      nf*96+24*kf*df+64*kf,maxWork,maxBytes)
  else:
    bounded(nf*(kf+5)*df+3*kf*df,
      nf*(8*df+64)+24*kf*df+64*kf,maxWork,maxBytes)
    let a=finiteInput(x)
  let raw=checkedSampleWeights(sampleWeight,n,true)
  if raw.total==0: return
  when X is CsrMatrix:
    let active=activeRows(raw.values)
  else:
    let active=activeBatch(a,raw.values)
  let count=active.rows.len
  checkCounter(m.core.updates,m.core.samples,count)
  var labels:seq[int]; var distances:seq[float64]
  when X is CsrMatrix:
    m.core.weightedSparseAssignments(x,active.rows,start,count,labels,distances)
  else:
    m.core.weightedDenseAssignments(active.x,labels,distances)
  var counts=m.core.counts
  var masses=m.mass; var corrections=m.massCorrection
  for i,j in labels:
    inc counts[j]
    accumulate(masses[j],corrections[j],active.w[i])
  for j in 0..<k:
    require(validMass(masses[j],corrections[j],counts[j]),"weighted mini-batch mass overflow")
  let next=m.core.miniBatchCenters
  let sums=emptyOf[float64](next.shape); sums.copyInto(m.sums)
  let comps=emptyOf[float64](next.shape); comps.copyInto(m.sumCorrection)
  let cp=next.basePtr; let sp=sums.basePtr; let ep=comps.basePtr
  when X is CsrMatrix:
    # Each coordinate sees nonzero contributions in original row order.
    # Implicit zeros still contribute to cluster mass and hence the mean.
    for i,j in labels:
      let row=start+active.rows[i]
      for t in x.rowStart(row)..<x.rowEnd(row):
        let pos=j*d+x.columnAt(t)
        weightedGradientAdd(sp[pos],ep[pos],float64(x.valueAt(t)),active.w[i])
    for j in 0..<k:
      if counts[j]>m.core.counts[j]:
        let mass=masses[j]+corrections[j]
        for f in 0..<d:
          let pos=j*d+f
          cp[pos]=centerFromMass(sp[pos],ep[pos],mass)
  else:
    var offsets=newSeq[int](k+1); var rows=newSeq[int](count)
    var cursor=newSeq[int](k)
    for j in labels: inc offsets[j+1]
    for j in 0..<k:
      offsets[j+1]+=offsets[j]; cursor[j]=offsets[j]
    for i,j in labels: rows[cursor[j]]=i; inc cursor[j]
    let xp=active.x.basePtr
    let op=cast[ptr UncheckedArray[int]](addr offsets[0])
    let rp=cast[ptr UncheckedArray[int]](addr rows[0])
    let wp=cast[ptr UncheckedArray[float64]](unsafeAddr active.w[0])
    let mp=cast[ptr UncheckedArray[float64]](addr masses[0])
    let mc=cast[ptr UncheckedArray[float64]](addr corrections[0])
    parallelForWork(next.numel,float64(count)*df,proc(lo,hi:int) {.gcsafe.} =
      for t in lo..<hi:
        let j=t div d; let f=t mod d
        if op[j]<op[j+1]:
          var s=sp[t]; var e=ep[t]
          for ri in op[j]..<op[j+1]:
            let i=rp[ri]
            weightedGradientAdd(s,e,float64(xp[i*d+f]),wp[i])
          sp[t]=s; ep[t]=e
          cp[t]=centerFromMass(s,e,mp[j]+mc[j]))
  for i in 0..<next.numel:
    require(finiteNumber(sp[i]) and finiteNumber(ep[i]) and finiteNumber(sp[i]+ep[i]) and
      finiteNumber(cp[i]),"nonfinite weighted mini-batch update")
  m.core.centers=next; m.core.counts=counts
  m.sums=sums; m.sumCorrection=comps
  m.mass=masses; m.massCorrection=corrections
  inc m.core.updates; m.core.samples+=count

proc partialFitMiniBatchKMeans*(m:var WeightedMiniBatchKMeans;x,sampleWeight:Tensor;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes) =
  m.weightedClusterStep(x,sampleWeight,0,dimensions(x,m.miniBatchWidth),maxWork,maxBytes)

proc partialFitMiniBatchKMeans*(m:var WeightedMiniBatchKMeans;x:CsrMatrix;sampleWeight:Tensor;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes) =
  require(x.rows>0 and m.miniBatchWidth>0 and x.cols==m.miniBatchWidth,"invalid sparse mini-batch features")
  m.weightedClusterStep(x,sampleWeight,0,x.rows,maxWork,maxBytes)

proc weightedClusterQuery(m:WeightedMiniBatchKMeans;x:Tensor;maxWork,maxBytes:int;
  labels:var seq[int];distances:var seq[float64]) =
  let n=dimensions(x,m.miniBatchWidth,true)
  let nf=float64(n); let df=float64(m.miniBatchWidth); let kf=float64(m.mass.len)
  bounded(nf*df*(kf+1),nf*(4*df+16),maxWork,maxBytes)
  m.core.weightedDenseAssignments(finiteInput(x),labels,distances)

proc weightedClusterQuery(m:WeightedMiniBatchKMeans;x:CsrMatrix;maxWork,maxBytes:int;
  labels:var seq[int];distances:var seq[float64]) =
  require(m.miniBatchWidth>0 and x.cols==m.miniBatchWidth,"invalid sparse mini-batch query")
  let n=float64(x.rows); let d=float64(x.cols); let k=float64(m.mass.len)
  bounded(n*(k*d+4),n*16,maxWork,maxBytes)
  m.core.weightedSparseAssignments(x,[],0,x.rows,labels,distances)

proc predictMiniBatchKMeans*(m:WeightedMiniBatchKMeans;x:Tensor;maxWork=DefaultOnlineWork;
  maxBytes=DefaultOnlineBytes):seq[int] =
  var ds:seq[float64]
  m.weightedClusterQuery(x,maxWork,maxBytes,result,ds)

proc predictMiniBatchKMeans*(m:WeightedMiniBatchKMeans;x:CsrMatrix;maxWork=DefaultOnlineWork;
  maxBytes=DefaultOnlineBytes):seq[int] =
  var ds:seq[float64]
  m.weightedClusterQuery(x,maxWork,maxBytes,result,ds)

proc miniBatchInertia*(m:WeightedMiniBatchKMeans;x,sampleWeight:Tensor;maxWork=DefaultOnlineWork;
  maxBytes=DefaultOnlineBytes):float64 =
  let n=dimensions(x,m.miniBatchWidth)
  let nf=float64(n); let df=float64(m.miniBatchWidth); let kf=float64(m.mass.len)
  bounded(nf*df*(kf+1)+nf,nf*(4*df+32),maxWork,maxBytes)
  let raw=checkedSampleWeights(sampleWeight,n,true)
  var ids:seq[int]; var ds:seq[float64]
  m.weightedClusterQuery(x,maxWork,maxBytes,ids,ds)
  var correction:float64
  for i,v in ds: weightedGradientAdd(result,correction,raw.values[i],v)
  result+=correction

proc miniBatchInertia*(m:WeightedMiniBatchKMeans;x:CsrMatrix;sampleWeight:Tensor;maxWork=DefaultOnlineWork;
  maxBytes=DefaultOnlineBytes):float64 =
  require(x.rows>0 and m.miniBatchWidth>0 and x.cols==m.miniBatchWidth,"invalid sparse mini-batch inertia")
  let n=float64(x.rows); let d=float64(x.cols); let k=float64(m.mass.len)
  bounded(n*(k*d+5),n*32,maxWork,maxBytes)
  let raw=checkedSampleWeights(sampleWeight,x.rows,true)
  var ids:seq[int]; var ds:seq[float64]
  m.weightedClusterQuery(x,maxWork,maxBytes,ids,ds)
  var correction:float64
  for i,v in ds: weightedGradientAdd(result,correction,raw.values[i],v)
  result+=correction

proc pickWeightedRow(r:Rng;p:openArray[float64]):int =
  var total=0.0
  for w in p: total+=w
  require(total>0,"not enough positive rows for weighted mini-batch initialization")
  let bits=(uint64(r.nextU32 shr 5) shl 26) or uint64(r.nextU32 shr 6)
  var u=float64(bits)*(1.0/9007199254740992.0)*total
  result= -1
  for i,v in p:
    if v>0:
      result=i
      if u<v: return
      u-=v

proc fitWeightedMiniBatchKMeans*(x,sampleWeight:Tensor;k:int;batchSize=256;epochs=1;seed=0'u64;
  maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):WeightedMiniBatchKMeans =
  require(x!=nil and x.shape.len==2 and k>0 and k<=x.shape[0] and x.shape[1]>0 and
    k<=MaxOnlineParameters div x.shape[1] and batchSize>0 and epochs>0,"invalid weighted mini-batch fit")
  let n=x.shape[0]; let d=x.shape[1]
  let nf=float64(n); let df=float64(d); let kf=float64(k)
  bounded(float64(epochs)*(nf*(kf+5)*df+3*kf*df*float64((n-1) div batchSize+1))+nf*kf,
    nf*16+32*kf*df+64*kf,maxWork,maxBytes)
  var raw=checkedSampleWeights(sampleWeight,n).values
  var positive=0
  for w in raw:
    if w>0: inc positive
  require(k<=positive,"k exceeds positive-weight rows")
  let r=newRng(seed)
  let initial=empty([k,d])
  for j in 0..<k:
    let pick=pickWeightedRow(r,raw)
    raw[pick]=0
    for f in 0..<d:
      let v=x[pick,f]
      # Canonical CSR cannot preserve the sign of a zero feature.
      initial.basePtr[j*d+f]=if v==0: 0'f32 else: v
  result=newWeightedMiniBatchKMeans(initial)
  # Release the selection scratch before training; every batch validates its
  # full contents, including zero-weight rows.
  raw= @[]
  for e in 0..<epochs:
    var start=0
    while start<n:
      let stop=start+min(batchSize,n-start)
      result.partialFitMiniBatchKMeans(x.slice(0,start,stop),
        sampleWeight.slice(0,start,stop),maxWork,maxBytes)
      start=stop

proc fitWeightedMiniBatchKMeans*(x:CsrMatrix;sampleWeight:Tensor;k:int;batchSize=256;
  epochs=1;seed=0'u64;maxWork=DefaultOnlineWork;maxBytes=DefaultOnlineBytes):WeightedMiniBatchKMeans =
  let n=x.rows; let d=x.cols
  require(k>0 and k<=n and d>0 and k<=MaxOnlineParameters div d and
    batchSize>0 and epochs>0,"invalid sparse weighted mini-batch fit")
  let nf=float64(n); let df=float64(d); let kf=float64(k)
  let batches=float64(1+(n-1) div batchSize)
  bounded(float64(epochs)*sparseClusterWork(nf,float64(x.nnz),df,kf,batches)+nf*kf+kf*df,
    nf*16+32*kf*df+64*kf,maxWork,maxBytes)
  var raw=checkedSampleWeights(sampleWeight,n).values
  var positive=0
  for w in raw:
    if w>0: inc positive
  require(k<=positive,"k exceeds positive-weight rows")
  let r=newRng(seed)
  let initial=zeros([k,d])
  for j in 0..<k:
    let pick=pickWeightedRow(r,raw)
    raw[pick]=0
    for t in x.rowStart(pick)..<x.rowEnd(pick):
      initial.basePtr[j*d+x.columnAt(t)]=x.valueAt(t)
  result=newWeightedMiniBatchKMeans(initial)
  raw= @[]
  for e in 0..<epochs:
    var start=0
    while start<n:
      let stop=start+min(batchSize,n-start)
      result.weightedClusterStep(x,sampleWeight.slice(0,start,stop),start,stop-start,maxWork,maxBytes)
      start=stop

proc checkState(m:WeightedOnlineLinear) =
  m.core.checkState()
  require(validMass(m.mass,m.massCorrection,m.core.samples),"invalid weighted online mass")

proc checkState(m:WeightedMiniBatchKMeans) =
  m.core.checkState()
  let k=m.core.counts.len; let d=m.miniBatchWidth
  require(m.mass.len==k and m.massCorrection.len==k and m.sums!=nil and m.sumCorrection!=nil and
    m.sums.shape==m.core.centers.shape and m.sumCorrection.shape==m.core.centers.shape,
    "invalid weighted mini-batch state shape")
  for j in 0..<k:
    require(validMass(m.mass[j],m.massCorrection[j],m.core.counts[j]),"invalid weighted mini-batch mass")
    let mass=m.mass[j]+m.massCorrection[j]
    for f in 0..<d:
      let t=j*d+f
      let s=m.sums.basePtr[t]; let c=m.sumCorrection.basePtr[t]
      require(finiteNumber(s) and finiteNumber(c) and finiteNumber(s+c),"invalid weighted mini-batch sum")
      if mass==0:
        require(s==0 and c==0,"nonzero empty-cluster sum")
      else:
        require(abs(s)<=mass*MaxF32*(1+1e-12) and abs(c)<=mass*MaxF32*(1+1e-12) and
          abs(s+c)<=mass*MaxF32*(1+1e-12) and
          m.core.centers.basePtr[t]==centerFromMass(s,c,mass),"inconsistent weighted mini-batch center")

proc encodeClassicPayload*(w:var ClassicWriter;m:WeightedOnlineLinear) =
  m.checkState()
  w.encodeClassicPayload(m.core)
  w.putF64(m.mass); w.putF64(m.massCorrection)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[WeightedOnlineLinear]):WeightedOnlineLinear =
  result.core=r.decodeClassicPayload(OnlineLinear)
  result.mass=r.getF64(); result.massCorrection=r.getF64()
  result.checkState()

proc encodeClassicPayload*(w:var ClassicWriter;m:WeightedMiniBatchKMeans) =
  m.checkState()
  w.encodeClassicPayload(m.core)
  w.putSeq64(m.mass); w.putSeq64(m.massCorrection)
  w.putTensor(m.sums); w.putTensor(m.sumCorrection)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[WeightedMiniBatchKMeans]):WeightedMiniBatchKMeans =
  result.core=r.decodeClassicPayload(MiniBatchKMeans)
  result.mass=r.getSeq64(); result.massCorrection=r.getSeq64()
  result.sums=r.getTensor(float64); result.sumCorrection=r.getTensor(float64)
  result.checkState()
