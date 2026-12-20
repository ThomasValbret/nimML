## Stateful mini-batch learning with owned FP64 state and deterministic reductions.
import std/[math,algorithm,sets]
import ../core/[alloc,tensor]
import ../data/[class_labels,rng]
import ../parallel/pool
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

proc onlineProbabilities*(m:OnlineLinear;x:Tensor;maxWork=DefaultOnlineWork;
                          maxBytes=DefaultOnlineBytes):Tensor =
  require(m.classes.len>=2,"online probabilities require a classifier")
  let s=queryScores(m,x,maxWork,maxBytes)
  softmaxInPlace(s)
  result=empty(s.shape)
  for i in 0..<s.numel: result.basePtr[i]=Scalar(s.basePtr[i])

proc onlinePredict*(m:OnlineLinear;x:Tensor;maxWork=DefaultOnlineWork;
                    maxBytes=DefaultOnlineBytes):Tensor =
  let s=queryScores(m,x,maxWork,maxBytes)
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
