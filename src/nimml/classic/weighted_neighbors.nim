## Dense weighted neighbors and Lloyd clustering, independent of legacy GEMM
## estimators. Float64 distances and reductions; no all-pairs distance matrix.
import std/[algorithm,math]
import ../core/[alloc,tensor]
import ../data/[sample_weights,class_labels,rng]
import ../parallel/pool
import ./persist_codec

type
  WeightedKNN* = object
    train, target: Tensor
    weight: seq[float64]
    ids, label: seq[int]
    neighbors: int
    classifier: bool
  WeightedKMeans* = object
    centers: TensorOf[float64]
    masses: seq[float64]
    objective: float64
    iterations: int
    stable: bool
  Neighbor = tuple[distance:float64,index:int]

proc finiteMatrix(x:Tensor;allowEmpty=false):Tensor =
  if x==nil or x.shape.len!=2 or x.shape[1]<=0 or
      (not allowEmpty and x.shape[0]<=0):
    raise newException(ValueError,"expected a nonempty feature matrix")
  result=x.contiguous
  for i in 0..<result.numel:
    if not finiteNumber(float64(result.basePtr[i])):
      raise newException(ValueError,"nonfinite feature")

proc activeRows(x:Tensor;w:openArray[float64]):tuple[x:Tensor,w:seq[float64],rows:seq[int]] =
  for i,v in w:
    if v>0: result.rows.add(i); result.w.add(v)
  let d=x.shape[1]
  result.x=empty([result.rows.len,d])
  for i,r in result.rows:
    for j in 0..<d: result.x.basePtr[i*d+j]=x.basePtr[r*d+j]

proc initKNN(x,y:Tensor;w:seq[float64];k:int;classification:bool):WeightedKNN =
  ## Input is the owned, strictly positive training subset.
  let n=x.shape[0]
  if k<1 or k>n or w.len!=n:
    raise newException(ValueError,"invalid weighted KNN neighbor count")
  result=WeightedKNN(train:x,target:y,weight:w,neighbors:k,classifier:classification)
  if classification:
    let classes=weightedClassRows(y,w,n)
    result.ids=classes.ids
    result.label=classes.index

proc fitWeightedKNN*(x,y,sampleWeight:Tensor;k:int;classify=true):WeightedKNN =
  ## Weights affect voting/averaging only, never geometric distance.
  ## Zero-mass rows are validated but excluded from the neighbor set.
  let a=finiteMatrix(x)
  let n=a.shape[0]
  if y==nil or y.shape.len notin [1,2] or y.shape[0]!=n or
      (y.shape.len==2 and y.shape[1]!=1):
    raise newException(ValueError,"weighted KNN expects scalar targets")
  let b=y.contiguous
  for i in 0..<n:
    let v=float64(b.basePtr[i])
    if not finiteNumber(v): raise newException(ValueError,"nonfinite target")
    if classify: discard checkedClassId(v)
  let raw=checkedSampleWeights(sampleWeight,n)
  let active=activeRows(a,raw.values)
  let t=empty([active.rows.len,1])
  for i,r in active.rows: t.basePtr[i]=b.basePtr[r]
  initKNN(active.x,t,active.w,k,classify)

proc weightedKNNWidth*(m:WeightedKNN):int =
  if m.train==nil: 0 else: m.train.shape[1]
proc weightedKNNClasses*(m:WeightedKNN):seq[int] = m.ids
proc weightedKNNCount*(m:WeightedKNN):int = m.weight.len
proc weightedKNNClassifier*(m:WeightedKNN):bool = m.classifier
proc weightedKNNNeighbors*(m:WeightedKNN):int = m.neighbors

proc dist2[A,B:float32|float64](a:ptr UncheckedArray[A];b:ptr UncheckedArray[B];d:int):float64 {.inline.} =
  for j in 0..<d:
    let delta=float64(a[j])-float64(b[j])
    result+=delta*delta

proc worse(a,b:Neighbor):bool {.inline.} =
  a.distance>b.distance or (a.distance==b.distance and a.index>b.index)

proc nearest(q,p:ptr UncheckedArray[Scalar];n,d,k:int;heap:var seq[Neighbor]) =
  heap.setLen(0)
  for i in 0..<n:
    let v=(dist2(q,offsetPtr(p,i*d),d),i)
    if heap.len<k:
      heap.add(v)
      var child=heap.high
      while child>0:
        let parent=(child-1) div 2
        if not worse(heap[child],heap[parent]): break
        swap(heap[child],heap[parent]); child=parent
    elif worse(heap[0],v):
      heap[0]=v
      var pos=0
      while pos<k div 2:
        var child=pos*2+1
        if child+1<k and worse(heap[child+1],heap[child]): inc child
        if not worse(heap[child],heap[pos]): break
        swap(heap[child],heap[pos]); pos=child
  heap.sort(proc(a,b:Neighbor):int =
    if a.distance==b.distance: cmp(a.index,b.index)
    else: cmp(a.distance,b.distance))

proc addAcc(s,c:var float64;v:float64) {.inline.} =
  # Neumaier compensated sum, including mixed-sign regression targets.
  let t=s+v
  if abs(s)>=abs(v): c+=(s-t)+v
  else: c+=(v-t)+s
  s=t

proc predictNeighbors(m:WeightedKNN;x:Tensor;probabilities:bool):Tensor =
  if m.train==nil or (probabilities and not m.classifier):
    raise newException(ValueError,"invalid weighted KNN prediction mode")
  let q=finiteMatrix(x,true)
  let d=m.weightedKNNWidth
  if q.shape[1]!=d: raise newException(ValueError,"weighted KNN width mismatch")
  let n=m.weight.len; let k=m.neighbors
  let width=if probabilities: m.ids.len else: 1
  result=zeros([q.shape[0],width])
  let qp=q.basePtr; let p=m.train.basePtr; let py=m.target.basePtr
  let outp=result.basePtr
  let pw=cast[ptr UncheckedArray[float64]](unsafeAddr m.weight[0])
  let classification=m.classifier
  let nClasses=m.ids.len
  let labels=if classification: cast[ptr UncheckedArray[int]](unsafeAddr m.label[0]) else: nil
  let ids=if classification: cast[ptr UncheckedArray[int]](unsafeAddr m.ids[0]) else: nil
  parallelForWork(q.shape[0],float64(q.shape[0])*float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    var heap:seq[Neighbor]
    var votes:seq[tuple[label:int,mass:float64]]
    for i in lo..<hi:
      nearest(offsetPtr(qp,i*d),p,n,d,k,heap)
      var total,tc:float64
      if classification:
        votes.setLen(k)
        for j,h in heap:
          votes[j]=(labels[h.index],pw[h.index])
          addAcc(total,tc,pw[h.index])
        votes.sort(proc(a,b:tuple[label:int,mass:float64]):int=cmp(a.label,b.label))
        var best=0; var bestMass= -1.0; var j=0
        while j<k:
          let label=votes[j].label
          var mass,mc:float64
          while j<k and votes[j].label==label:
            addAcc(mass,mc,votes[j].mass); inc j
          mass+=mc
          if mass>bestMass: best=label; bestMass=mass
          if probabilities: outp[i*nClasses+label]=Scalar(mass/(total+tc))
        if not probabilities: outp[i]=Scalar(ids[best])
      else:
        var num,nc:float64
        for h in heap:
          let w=pw[h.index]
          addAcc(total,tc,w)
          addAcc(num,nc,w*float64(py[h.index]))
        outp[i]=Scalar((num+nc)/(total+tc)))

proc predictWeightedKNN*(m:WeightedKNN;x:Tensor):Tensor =
  predictNeighbors(m,x,false)
proc predictWeightedKNNProba*(m:WeightedKNN;x:Tensor):Tensor =
  ## Sorted positive-mass class columns.
  predictNeighbors(m,x,true)

proc weightedPick(r:Rng;p:openArray[float64]):int =
  var total=0.0
  for v in p: total+=v
  if total<=0: return -1
  # 53 random bits, strictly below 1. Never select a zero-mass element.
  let bits=(uint64(r.nextU32 shr 5) shl 26) or uint64(r.nextU32 shr 6)
  var u=float64(bits)*(1.0/9007199254740992.0)*total
  result= -1
  for i,v in p:
    if v>0:
      result=i
      if u<v: return
      u-=v

proc assignRows(x:Tensor;c:TensorOf[float64];labels:var seq[int];dist:var seq[float64]) =
  let n=x.shape[0]; let d=x.shape[1]; let k=c.shape[0]
  labels.setLen(n); dist.setLen(n)
  if n==0: return
  let xp=x.basePtr; let cp=c.basePtr
  let lp=cast[ptr UncheckedArray[int]](addr labels[0])
  let dp=cast[ptr UncheckedArray[float64]](addr dist[0])
  parallelForWork(n,float64(n)*float64(k)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      let row=offsetPtr(xp,i*d)
      var best=0; var bv=dist2(row,cp,d)
      for j in 1..<k:
        let v=dist2(row,offsetPtr(cp,j*d),d)
        if v<bv: best=j; bv=v
      lp[i]=best; dp[i]=bv)

proc fitWeightedKMeans*(x,sampleWeight:Tensor;k:int;iters=50;rng:Rng=nil;
                        initialCenters:Tensor=nil):WeightedKMeans =
  ## Weighted k-means++ followed by deterministic Lloyd iterations.
  ## Empty clusters retain their previous center; convergence means stable
  ## assignments, not necessarily k nonempty distinct clusters.
  let a=finiteMatrix(x)
  let raw=checkedSampleWeights(sampleWeight,a.shape[0])
  let active=activeRows(a,raw.values)
  let train=active.x; let w=active.w
  let n=w.len; let d=a.shape[1]
  if k<1 or k>n or iters<1:
    raise newException(ValueError,"invalid weighted KMeans size or iterations")
  let centers=emptyOf[float64]([k,d])
  let cp=centers.basePtr; let xp=train.basePtr
  if initialCenters!=nil:
    let init=finiteMatrix(initialCenters)
    if init.shape!= @[k,d]: raise newException(ValueError,"initial center shape mismatch")
    for i in 0..<init.numel: cp[i]=float64(init.basePtr[i])
  else:
    let r=if rng==nil: globalRng() else: rng
    var p=w
    var chosen=newSeq[bool](n)
    var minD=newSeq[float64](n)
    let md=cast[ptr UncheckedArray[float64]](addr minD[0])
    for i in 0..<n: minD[i]=Inf
    for j in 0..<k:
      var pick=weightedPick(r,p)
      if pick<0:
        # All remaining distances are zero (duplicate observations).
        for i in 0..<n:
          if not chosen[i]: pick=i; break
      chosen[pick]=true
      for f in 0..<d: cp[j*d+f]=float64(xp[pick*d+f])
      if j+1<k:
        parallelForWork(n,float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
          for i in lo..<hi:
            md[i]=min(md[i],dist2(offsetPtr(xp,i*d),offsetPtr(cp,j*d),d)))
        for i in 0..<n:
          p[i]=if chosen[i]: 0.0 else: w[i]*minD[i]
  var previous,labels:seq[int]
  var distances:seq[float64]
  var offsets=newSeq[int](k+1)
  var rows=newSeq[int](n)
  var cursor=newSeq[int](k)
  var masses=newSeq[float64](k)
  var massCorrection=newSeq[float64](k)
  let op=cast[ptr UncheckedArray[int]](addr offsets[0])
  let rp=cast[ptr UncheckedArray[int]](addr rows[0])
  let mp=cast[ptr UncheckedArray[float64]](addr masses[0])
  let wp=cast[ptr UncheckedArray[float64]](unsafeAddr w[0])
  for step in 0..<iters:
    assignRows(train,centers,labels,distances)
    if labels==previous:
      result.stable=true
      break
    previous=labels
    inc result.iterations
    for i in 0..k: offsets[i]=0
    for i in 0..<k: masses[i]=0; massCorrection[i]=0
    for i,l in labels:
      inc offsets[l+1]; addAcc(masses[l],massCorrection[l],w[i])
    for j in 0..<k:
      offsets[j+1]+=offsets[j]; cursor[j]=offsets[j]; masses[j]+=massCorrection[j]
    for i,l in labels: rows[cursor[l]]=i; inc cursor[l]
    # One deterministic row-order reduction per centroid feature; parallel
    # across features/clusters, no per-worker full centroid replication.
    parallelForWork(k*d,float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
      for t in lo..<hi:
        let j=t div d; let f=t mod d
        if mp[j]>0:
          var sum,correction:float64
          var lowValue=Inf; var highValue=NegInf
          for s in op[j]..<op[j+1]:
            let i=rp[s]
            let v=float64(xp[i*d+f])
            lowValue=min(lowValue,v); highValue=max(highValue,v)
            addAcc(sum,correction,wp[i]*v)
          cp[t]=clamp((sum+correction)/mp[j],lowValue,highValue))
  # Recompute after the last update, including when the iteration cap hits.
  assignRows(train,centers,labels,distances)
  result.stable=labels==previous
  result.centers=centers
  result.masses=newSeq[float64](k)
  var correction:float64
  for j in 0..<k: massCorrection[j]=0
  for i,l in labels:
    addAcc(result.masses[l],massCorrection[l],w[i])
    addAcc(result.objective,correction,w[i]*distances[i])
  for j in 0..<k: result.masses[j]+=massCorrection[j]
  result.objective+=correction

proc weightedKMeansCenters*(m:WeightedKMeans):TensorOf[float64] =
  if m.centers==nil: raise newException(ValueError,"unfitted weighted KMeans")
  result=emptyOf[float64](m.centers.shape)
  result.copyInto(m.centers)
proc weightedKMeansMasses*(m:WeightedKMeans):seq[float64] = m.masses
proc weightedKMeansInertia*(m:WeightedKMeans):float64 = m.objective
proc weightedKMeansIterations*(m:WeightedKMeans):int = m.iterations
proc weightedKMeansConverged*(m:WeightedKMeans):bool = m.stable
proc predictWeightedKMeans*(m:WeightedKMeans;x:Tensor):seq[int] =
  let q=finiteMatrix(x,true)
  if m.centers==nil or q.shape[1]!=m.centers.shape[1]:
    raise newException(ValueError,"weighted KMeans width mismatch")
  var dist:seq[float64]
  assignRows(q,m.centers,result,dist)

proc encodeClassicPayload*(w:var ClassicWriter;m:WeightedKNN) =
  codecCheck(m.train!=nil,"unfitted weighted KNN")
  w.putInt(m.neighbors); w.putBool(m.classifier)
  w.putTensor(m.train); w.putTensor(m.target); w.putSeq64(m.weight)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[WeightedKNN]):WeightedKNN =
  let k=r.getInt(); let classification=r.getBool()
  let x=r.getTensor(float32); let y=r.getTensor(float32); let w=r.getSeq64()
  discard matrixWidth(x)
  checkedShape(y,[x.shape[0],1])
  codecCheck(w.len==x.shape[0] and k>=1 and k<=w.len,"invalid weighted KNN dimensions")
  for v in w: codecCheck(v>0 and v<=3.4028234663852886e38,"invalid weighted KNN mass")
  initKNN(x,y,w,k,classification)

proc encodeClassicPayload*(w:var ClassicWriter;m:WeightedKMeans) =
  codecCheck(m.centers!=nil,"unfitted weighted KMeans")
  w.putTensor(m.centers); w.putSeq64(m.masses); w.putF64(m.objective)
  w.putInt(m.iterations); w.putBool(m.stable)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[WeightedKMeans]):WeightedKMeans =
  let c=r.getTensor(float64); let masses=r.getSeq64()
  let objective=r.getF64(); let iterations=r.getInt(); let stable=r.getBool()
  discard matrixWidth(c)
  codecCheck(masses.len==c.shape[0] and objective>=0 and iterations>=1,
    "invalid weighted KMeans dimensions or diagnostics")
  for i in 0..<c.numel:
    codecCheck(abs(c.basePtr[i])<=3.40282346638529e38,"weighted KMeans center outside Float32 data domain")
  var total=0.0
  for v in masses:
    codecCheck(v>=0,"invalid weighted KMeans mass"); total+=v
  codecCheck(finiteNumber(total) and total>0,"invalid weighted KMeans total mass")
  WeightedKMeans(centers:c,masses:masses,objective:objective,iterations:iterations,stable:stable)
