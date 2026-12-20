## Unsupervised anomaly scores: greater means more anomalous.
## Isolation Forest uses deterministic independent PCG streams per tree.
## LOF uses exact FP64 Euclidean k-neighbors, without a dense distance matrix.
import std/[math,algorithm,tables,heapqueue]
import ../core/[alloc,tensor]
import ../data/rng
import ../parallel/pool
import ./[clustering,persist_codec]

type
  IsolationNode = object
    feature,left,right,size:int
    split:float64
  IsolationForest* = object
    width,samples,depthLimit:int
    trees:seq[seq[IsolationNode]]
    correction:seq[float64]
  LocalOutlierFactor* = object
    data:Tensor
    k:int
    kDistances,densities,training:seq[float64]
  Neighbor = object
    distance:float64
    row:int

proc anomalyThreshold*(scores:openArray[float64];contamination:float64):float64 =
  ## Linear empirical (1-contamination) quantile of calibration scores.
  ## Ties are not split, so predicted contamination need not match exactly.
  if scores.len==0 or not finiteNumber(contamination) or contamination<=0 or contamination>=1:
    raise newException(ValueError,"invalid anomaly calibration")
  var sorted= @scores
  for s in sorted:
    if not finiteNumber(s): raise newException(ValueError,"nonfinite anomaly score")
  sorted.sort()
  let rank=(1-contamination)*float64(sorted.high)
  let lo=int(floor(rank)); let hi=int(ceil(rank))
  let alpha=rank-float64(lo)
  # Convex combination avoids overflow for opposite-sign large scores.
  (1-alpha)*sorted[lo]+alpha*sorted[hi]

proc anomalyFlags*(scores:openArray[float64];threshold:float64):seq[bool] =
  if not finiteNumber(threshold): raise newException(ValueError,"nonfinite threshold")
  result=newSeq[bool](scores.len)
  for i,s in scores:
    if not finiteNumber(s): raise newException(ValueError,"nonfinite anomaly score")
    result[i]=s>threshold

proc correctionTable(samples:int):seq[float64] =
  ## Exact harmonic correction c(n) = 2H(n-1) - 2(n-1)/n.
  result=newSeq[float64](samples+1)
  var harmonic=0.0
  for n in 2..samples:
    harmonic+=1/float64(n-1)
    result[n]=2*harmonic-2*float64(n-1)/float64(n)

proc ceilLog2(n:int):int =
  var m=n-1
  while m>0: inc result; m=m shr 1

proc sampleRows(n,m:int;r:Rng):seq[int] =
  ## Partial Fisher-Yates with O(m) sparse swaps; no O(n) perm per tree.
  var swaps=initTable[int,int]()
  result=newSeq[int](m)
  for i in 0..<m:
    let j=i+r.choice(n-i)
    result[i]=swaps.getOrDefault(j,j)
    swaps[j]=swaps.getOrDefault(i,i)

proc grow(nodes:var seq[IsolationNode]; rows:var seq[int];p:ptr UncheckedArray[Scalar];
          d,lo,hi,depth,limit:int;r:Rng):int =
  result=nodes.len
  nodes.add IsolationNode(feature: -1,left: -1,right: -1,size:hi-lo)
  if hi-lo<=1 or depth>=limit: return
  var feature= -1
  var lower,upper:float64
  var seen=0
  # Uniformly choose among nonconstant coordinates via reservoir sampling.
  for f in 0..<d:
    var mn=float64(p[rows[lo]*d+f]); var mx=mn
    for i in lo+1..<hi:
      let v=float64(p[rows[i]*d+f])
      mn=min(mn,v); mx=max(mx,v)
    if mn<mx:
      inc seen
      if r.choice(seen)==0: feature=f; lower=mn; upper=mx
  if feature<0: return
  var split=lower+(upper-lower)*float64(r.nextF32())
  # For adjacent very large F32 inputs, FP64 interpolation still lies below
  # upper except for rounding; ensure the strict upper endpoint.
  if split>=upper: split=lower
  var mid=lo
  for i in lo..<hi:
    if float64(p[rows[i]*d+feature])<=split:
      swap(rows[i],rows[mid]); inc mid
  # By construction min <= split < max; both branches nonempty.
  let left=grow(nodes,rows,p,d,lo,mid,depth+1,limit,r)
  let right=grow(nodes,rows,p,d,mid,hi,depth+1,limit,r)
  nodes[result]=IsolationNode(feature:feature,left:left,right:right,size:hi-lo,split:split)

proc fitIsolationForest*(x:Tensor;nTrees=100;maxSamples=256;seed=0'u64;
                         maxNodes=1_000_000;maxFitWork=500_000_000):IsolationForest =
  let t=finiteMatrix(x); let n=t.shape[0]; let d=t.shape[1]
  if n<2 or nTrees<1 or maxSamples<2 or maxNodes<1 or maxFitWork<1 or
     uint64(n)>uint64(high(uint32)) or uint64(d)>uint64(high(uint32)):
    raise newException(ValueError,"invalid isolation forest parameters")
  let samples=min(n,maxSamples)
  if samples>1_000_000 or samples>(high(int) div 2): raise newException(ValueError,"sample budget exceeded")
  let depth=ceilLog2(samples)
  let nodes=2*samples-1
  let work=float64(nTrees)*float64(samples)*float64(d)*float64(depth+1)
  if nTrees>maxNodes div nodes or work>float64(maxFitWork):
    raise newException(ValueError,"isolation forest fit budget exceeded")
  result=IsolationForest(width:d,samples:samples,depthLimit:depth,
                         trees:newSeq[seq[IsolationNode]](nTrees),correction:correctionTable(samples))
  let trees=cast[ptr UncheckedArray[seq[IsolationNode]]](addr result.trees[0])
  let p=t.basePtr
  # Generate each seed in fixed order independently of worker scheduling.
  var seeds=newSeq[uint64](nTrees)
  let rng=newRng(seed)
  for i in 0..<nTrees: seeds[i]=uint64(rng.nextU32()) or (uint64(rng.nextU32()) shl 32)
  let ps=cast[ptr UncheckedArray[uint64]](addr seeds[0])
  parallelForWork(nTrees,work,proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      let r=newRng(ps[i])
      var rows=sampleRows(n,samples,r)
      var tree=newSeqOfCap[IsolationNode](nodes)
      discard grow(tree,rows,p,d,0,samples,0,depth,r)
      trees[i]=move(tree))

proc isolationScores*(m:IsolationForest;x:Tensor;maxWork=100_000_000):seq[float64] =
  let t=finiteMatrix(x,true)
  if m.width<=0 or t.shape[1]!=m.width or m.trees.len==0 or maxWork<0:
    raise newException(ValueError,"invalid isolation forest or query")
  let n=t.shape[0]; let d=m.width; let p=t.basePtr
  let count=m.trees.len; let depth=m.depthLimit
  let work=float64(n)*float64(count)*float64(depth+1)
  if work>float64(maxWork): raise newException(ValueError,"isolation forest score budget exceeded")
  result=newSeq[float64](n)
  if n==0: return
  let outp=cast[ptr UncheckedArray[float64]](addr result[0])
  let trees=cast[ptr UncheckedArray[seq[IsolationNode]]](unsafeAddr m.trees[0])
  let corr=cast[ptr UncheckedArray[float64]](unsafeAddr m.correction[0])
  let norm=float64(count)*m.correction[m.samples]
  parallelForWork(n,work,proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      var length=0.0
      for j in 0..<count:
        var idx=0; var steps=0
        while trees[j][idx].feature>=0:
          let node=trees[j][idx]
          idx=if float64(p[i*d+node.feature])<=node.split: node.left else: node.right
          inc steps
        length+=float64(steps)+corr[trees[j][idx].size]
      outp[i]=pow(2.0,-length/norm))

# Reversed ordering: heap top is the farthest, ties by descending row.
proc `<`(a,b:Neighbor):bool =
  a.distance>b.distance or (a.distance==b.distance and a.row>b.row)
proc nearer(a,b:Neighbor):bool {.inline.} =
  a.distance<b.distance or (a.distance==b.distance and a.row<b.row)

proc neighbors(a,b:ptr UncheckedArray[Scalar];i,n,d,k,exclude:int):seq[Neighbor] =
  var heap=initHeapQueue[Neighbor]()
  for j in 0..<n:
    if j==exclude: continue
    let dist=squaredDistance(a,b,i,j,d)
    let candidate=Neighbor(distance:dist,row:j)
    if heap.len<k: heap.push(candidate)
    elif candidate.nearer(heap[0]): discard heap.replace(candidate)
  result=newSeq[Neighbor](k)
  for j in countdown(k-1,0):
    let item=heap.pop()
    result[j]=Neighbor(distance:sqrt(item.distance),row:item.row)

proc fitLocalOutlierFactor*(x:Tensor;k=20;maxDistancePairs=DefaultDistancePairs;
                            maxNeighborBytes=64*1024*1024):LocalOutlierFactor =
  let t=finiteMatrix(x); let n=t.shape[0]; let d=t.shape[1]
  if k<1 or k>=n or maxNeighborBytes<0 or n>maxNeighborBytes div sizeof(Neighbor) div k:
    raise newException(ValueError,"invalid LOF neighbors or memory budget")
  checkDistanceBudget(n,n,maxDistancePairs)
  result=LocalOutlierFactor(k:k,data:empty(t.shape),kDistances:newSeq[float64](n),
                            densities:newSeq[float64](n),training:newSeq[float64](n))
  result.data.copyInto(t)
  let p=result.data.basePtr
  var table=newSeq[Neighbor](n*k)
  let pt=cast[ptr UncheckedArray[Neighbor]](addr table[0])
  let pk=cast[ptr UncheckedArray[float64]](addr result.kDistances[0])
  let pl=cast[ptr UncheckedArray[float64]](addr result.densities[0])
  let po=cast[ptr UncheckedArray[float64]](addr result.training[0])
  parallelForWork(n,float64(n)*float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      let hits=neighbors(p,p,i,n,d,k,i)
      for j,h in hits: pt[i*k+j]=h
      pk[i]=hits[k-1].distance)
  parallelForWork(n,float64(n)*float64(k),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      var sum=0.0
      for j in 0..<k:
        let h=pt[i*k+j]
        sum+=max(h.distance,pk[h.row])
      pl[i]=1/(sum/float64(k)+1e-10))
  parallelForWork(n,float64(n)*float64(k),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      var sum=0.0
      for j in 0..<k: sum+=pl[pt[i*k+j].row]/pl[i]
      po[i]=sum/float64(k))

proc lofTrainingScores*(m:LocalOutlierFactor):seq[float64] = m.training

proc lofScores*(m:LocalOutlierFactor;x:Tensor;maxDistancePairs=DefaultDistancePairs):seq[float64] =
  ## Novelty scoring: all fitted rows, no assumed correspondence with queries.
  ## Use lofTrainingScores for the self-excluding training definition.
  let t=finiteMatrix(x,true)
  if m.data==nil or m.k<1 or t.shape[1]!=m.data.shape[1]:
    raise newException(ValueError,"invalid LOF model or query")
  let n=t.shape[0]; let d=t.shape[1]; let count=m.data.shape[0]; let k=m.k
  checkDistanceBudget(n,count,maxDistancePairs)
  result=newSeq[float64](n)
  if n==0: return
  let a=t.basePtr; let b=m.data.basePtr
  let pk=cast[ptr UncheckedArray[float64]](unsafeAddr m.kDistances[0])
  let pl=cast[ptr UncheckedArray[float64]](unsafeAddr m.densities[0])
  let po=cast[ptr UncheckedArray[float64]](addr result[0])
  parallelForWork(n,float64(n)*float64(count)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      let hits=neighbors(a,b,i,count,d,k,-1)
      var reach=0.0; var density=0.0
      for h in hits:
        reach+=max(h.distance,pk[h.row])
        density+=pl[h.row]
      po[i]=(density/float64(k))*(reach/float64(k)+1e-10))

# Whitelisted typed persistence. Validate preorder tree, depth and subtree sizes.
proc visitIsolation(tree:openArray[IsolationNode];i,depth,limit,width,samples:int):int =
  codecCheck(i>=0 and i<tree.len and depth<=limit,"invalid isolation topology")
  let node=tree[i]
  codecCheck(node.size>=1 and node.size<=samples and finiteNumber(node.split),"invalid isolation node")
  if node.feature== -1:
    codecCheck(node.left== -1 and node.right== -1 and node.split==0,"invalid isolation leaf")
    return i+1
  codecCheck(node.feature>=0 and node.feature<width and depth<limit and
             node.size>=2 and node.left==i+1,"invalid isolation split")
  let next=visitIsolation(tree,node.left,depth+1,limit,width,samples)
  codecCheck(node.right==next and next<tree.len,"invalid isolation right child")
  let stop=visitIsolation(tree,next,depth+1,limit,width,samples)
  codecCheck(tree[node.left].size==node.size-tree[next].size,"invalid isolation subtree size")
  stop

proc validateIsolation(m:IsolationForest) =
  codecCheck(m.width>0 and m.samples>=2 and m.samples<=1_000_000 and
             m.depthLimit==ceilLog2(m.samples) and m.trees.len>0,"invalid isolation forest")
  for tree in m.trees:
    codecCheck(tree.len>0 and tree.len<=2*m.samples-1 and tree[0].size==m.samples,"invalid tree size")
    codecCheck(visitIsolation(tree,0,0,m.depthLimit,m.width,m.samples)==tree.len,"trailing isolation nodes")

proc encodeClassicPayload*(w:var ClassicWriter;m:IsolationForest) =
  validateIsolation(m)
  w.putInt(m.width); w.putInt(m.samples); w.putInt(m.depthLimit)
  w.putCount(m.trees.len)
  for tree in m.trees:
    w.putCount(tree.len)
    for node in tree:
      w.chargeNode()
      w.putInt(node.feature); w.putInt(node.left); w.putInt(node.right); w.putInt(node.size); w.putF64(node.split)

proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[IsolationForest]):IsolationForest =
  result.width=r.getInt(); result.samples=r.getInt(); result.depthLimit=r.getInt()
  codecCheck(result.samples>=2 and result.samples<=1_000_000,"invalid isolation samples")
  result.trees=newSeq[seq[IsolationNode]](r.getCount(8))
  for tree in result.trees.mitems:
    let count=r.getCount(40)
    codecCheck(count>=1 and count<=2*result.samples-1,"invalid isolation tree count")
    for j in 0..<count:
      r.chargeNode()
      tree.add IsolationNode(feature:r.getInt(),left:r.getInt(),right:r.getInt(),size:r.getInt(),split:r.getF64())
  validateIsolation(result)
  result.correction=correctionTable(result.samples)

proc validateLOF(m:LocalOutlierFactor) =
  discard matrixWidth(m.data)
  let n=m.data.shape[0]
  codecCheck(m.k>=1 and m.k<n and m.kDistances.len==n and m.densities.len==n and
             m.training.len==n,"invalid LOF dimensions")
  for i in 0..<n:
    codecCheck(finiteNumber(m.kDistances[i]) and m.kDistances[i]>=0 and
               finiteNumber(m.densities[i]) and m.densities[i]>0 and m.densities[i]<=1e10 and
               finiteNumber(m.training[i]) and m.training[i]>0,"invalid LOF statistic")

proc encodeClassicPayload*(w:var ClassicWriter;m:LocalOutlierFactor) =
  validateLOF(m)
  w.putInt(m.k); w.putTensor(m.data)
  w.putSeq64(m.kDistances); w.putSeq64(m.densities); w.putSeq64(m.training)

proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[LocalOutlierFactor]):LocalOutlierFactor =
  result.k=r.getInt(); result.data=r.getTensor(float32)
  result.kDistances=r.getSeq64(); result.densities=r.getSeq64(); result.training=r.getSeq64()
  validateLOF(result)
