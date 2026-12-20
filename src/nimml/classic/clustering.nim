## Exact Euclidean density and agglomerative clustering. Deterministic
## traversal/ties; direct FP64 distances avoid cancellation at large offsets.
import std/math
import ../core/[alloc,tensor]
import ../parallel/pool
import ./persist_codec

const DefaultDistancePairs* = 50_000_000

type
  DBSCAN* = object
    eps:float64
    minSamples,width,k:int
    assignments,cores:seq[int]
    coreData:Tensor
  Linkage* = enum
    linkageSingle,linkageComplete,linkageAverage,linkageWard
  ClusterMerge* = object
    left*,right*,size*:int
    distance*:float64
  Agglomerative* = object
    n:int
    methodKind:Linkage
    history:seq[ClusterMerge]

proc finiteMatrix*(x:Tensor;allowEmpty=false):Tensor =
  if x==nil or x.shape.len!=2 or x.shape[1]<=0 or
     (not allowEmpty and x.shape[0]<=0):
    raise newException(ValueError,"clustering requires a nonempty feature matrix")
  result=x.contiguous
  for i in 0..<result.numel:
    if not finiteNumber(float64(result.basePtr[i])):
      raise newException(ValueError,"clustering: nonfinite feature")

proc checkDistanceBudget*(n,m,budget:int) =
  if budget<0 or n<0 or m<0 or (m>0 and n>budget div m):
    raise newException(ValueError,"clustering distance-pair budget exceeded")

proc squaredDistance*(a,b:ptr UncheckedArray[Scalar];i,j,d:int):float64 {.inline.} =
  for f in 0..<d:
    let delta=float64(a[i*d+f])-float64(b[j*d+f])
    result+=delta*delta

proc labels*(m:DBSCAN):seq[int] = m.assignments
proc coreIndices*(m:DBSCAN):seq[int] = m.cores
proc clusterCount*(m:DBSCAN):int = m.k
proc sampleCount*(m:Agglomerative):int = m.n
proc linkage*(m:Agglomerative):Linkage = m.methodKind
proc merges*(m:Agglomerative):seq[ClusterMerge] = m.history

proc fitDBSCAN*(x:Tensor;eps:float64;minSamples=5;
                maxDistancePairs=DefaultDistancePairs):DBSCAN =
  ## Self counts as a neighbor. Border ties belong to the first expanded
  ## cluster in input order. Two scans at most, no quadratic adjacency cache.
  if not finiteNumber(eps) or eps<=0 or minSamples<1:
    raise newException(ValueError,"DBSCAN requires positive eps and minSamples")
  let t=finiteMatrix(x)
  let n=t.shape[0]; let d=t.shape[1]; let p=t.basePtr
  checkDistanceBudget(n,n,maxDistancePairs div 2)
  if maxDistancePairs<0: raise newException(ValueError,"invalid distance budget")
  let e2=eps*eps
  var isCore=newSeq[bool](n)
  let pc=cast[ptr UncheckedArray[bool]](addr isCore[0])
  parallelForWork(n,float64(n)*float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      var count=0
      for j in 0..<n:
        if squaredDistance(p,p,i,j,d)<=e2:
          inc count
          if count>=minSamples: break
      pc[i]=count>=minSamples)
  result=DBSCAN(eps:eps,minSamples:minSamples,width:d,assignments:newSeq[int](n))
  for i in 0..<n:
    result.assignments[i]= -1
    if isCore[i]: result.cores.add(i)
  var queue=newSeqOfCap[int](n)
  for i in 0..<n:
    if not isCore[i] or result.assignments[i]!= -1: continue
    let cluster=result.k
    inc result.k
    queue.setLen(0)
    queue.add(i)
    result.assignments[i]=cluster
    var next=0
    while next<queue.len:
      let row=queue[next]
      inc next
      for j in 0..<n:
        if result.assignments[j]== -1 and squaredDistance(p,p,row,j,d)<=e2:
          result.assignments[j]=cluster
          if isCore[j]: queue.add(j)
  result.coreData=empty([result.cores.len,d])
  for i,j in result.cores:
    for f in 0..<d: result.coreData.basePtr[i*d+f]=p[j*d+f]

proc predictDBSCAN*(m:DBSCAN;x:Tensor;maxDistancePairs=DefaultDistancePairs):seq[int] =
  ## Out-of-sample extension, not DBSCAN refitting: nearest fitted core
  ## within eps; ties use original row order, otherwise -1 (noise).
  let t=finiteMatrix(x,true)
  if m.width<=0 or m.coreData==nil or t.shape[1]!=m.width:
    raise newException(ValueError,"DBSCAN feature mismatch or unfitted model")
  let n=t.shape[0]; let d=m.width; let c=m.cores.len
  checkDistanceBudget(n,c,maxDistancePairs)
  result=newSeq[int](n)
  if n==0: return
  if c==0:
    for i in 0..<n: result[i]= -1
    return
  let p=t.basePtr; let q=m.coreData.basePtr; let e2=m.eps*m.eps
  let po=cast[ptr UncheckedArray[int]](addr result[0])
  let pi=cast[ptr UncheckedArray[int]](unsafeAddr m.cores[0])
  let pl=cast[ptr UncheckedArray[int]](unsafeAddr m.assignments[0])
  parallelForWork(n,float64(n)*float64(c)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      var best=e2
      var label= -1
      for j in 0..<c:
        let dist=squaredDistance(p,q,i,j,d)
        if dist<=e2 and (label== -1 or dist<best):
          best=dist
          label=pl[pi[j]]
      po[i]=label)

proc offset(i,j:int):int {.inline.} =
  let a=max(i,j); let b=min(i,j)
  # Divide before multiplying, avoiding overflow of 2*packed size.
  (if a mod 2==0: (a div 2)*(a-1) else: a*((a-1) div 2))+b

proc fitAgglomerative*(x:Tensor;linkage=linkageWard;maxSamples=1024;
                       maxDistanceBytes=64*1024*1024):Agglomerative =
  ## Exact global nearest pair; row minima cached between merges.
  ## Packed FP64 triangle: N*(N-1)/2 entries. Worst-case O(N^3) time.
  let t=finiteMatrix(x); let n=t.shape[0]; let d=t.shape[1]
  if maxSamples<1 or n>maxSamples or maxDistanceBytes<0 or n>high(int) div 2:
    raise newException(ValueError,"agglomerative sample/size budget exceeded")
  let a=if n mod 2==0: n div 2 else: n
  let b=if n mod 2==0: n-1 else: (n-1) div 2
  checkDistanceBudget(a,b,maxDistanceBytes div sizeof(float64))
  result=Agglomerative(n:n,methodKind:linkage)
  if n==1: return
  var distances=newSeq[float64](a*b)
  let px=t.basePtr
  let pd=cast[ptr UncheckedArray[float64]](addr distances[0])
  let ward=linkage==linkageWard
  parallelForWork(n,float64(n)*float64(n)*float64(d)/2,proc(lo,hi:int) {.gcsafe.} =
    for i in lo..<hi:
      for j in 0..<i:
        let sq=squaredDistance(px,px,i,j,d)
        pd[offset(i,j)]=if ward: sq else: sqrt(sq))
  var sizes=newSeq[int](n)
  var nodes=newSeq[int](n)
  var nearest=newSeq[int](n)
  for i in 0..<n: sizes[i]=1; nodes[i]=i
  template dist(i,j:int):float64 = distances[offset(i,j)]
  proc nearestTo(i:int):int =
    result= -1
    for j in 0..<n:
      if j!=i and sizes[j]>0 and (result<0 or dist(i,j)<dist(i,result)):
        result=j
  for i in 0..<n: nearest[i]=nearestTo(i)
  for step in 0..<n-1:
    var i= -1
    var j= -1
    for r in 0..<n:
      if sizes[r]==0 or nearest[r]<0: continue
      let u=min(r,nearest[r]); let v=max(r,nearest[r])
      if i<0 or dist(u,v)<dist(i,j) or
         (dist(u,v)==dist(i,j) and (u<i or (u==i and v<j))):
        i=u; j=v
    let dij=dist(i,j)
    let height=if ward: sqrt(dij) else: dij
    result.history.add(ClusterMerge(left:min(nodes[i],nodes[j]),right:max(nodes[i],nodes[j]),
      size:sizes[i]+sizes[j],distance:height))
    for k in 0..<n:
      if k==i or k==j or sizes[k]==0: continue
      let dik=dist(i,k); let djk=dist(j,k)
      distances[offset(i,k)]=case linkage
        of linkageSingle: min(dik,djk)
        of linkageComplete: max(dik,djk)
        of linkageAverage: (float64(sizes[i])*dik+float64(sizes[j])*djk)/float64(sizes[i]+sizes[j])
        of linkageWard:
          let ni=float64(sizes[i]); let nj=float64(sizes[j]); let nk=float64(sizes[k])
          # Mathematically monotone; clamp only roundoff below merged distance.
          max(dij,((ni+nk)*dik+(nj+nk)*djk-nk*dij)/(ni+nj+nk))
      # Average linkage is also monotone; avoid downward roundoff.
      if linkage==linkageAverage: distances[offset(i,k)]=max(dij,dist(i,k))
    sizes[i]+=sizes[j]; sizes[j]=0; nodes[i]=n+step
    nearest[j]= -1
    for k in 0..<n:
      if sizes[k]==0: continue
      if k==i or nearest[k]==i or nearest[k]==j:
        nearest[k]=nearestTo(k)
      elif dist(k,i)<dist(k,nearest[k]) or
           (dist(k,i)==dist(k,nearest[k]) and i<nearest[k]):
        nearest[k]=i

proc cutTree*(m:Agglomerative;k:int):seq[int] =
  ## Labels are numbered by the first leaf in each cluster.
  if m.n<=0 or k<1 or k>m.n: raise newException(ValueError,"invalid dendrogram cut")
  var parents=newSeq[int](2*m.n-1)
  for i in 0..<parents.len: parents[i]=i
  for i in 0..<m.n-k:
    parents[m.history[i].left]=m.n+i
    parents[m.history[i].right]=m.n+i
  var ids=newSeq[int](parents.len)
  for i in 0..<ids.len: ids[i]= -1
  result=newSeq[int](m.n)
  var next=0
  for i in 0..<m.n:
    var r=i
    while parents[r]!=r: r=parents[r]
    # Path compression keeps a chain-shaped dendrogram linear amortized.
    var p=i
    while parents[p]!=p:
      let q=parents[p]; parents[p]=r; p=q
    if ids[r]<0: ids[r]=next; inc next
    result[i]=ids[r]

proc cutDistance*(m:Agglomerative;threshold:float64):seq[int] =
  if not finiteNumber(threshold) or threshold<0:
    raise newException(ValueError,"invalid dendrogram threshold")
  var k=m.n
  for h in m.history:
    if h.distance>threshold: break
    dec k
  m.cutTree(k)

# Stable additive classic artifact payloads.
proc validate(m:DBSCAN) =
  codecCheck(finiteNumber(m.eps) and m.eps>0 and m.minSamples>=1 and
    m.width>0 and m.assignments.len>0 and m.k>=0 and m.k<=m.cores.len and
    m.coreData!=nil and m.coreData.shape== @[m.cores.len,m.width],"invalid DBSCAN state")
  var found=newSeq[bool](m.k)
  for lab in m.assignments: codecCheck(lab>= -1 and lab<m.k,"invalid DBSCAN assignment")
  for i,j in m.cores:
    codecCheck(j>=0 and j<m.assignments.len and (i==0 or m.cores[i-1]<j),"invalid DBSCAN core index")
    let lab=m.assignments[j]
    codecCheck(lab>=0,"core cannot be noise")
    found[lab]=true
  for f in found: codecCheck(f,"cluster without core")

proc encodeClassicPayload*(w:var ClassicWriter;m:DBSCAN) =
  m.validate()
  w.putF64(m.eps); w.putInt(m.minSamples); w.putInt(m.width); w.putInt(m.k)
  w.putCount(m.assignments.len)
  for lab in m.assignments: w.putInt(lab)
  w.putCount(m.cores.len)
  for i in m.cores: w.putInt(i)
  w.putTensor(m.coreData)

proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[DBSCAN]):DBSCAN =
  result.eps=r.getF64(); result.minSamples=r.getInt(); result.width=r.getInt(); result.k=r.getInt()
  result.assignments=newSeq[int](r.getCount(8))
  for i in 0..<result.assignments.len: result.assignments[i]=r.getInt()
  result.cores=newSeq[int](r.getCount(8))
  for i in 0..<result.cores.len: result.cores[i]=r.getInt()
  result.coreData=r.getTensor(float32)
  result.validate()

proc validate(m:Agglomerative) =
  codecCheck(m.n>=1 and m.n<=high(int) div 2 and m.history.len==m.n-1,"invalid dendrogram size")
  var sizes=newSeq[int](2*m.n-1)
  for i in 0..<m.n: sizes[i]=1
  var last=0.0
  for i,h in m.history:
    let node=m.n+i
    codecCheck(h.left>=0 and h.right>h.left and h.right<node and
      sizes[h.left]>0 and sizes[h.right]>0,"invalid dendrogram children")
    codecCheck(h.size==sizes[h.left]+sizes[h.right] and finiteNumber(h.distance) and
      h.distance>=last,"invalid dendrogram merge")
    sizes[node]=h.size; sizes[h.left]=0; sizes[h.right]=0
    last=h.distance

proc encodeClassicPayload*(w:var ClassicWriter;m:Agglomerative) =
  m.validate()
  w.putInt(m.n); w.putU32(uint32(ord(m.methodKind))); w.putCount(m.history.len)
  for h in m.history:
    w.chargeNode()
    w.putInt(h.left); w.putInt(h.right); w.putInt(h.size); w.putF64(h.distance)

proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[Agglomerative]):Agglomerative =
  result.n=r.getInt()
  let methodId=r.getU32()
  codecCheck(methodId<=uint32(ord(high(Linkage))),"invalid linkage")
  result.methodKind=Linkage(methodId)
  let count=r.getCount(32)
  codecCheck(result.n>=1 and result.n-1==count,"invalid dendrogram count")
  result.history=newSeq[ClusterMerge](count)
  for i in 0..<count:
    r.chargeNode()
    result.history[i]=ClusterMerge(left:r.getInt(),right:r.getInt(),size:r.getInt(),distance:r.getF64())
  result.validate()
