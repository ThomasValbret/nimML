## Cluster quality: FP64 Euclidean internal scores and sparse-count
## external scores. Arbitrary integer IDs; noise is a class unless excluded.
import std/[math,tables]
import ../core/[alloc,tensor]
import ../data/class_labels
import ../classic/clustering
import ../parallel/pool

type
  SilhouetteReport* = object
    indices*:seq[int] # original row indices, in input order
    values*:seq[float64]
    mean*:float64
  Groups = object
    indices,ids,counts:seq[int]

proc groupLabels(labels:openArray[int];n:int;ignoreNoise:bool):Groups =
  if labels.len!=n or n==0: raise newException(ValueError,"clustering metric label count mismatch")
  var mapping=initTable[int,int]()
  for i,lab in labels:
    if ignoreNoise and lab== -1: continue
    let c=mapping.mgetOrPut(lab,mapping.len)
    if c==result.counts.len: result.counts.add(0)
    inc result.counts[c]
    result.indices.add(i); result.ids.add(c)
  let k=result.counts.len
  if k<2 or k>=result.ids.len:
    raise newException(ValueError,"internal cluster scores require 2..N-1 clusters")

proc silhouetteReport*(x:Tensor;labels:openArray[int];ignoreNoise=false;
                       maxDistancePairs=DefaultDistancePairs):SilhouetteReport =
  let t=finiteMatrix(x); let d=t.shape[1]; let p=t.basePtr
  let g=groupLabels(labels,t.shape[0],ignoreNoise)
  let n=g.ids.len; let k=g.counts.len
  checkDistanceBudget(n,n,maxDistancePairs)
  result.indices=g.indices; result.values=newSeq[float64](n)
  let pi=cast[ptr UncheckedArray[int]](unsafeAddr g.indices[0])
  let pg=cast[ptr UncheckedArray[int]](unsafeAddr g.ids[0])
  let pc=cast[ptr UncheckedArray[int]](unsafeAddr g.counts[0])
  let po=cast[ptr UncheckedArray[float64]](addr result.values[0])
  parallelForWork(n,float64(n)*float64(n)*float64(d),proc(lo,hi:int) {.gcsafe.} =
    var sums=newSeq[float64](k)
    for i in lo..<hi:
      let own=pg[i]
      if pc[own]==1: continue # singleton silhouette convention: zero
      for c in 0..<k: sums[c]=0
      for j in 0..<n:
        if j!=i: sums[pg[j]]+=sqrt(squaredDistance(p,p,pi[i],pi[j],d))
      let a=sums[own]/float64(pc[own]-1)
      var b=Inf
      for c in 0..<k:
        if c!=own: b=min(b,sums[c]/float64(pc[c]))
      let denom=max(a,b)
      if denom>0: po[i]=(b-a)/denom)
  for v in result.values: result.mean+=v
  result.mean/=float64(n)

proc silhouetteScore*(x:Tensor;labels:openArray[int];ignoreNoise=false;
                      maxDistancePairs=DefaultDistancePairs):float64 =
  silhouetteReport(x,labels,ignoreNoise,maxDistancePairs).mean
proc silhouetteScore*(x,y:Tensor;ignoreNoise=false;maxDistancePairs=DefaultDistancePairs):float64 =
  silhouetteScore(x,classIds(y),ignoreNoise,maxDistancePairs)
proc silhouetteReport*(x,y:Tensor;ignoreNoise=false;maxDistancePairs=DefaultDistancePairs):SilhouetteReport =
  silhouetteReport(x,classIds(y),ignoreNoise,maxDistancePairs)

proc daviesBouldinScore*(x:Tensor;labels:openArray[int];ignoreNoise=false;
                         maxDistancePairs=DefaultDistancePairs):float64 =
  let t=finiteMatrix(x); let d=t.shape[1]; let p=t.basePtr
  let g=groupLabels(labels,t.shape[0],ignoreNoise)
  let n=g.ids.len; let k=g.counts.len
  checkDistanceBudget(k,k,maxDistancePairs)
  # k*d <= n*d <= actual input allocation extent.
  # Center around the first point per cluster to limit FP64 cancellation.
  var centers=newSeq[float64](k*d)
  var first=newSeq[int](k)
  for c in 0..<k: first[c]= -1
  for i in 0..<n:
    let c=g.ids[i]
    if first[c]<0: first[c]=g.indices[i]
    for f in 0..<d:
      centers[c*d+f]+=float64(p[g.indices[i]*d+f])-float64(p[first[c]*d+f])
  for c in 0..<k:
    for f in 0..<d: centers[c*d+f]/=float64(g.counts[c])
  var radii=newSeq[float64](k)
  for i in 0..<n:
    let c=g.ids[i]
    var sq=0.0
    for f in 0..<d:
      let delta=(float64(p[g.indices[i]*d+f])-float64(p[first[c]*d+f]))-centers[c*d+f]
      sq+=delta*delta
    radii[c]+=sqrt(sq)
  for c in 0..<k: radii[c]/=float64(g.counts[c])
  for c in 0..<k:
    var worst=0.0
    for q in 0..<k:
      if q==c: continue
      var sq=0.0
      for f in 0..<d:
        let delta=(float64(p[first[c]*d+f])-float64(p[first[q]*d+f]))+
          (centers[c*d+f]-centers[q*d+f])
        sq+=delta*delta
      let numerator=radii[c]+radii[q]
      if sq==0:
        if numerator>0: raise newException(ValueError,"Davies-Bouldin undefined for coincident nonzero-scatter centroids")
      else: worst=max(worst,numerator/sqrt(sq))
    result+=worst
  result/=float64(k)

proc daviesBouldinScore*(x,y:Tensor;ignoreNoise=false;maxDistancePairs=DefaultDistancePairs):float64 =
  daviesBouldinScore(x,classIds(y),ignoreNoise,maxDistancePairs)

type Contingency = object
  rows,cols:OrderedTable[int,int]
  cells:OrderedTable[(int,int),int]
  n:int

proc contingency(a,b:openArray[int]):Contingency =
  if a.len==0 or a.len!=b.len: raise newException(ValueError,"paired nonempty cluster labels required")
  result.n=a.len
  for i in 0..<a.len:
    inc result.rows.mgetOrPut(a[i],0)
    inc result.cols.mgetOrPut(b[i],0)
    inc result.cells.mgetOrPut((a[i],b[i]),0)

proc choose2(n:int):float64 {.inline.} = float64(n)*float64(n-1)/2
proc adjustedRandIndex*(a,b:openArray[int]):float64 =
  let t=contingency(a,b)
  var r,c,z:float64
  for v in t.rows.values: r+=choose2(v)
  for v in t.cols.values: c+=choose2(v)
  for v in t.cells.values: z+=choose2(v)
  let total=choose2(t.n)
  # Both are all-singletons or both are all-one-cluster (including N=1).
  if (r==0 and c==0) or (r==total and c==total): return 1
  let expected=r*(c/total)
  let denom=(r+c)/2-expected
  if denom==0: return 0
  clamp((z-expected)/denom,-1.0,1.0)

proc normalizedMutualInfo*(a,b:openArray[int]):float64 =
  ## Arithmetic-mean normalization, same convention as sklearn default.
  let t=contingency(a,b)
  let n=float64(t.n)
  if t.rows.len==1 and t.cols.len==1: return 1
  if t.rows.len==1 or t.cols.len==1: return 0
  var h1,h2,mi:float64
  for v in t.rows.values:
    let p=float64(v)/n; h1-=p*ln(p)
  for v in t.cols.values:
    let p=float64(v)/n; h2-=p*ln(p)
  for key,v in t.cells:
    let p=float64(v)/n
    mi+=p*ln((float64(v)/float64(t.rows[key[0]]))/(float64(t.cols[key[1]])/n))
  clamp(mi/((h1+h2)/2),0.0,1.0)

proc adjustedRandIndex*(a,b:Tensor):float64 = adjustedRandIndex(classIds(a),classIds(b))
proc normalizedMutualInfo*(a,b:Tensor):float64 = normalizedMutualInfo(classIds(a),classIds(b))
