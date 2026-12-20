## Balanced stratification and group-preserving cross-validation.
import std/[tables, algorithm]
import ../core/tensor
import ./[dataset, rng, class_labels]

type
  FoldIndices* = object
    train*,test*:seq[int]

proc checkFoldDimensions(n,k:int) =
  if k<2 or k>n:
    raise newException(ValueError,"cross-validation requires 2 <= k <= N")

proc finishFolds(n:int; held:seq[seq[int]]):seq[FoldIndices] =
  ## Every row has exactly one owner; stable train order.
  var owner=newSeq[int](n)
  for i in 0..<n: owner[i]= -1
  for f,indices in held:
    if indices.len==0: raise newException(ValueError,"empty held-out fold")
    for i in indices:
      if i<0 or i>=n or owner[i]>=0:
        raise newException(ValueError,"invalid fold partition")
      owner[i]=f
  for o in owner:
    if o<0: raise newException(ValueError,"incomplete fold partition")
  result=newSeq[FoldIndices](held.len)
  for f,indices in held:
    result[f].test=indices
    result[f].train=newSeqOfCap[int](n-indices.len)
    for i in 0..<n:
      if owner[i]!=f: result[f].train.add(i)

proc stratifiedFoldIndices*(labels:Tensor,k:int; rng:Rng=nil):seq[FoldIndices] =
  ## Per-class and total test-fold sizes differ by at most one. A rare
  ## class with fewer than k observations cannot occur in every fold.
  let ids=classIds(labels)
  checkFoldDimensions(ids.len,k)
  var groups=initOrderedTable[int,seq[int]]()
  for i,c in ids: groups.mgetOrPut(c,@[]).add(i)
  var held=newSeq[seq[int]](k)
  var next=0
  for _,indices in groups.mpairs:
    if rng!=nil: rng.shuffle(indices)
    for i in indices:
      held[next].add(i)
      next=(next+1) mod k
  for f in 0..<k:
    if rng!=nil: rng.shuffle(held[f])
    else: held[f].sort()
  finishFolds(ids.len,held)

proc groupedFoldIndices*(groups:Tensor,k:int; rng:Rng=nil):seq[FoldIndices] =
  ## Greedy largest-group-first balance. Groups (not labels) are atomic;
  ## exact balance is not generally possible. Randomizes equal-size ties
  ## only when an explicit RNG is supplied.
  let ids=classIds(groups)
  checkFoldDimensions(ids.len,k)
  var buckets=initOrderedTable[int,seq[int]]()
  for i,g in ids: buckets.mgetOrPut(g,@[]).add(i)
  if buckets.len<k: raise newException(ValueError,"fewer distinct groups than folds")
  var blocks:seq[seq[int]]
  for _,b in buckets: blocks.add(b)
  var order=newSeq[int](blocks.len)
  for i in 0..<order.len: order[i]=i
  if rng!=nil: rng.shuffle(order)
  order.sort(proc(a,b:int):int=cmp(blocks[b].len,blocks[a].len))
  var held=newSeq[seq[int]](k)
  for i in order:
    var best=0
    for f in 1..<k:
      if held[f].len<held[best].len: best=f
    held[best].add(blocks[i])
  for f in 0..<k: held[f].sort()
  finishFolds(ids.len,held)

proc datasetLabels(ds:Dataset):Tensor =
  if ds==nil: raise newException(ValueError,"nil dataset")
  result=empty([ds.len,1])
  for i in 0..<ds.len:
    let y=ds.get(i).y
    if y==nil or y.numel!=1: raise newException(ValueError,"expected scalar dataset labels")
    result.basePtr[i]=y.contiguous.basePtr[0]

iterator stratifiedKFoldSplits*(ds:Dataset,k:int; rng:Rng=nil):tuple[train,test:Subset] =
  ## Dataset views: no feature tensor replication across folds.
  for f in stratifiedFoldIndices(datasetLabels(ds),k,rng):
    yield (subset(ds,f.train),subset(ds,f.test))

iterator groupedKFoldSplits*(ds:Dataset,groups:Tensor,k:int; rng:Rng=nil):tuple[train,test:Subset] =
  if ds==nil or groups==nil or groups.numel!=ds.len:
    raise newException(ValueError,"one group ID required per dataset row")
  for f in groupedFoldIndices(groups,k,rng):
    yield (subset(ds,f.train),subset(ds,f.test))

proc timeSeriesFoldIndices*(n,nSplits:int;testSize=0;gap=0;maxTrainSize=0;
                            minTrainSize=1):seq[FoldIndices] =
  ## Input rows must already be chronological. Expanding training by
  ## default; optional rolling window and excluded gap before every test.
  ## Test blocks cover the final nSplits*testSize rows, without overlap.
  if n<2 or nSplits<1 or nSplits>=n or testSize<0 or gap<0 or
     minTrainSize<1 or maxTrainSize<0 or (maxTrainSize>0 and maxTrainSize<minTrainSize):
    raise newException(ValueError,"invalid time series split options")
  let size=if testSize==0: n div (nSplits+1) else: testSize
  if size<1 or size>n div nSplits: raise newException(ValueError,"invalid test block size")
  let first=n-nSplits*size
  if gap>first or first-gap<minTrainSize: raise newException(ValueError,"insufficient past training rows")
  for f in 0..<nSplits:
    let start=first+f*size
    let trainEnd=start-gap
    let trainStart=if maxTrainSize==0: 0 else: max(0,trainEnd-maxTrainSize)
    var split:FoldIndices
    for i in trainStart..<trainEnd: split.train.add(i)
    for i in start..<start+size: split.test.add(i)
    result.add(move(split))

iterator timeSeriesKFoldSplits*(ds:Dataset;nSplits:int;testSize=0;gap=0;
                                maxTrainSize=0;minTrainSize=1):tuple[train,test:Subset] =
  if ds==nil: raise newException(ValueError,"nil dataset")
  for f in timeSeriesFoldIndices(ds.len,nSplits,testSize,gap,maxTrainSize,minTrainSize):
    yield (subset(ds,f.train),subset(ds,f.test))
