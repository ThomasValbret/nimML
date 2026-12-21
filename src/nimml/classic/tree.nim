## CART (gini / variance) + RandomForest (bootstrap + features aléatoires).
## Build is iterative (bounded stack depth) and split search is O(D·N·C)
## via running left counts / sufficient statistics (no O(N²) right scans).
import std/[math, algorithm, sets]
import ../core/[alloc, tensor]
import ../data/rng
import ../parallel/pool
import ../data/[class_labels,sample_weights]
import ./persist_codec

const MaxTreeDepth* = 64

type
  TreeKind* = enum tkClassify, tkRegress

  Node* = ref object
    leaf*: bool
    value*: float32
    feat*: int
    thr*: float32
    left*, right*: Node

  DecisionTree* = ref object
    root*: Node
    kind*: TreeKind
    maxDepth*, minSamples*, maxFeatures*: int
    rng*: Rng
    width: int # fitted input width (needed for validated persistence)

  RandomForest* = object
    trees*: seq[DecisionTree]
    kind*: TreeKind

proc gini(counts: openArray[int], n: int): float64 =
  if n == 0: return 1.0
  var g = 1.0
  for c in counts:
    let p = float64(c) / float64(n)
    g -= p * p
  g

proc classIndex(vals: var seq[int], v: int): int =
  for k in 0..<vals.len:
    if vals[k] == v: return k
  vals.add(v)
  vals.high

proc leafValue(y: Tensor, idx: seq[int], strideY: int, kind: TreeKind): float32 =
  if idx.len == 0: return 0.0'f32
  if kind == tkRegress:
    var s: float64 = 0
    for i in idx: s += float64(y.basePtr[i * strideY])
    Scalar(s / float64(idx.len))
  else:
    var counts: seq[int] = @[]
    var vals: seq[int] = @[]
    for i in idx:
      let v = int(y.basePtr[i * strideY])
      let k = classIndex(vals, v)
      if k == counts.len: counts.add(1)
      else: inc counts[k]
    var best = 0
    var bc = -1
    for k in 0..<vals.len:
      if counts[k] > bc: bc = counts[k]; best = vals[k]
    Scalar(best)

proc fillLeaf(n: Node, y: Tensor, idx: seq[int], strideY: int, kind: TreeKind) =
  n.leaf = true
  n.value = leafValue(y, idx, strideY, kind)
  n.left = nil
  n.right = nil

proc findClass(vals: seq[int], v: int): int =
  for k, x in vals:
    if x == v: return k
  -1

proc chooseSplit(t: DecisionTree, X, y: Tensor, idx: seq[int],
                 strideY: int): tuple[ok: bool, feat: int, thr: float32,
                                       left, right: seq[int]] =
  let D = X.shape[1]
  let px = X.basePtr
  let py = y.basePtr
  result.ok = false
  result.feat = -1
  result.thr = 0
  result.left = @[]
  result.right = @[]

  var curImp: float64 = 0
  var classVals: seq[int] = @[]
  var classTot: seq[int] = @[]
  var sumAll: float64 = 0
  var sum2All: float64 = 0
  if t.kind == tkClassify:
    for i in idx:
      let v = int(py[i * strideY])
      let k = classIndex(classVals, v)
      if k == classTot.len: classTot.add(1)
      else: inc classTot[k]
    curImp = gini(classTot, idx.len)
  else:
    for i in idx:
      let v = float64(py[i * strideY])
      sumAll += v
      sum2All += v * v
    let m = sumAll / float64(idx.len)
    curImp = sum2All / float64(idx.len) - m * m
  if curImp < 1e-12:
    return

  var feats = newSeq[int](D)
  for j in 0..<D: feats[j] = j
  if t.maxFeatures > 0 and t.maxFeatures < D:
    var order = feats
    shuffle(t.rng, order)
    feats = order[0 ..< t.maxFeatures]

  # Each feature can be sorted/scanned independently. The caller selected
  # the feature subset in historical RNG order; reduce worker winners by
  # range start, preserving first-feature/first-threshold ties.
  type Winner = object
    gain: float64
    feat,pos: int
    thr: Scalar
    sorted: seq[int]
  let nClass=classVals.len
  let kind=t.kind
  var winners=newSeq[Winner](feats.len)
  if feats.len==0: return
  let pw=cast[ptr UncheckedArray[Winner]](addr winners[0])
  parallelForWork(feats.len,float64(feats.len)*float64(idx.len)*8.0,
    proc(first,last:int) {.gcsafe.} =
      var bestGain=1e-10
      var bestFeat = -1
      var bestPos = -1
      var bestThr: Scalar=0
      var bestSorted: seq[int]
      for featureIndex in first..<last:
        let f = feats[featureIndex]
        var sortedIdx = idx
        sort(sortedIdx, proc(a, b: int): int =
          cmp(px[a * D + f], px[b * D + f]))
        var countsL = newSeq[int](nClass)
        var countsR = newSeq[int](nClass)
        var bestOnFeature = false
        var sumL: float64 = 0
        var sumL2: float64 = 0
        for pos in 0..<sortedIdx.len - 1:
          let i = sortedIdx[pos]
          if kind == tkClassify:
            let k = findClass(classVals, int(py[i * strideY]))
            doAssert k >= 0
            inc countsL[k]
          else:
            let v = float64(py[i * strideY])
            sumL += v
            sumL2 += v * v
          let nxt = sortedIdx[pos + 1]
          if px[i * D + f] == px[nxt * D + f]: continue
          let nL = pos + 1
          let nR = sortedIdx.len - nL
          var gain: float64
          if kind == tkClassify:
            for c in 0..<nClass: countsR[c] = classTot[c] - countsL[c]
            let gL = gini(countsL, nL)
            let gR = gini(countsR, nR)
            let nLf = float64(nL)
            let nRf = float64(nR)
            let nT = nLf + nRf
            gain = curImp - (nLf / nT) * gL - (nRf / nT) * gR
          else:
            let nLf = float64(nL)
            let nRf = float64(nR)
            let nT = nLf + nRf
            let sumR = sumAll - sumL
            let sumR2 = sum2All - sumL2
            let mL = sumL / nLf
            let mR = sumR / nRf
            let vL = sumL2 / nLf - mL * mL
            let vR = sumR2 / nRf - mR * mR
            gain = curImp - (nLf / nT) * vL - (nRf / nT) * vR
          if gain > bestGain:
            bestGain = gain
            bestFeat = f
            bestThr = px[i * D + f]
            bestPos = pos
            bestOnFeature = true
        if bestOnFeature: bestSorted = move(sortedIdx)
      pw[first]=Winner(gain:bestGain,feat:bestFeat,pos:bestPos,thr:bestThr,sorted:move(bestSorted)))
  var bestGain=1e-10
  var bestFeat = -1
  var bestPos = -1
  var bestThr: Scalar=0
  var bestSorted: seq[int]
  for winner in winners.mitems:
    if winner.gain>bestGain:
      bestGain=winner.gain
      bestFeat=winner.feat; bestPos=winner.pos; bestThr=winner.thr
      bestSorted=move(winner.sorted)

  if bestFeat < 0 or bestPos < 0:
    return
  result.ok = true
  result.feat = bestFeat
  result.thr = bestThr
  result.left = bestSorted[0 .. bestPos]
  result.right = bestSorted[bestPos + 1 .. ^1]

proc buildTree(t: DecisionTree, X, y: Tensor, idx: seq[int]): Node =
  ## Explicit stack — depth bounded by `maxDepth` (≤ MaxTreeDepth).
  let strideY = y.numel div X.shape[0]
  result = Node()
  var stack: seq[tuple[node: Node, idx: seq[int], depth: int]]
  stack.add((result, idx, 0))
  while stack.len > 0:
    let job = stack.pop()
    let n = job.node
    let ix = job.idx
    let depth = job.depth
    if depth >= t.maxDepth or ix.len < t.minSamples:
      fillLeaf(n, y, ix, strideY, t.kind)
      continue
    let split = chooseSplit(t, X, y, ix, strideY)
    if not split.ok or split.left.len == 0 or split.right.len == 0:
      fillLeaf(n, y, ix, strideY, t.kind)
      continue
    n.leaf = false
    n.feat = split.feat
    n.thr = split.thr
    n.value = 0
    n.left = Node()
    n.right = Node()
    # Process left first after right is pushed (DFS).
    stack.add((n.right, split.right, depth + 1))
    stack.add((n.left, split.left, depth + 1))

# Weighted CART uses the improvement identity between child means (or
# class probability vectors), avoiding subtraction of nearly equal impurities.
# Suffix masses/sums are accumulated independently, never total-minus-prefix.
proc weightedRows(X,y:Tensor;kind:TreeKind;sampleWeight:Tensor):
    tuple[weights:seq[float64],rows,ids:seq[int]] =
  if X.shape[1]<=0 or y.shape.len notin [1,2] or y.numel!=X.shape[0]:
    raise newException(ValueError,"weighted tree requires scalar targets and nonempty features")
  result.weights=checkedSampleWeights(sampleWeight,X.shape[0]).values
  for i in 0..<X.numel:
    if not finiteNumber(X.basePtr[i]): raise newException(ValueError,"nonfinite tree feature")
  var labels:seq[int]
  if kind==tkClassify: labels=classIds(y)
  for i in 0..<X.shape[0]:
    if not finiteNumber(y.basePtr[i]): raise newException(ValueError,"nonfinite tree target")
    if result.weights[i]>0:
      result.rows.add(i)
      if kind==tkClassify: result.ids.add(labels[i])
  result.ids.sort()
  var count=0
  for i in 0..<result.ids.len:
    if count==0 or result.ids[i]!=result.ids[count-1]:
      result.ids[count]=result.ids[i]
      inc count
  result.ids.setLen(count)

proc compensatedAdd(sum,correction:var float64;v:float64) {.inline.} =
  let next=sum+v
  if abs(sum)>=abs(v): correction+=(sum-next)+v
  else: correction+=(v-next)+sum
  sum=next

proc weightedLeaf(y:Tensor;ix,ids:seq[int];w:seq[float64];kind:TreeKind):Scalar =
  var mass=0.0; var sum=0.0; var correction=0.0
  if kind==tkRegress:
    for i in ix:
      mass+=w[i]
      compensatedAdd(sum,correction,w[i]*float64(y.basePtr[i]))
    return Scalar((sum+correction)/mass)
  var counts=newSeq[float64](ids.len)
  for i in ix: counts[lowerBound(ids,int(y.basePtr[i]))]+=w[i]
  var best=0
  for k in 1..<counts.len:
    if counts[k]>counts[best]: best=k
  Scalar(ids[best])

proc weightedSplit(t:DecisionTree;X,y:Tensor;ix,ids:seq[int];w:seq[float64]):
    tuple[ok:bool,feat:int,thr:Scalar,left,right:seq[int]] =
  if ix.len<2: return
  let d=X.shape[1]; let px=X.basePtr; let py=y.basePtr
  let kind=t.kind; let nc=ids.len
  var feats=newSeq[int](d)
  for f in 0..<d: feats[f]=f
  if t.maxFeatures>0 and t.maxFeatures<d:
    shuffle(t.rng,feats)
    feats.setLen(t.maxFeatures)
  type Winner=object
    gain:float64
    feat,pos:int
    sorted:seq[int]
  var winners=newSeq[Winner](feats.len)
  let wp=cast[ptr UncheckedArray[Winner]](addr winners[0])
  parallelForWork(feats.len,float64(feats.len)*float64(ix.len)*float64(max(8,nc)),
    proc(first,last:int) {.gcsafe.} =
      var winner:Winner
      for j in first..<last:
        let f=feats[j]
        var order=ix
        sort(order,proc(a,b:int):int=cmp(px[a*d+f],px[b*d+f]))
        let n=order.len
        var suffixMass=newSeq[float64](n+1)
        var suffixStat=newSeq[float64](n+1)
        var cls=newSeq[int](if kind==tkClassify: n else: 0)
        var right=newSeq[float64](nc)
        var left=newSeq[float64](nc)
        var rs=0.0; var rc=0.0
        for pos in countdown(n-1,0):
          let i=order[pos]
          suffixMass[pos]=suffixMass[pos+1]+w[i]
          if kind==tkRegress:
            compensatedAdd(rs,rc,w[i]*float64(py[i]))
            suffixStat[pos]=rs+rc
          else:
            let k=lowerBound(ids,int(py[i]))
            cls[pos]=k
            # Remaining class mass AFTER moving this occurrence left.
            suffixStat[pos]=right[k]
            right[k]+=w[i]
        var lm=0.0; var ls=0.0; var lc=0.0; var best=0.0; var bestPos = -1
        for pos in 0..<n-1:
          let i=order[pos]
          lm+=w[i]
          if kind==tkRegress: compensatedAdd(ls,lc,w[i]*float64(py[i]))
          else:
            let k=cls[pos]
            left[k]+=w[i]
            right[k]=suffixStat[pos]
          if px[i*d+f]==px[order[pos+1]*d+f]: continue
          let rm=suffixMass[pos+1]
          let total=lm+rm
          var separation=0.0
          if kind==tkRegress:
            let delta=(ls+lc)/lm-suffixStat[pos+1]/rm
            separation=delta*delta
          else:
            for k in 0..<nc:
              let delta=left[k]/lm-right[k]/rm
              separation+=delta*delta
          let gain=(lm/total)*(rm/total)*separation
          if gain>best:
            best=gain; bestPos=pos
        if bestPos>=0 and best>winner.gain:
          winner=Winner(gain:best,feat:f,pos:bestPos,sorted:move(order))
      wp[first]=move(winner))
  var best=0.0
  for win in winners:
    if win.gain>best:
      best=win.gain
      result=(true,win.feat,px[win.sorted[win.pos]*d+win.feat],
              win.sorted[0..win.pos],win.sorted[win.pos+1..^1])

proc buildWeightedTree(t:DecisionTree;X,y:Tensor;ix,ids:seq[int];w:seq[float64]):Node =
  result=Node()
  var stack = @[(node:result,rows:ix,depth:0)]
  while stack.len>0:
    let job=stack.pop()
    let node=job.node
    if job.depth<t.maxDepth and job.rows.len>=t.minSamples:
      let split=weightedSplit(t,X,y,job.rows,ids,w)
      if split.ok:
        node.feat=split.feat; node.thr=split.thr
        node.left=Node(); node.right=Node()
        stack.add((node.right,split.right,job.depth+1))
        stack.add((node.left,split.left,job.depth+1))
        continue
    node.leaf=true
    node.value=weightedLeaf(y,job.rows,ids,w,t.kind)

proc fitDecisionTree*(X, y: Tensor, kind: TreeKind,
                      maxDepth = 8, minSamples = 2,
                      maxFeatures = 0, rng: Rng = nil, sampleWeight:Tensor): DecisionTree =
  if X==nil or y==nil or X.shape.len!=2 or y.shape.len<1 or
     X.shape[0]<=0 or y.shape[0]!=X.shape[0] or y.numel div X.shape[0]<1:
    raise newException(ValueError,"tree: incompatible data dimensions")
  let X=X.contiguous
  let y=y.contiguous
  if maxDepth < 0 or maxDepth > MaxTreeDepth:
    raise newException(ValueError, "maxDepth out of range 0.." & $MaxTreeDepth)
  if minSamples < 1:
    raise newException(ValueError, "minSamples must be >= 1")
  let N = X.shape[0]
  var idx = newSeq[int](N)
  for i in 0..<N: idx[i] = i
  result = DecisionTree(kind: kind, maxDepth: maxDepth,
                        minSamples: minSamples, maxFeatures: maxFeatures,width: X.shape[1],
                        rng: (if not rng.isNil: rng else: globalRng()))
  if sampleWeight==nil:
    result.root = buildTree(result, X, y, idx)
  else:
    if maxFeatures<0 or maxFeatures>X.shape[1]:
      raise newException(ValueError,"invalid weighted tree maxFeatures")
    let data=weightedRows(X,y,kind,sampleWeight)
    result.root=buildWeightedTree(result,X,y,data.rows,data.ids,data.weights)

proc fitDecisionTree*(X, y:Tensor;kind:TreeKind;maxDepth=8;minSamples=2;
                      maxFeatures=0;rng:Rng=nil):DecisionTree =
  fitDecisionTree(X,y,kind,maxDepth,minSamples,maxFeatures,rng,nil)

proc treePredictOne*(n: Node, x: ptr UncheckedArray[Scalar], D: int): float32 =
  # Borrow raw node pointers: the owning root/tree stays alive for the
  # whole traversal. Avoid refcount contention on shared roots across cores.
  var cur=cast[ptr typeof(n[])](n)
  while cur!=nil:
    if cur[].leaf: return cur[].value
    let f=cur[].feat
    if f<0 or f>=D: raise newException(ValueError,"tree: incompatible feature index")
    cur=if x[f]<=cur[].thr: cast[ptr typeof(n[])](cur[].left)
        else: cast[ptr typeof(n[])](cur[].right)
  raise newException(ValueError,"tree: missing node")

proc predictTree*(t: DecisionTree, X: Tensor): Tensor =
  if t==nil or X==nil or X.shape.len!=2 or (t.width>0 and X.shape[1]!=t.width):
    raise newException(ValueError,"tree prediction: invalid inputs")
  let X=X.contiguous
  let N=X.shape[0]; let D=X.shape[1]
  result=empty([N,1])
  let px=X.basePtr; let pr=result.basePtr
  let root=t.root
  parallelForWork(N,float64(N)*float64(max(1,t.maxDepth)),proc(t0,t1:int) {.gcsafe.} =
    for i in t0..<t1: pr[i]=treePredictOne(root,offsetPtr(px,i*D),D))

proc strideOf(y: Tensor): int =
  y.numel div y.shape[0]

proc fitRandomForest*(X, y: Tensor, kind: TreeKind, nTrees = 20,
                      maxDepth = 8, minSamples = 2,
                      rng: Rng = nil, sampleWeight:Tensor): RandomForest =
  if X==nil or y==nil or X.shape.len!=2 or y.shape.len<1 or
     X.shape[0]<=0 or y.shape[0]!=X.shape[0] or nTrees<0 or
     maxDepth<0 or maxDepth>MaxTreeDepth or minSamples<1 or
     y.numel div X.shape[0]<1:
    raise newException(ValueError,"forest: invalid data or configuration")
  let X=X.contiguous
  let y=y.contiguous
  let N=X.shape[0]; let D=X.shape[1]
  let r=if not rng.isNil: rng else: globalRng()
  result.kind=kind
  let nFeat=max(1,int(sqrt(float64(D))))
  result.trees=newSeq[DecisionTree](nTrees)
  let weighted=sampleWeight!=nil
  let data=if weighted: weightedRows(X,y,kind,sampleWeight)
           else: (weights:newSeq[float64](),rows:newSeq[int](),ids:newSeq[int]())
  let drawCount=if weighted: data.rows.len else: N
  if nTrees==0: return
  let pt=cast[ptr UncheckedArray[DecisionTree]](addr result.trees[0])
  # Draw bootstrap and each tree seed in the original sequential order.
  # Bound plans to a wave so memory is O(N*workers), not O(N*nTrees).
  let width=if float64(N)*float64(nFeat)*float64(nTrees)*8.0>=65536.0:
              min(nTrees,max(1,parallelCapacity()))
            else: 1
  var first=0
  while first<nTrees:
    let count=min(width,nTrees-first)
    var plans=newSeq[seq[int]](count)
    var seeds=newSeq[uint64](count)
    for j in 0..<count:
      plans[j]=newSeq[int](drawCount)
      for i in 0..<drawCount:
        let index=r.choice(drawCount)
        plans[j][i]=if weighted: data.rows[index] else: index
      seeds[j]=uint64(r.nextU32())
    let start=first
    parallelForWork(count,float64(N)*float64(nFeat)*float64(count)*8.0,
      proc(t0,t1:int) {.gcsafe.} =
        for j in t0..<t1:
          let tree=DecisionTree(kind:kind,maxDepth:maxDepth,minSamples:minSamples,
                                maxFeatures:nFeat,width:D,rng:newRng(seeds[j]))
          # Bootstrap indices (including duplicates) carry exactly the old
          # order. Build directly against original rows, no Xt/yt copies.
          if weighted: tree.root=buildWeightedTree(tree,X,y,plans[j],data.ids,data.weights)
          else: tree.root=buildTree(tree,X,y,plans[j])
          pt[start+j]=tree)
    first+=count

proc fitRandomForest*(X,y:Tensor;kind:TreeKind;nTrees=20;maxDepth=8;minSamples=2;
                      rng:Rng=nil):RandomForest =
  fitRandomForest(X,y,kind,nTrees,maxDepth,minSamples,rng,nil)

proc predictForest*(rf: RandomForest, X: Tensor): Tensor =
  if X==nil or X.shape.len!=2 or rf.trees.len==0:
    raise newException(ValueError,"forest prediction: matrix and nonempty forest required")
  for t in rf.trees:
    if t==nil or (t.width>0 and X.shape[1]!=t.width):
      raise newException(ValueError,"forest prediction: incompatible features")
  let X=X.contiguous
  let N=X.shape[0]; let D=X.shape[1]
  result=empty([N,1])
  let px=X.basePtr; let pr=result.basePtr
  let trees=rf.trees
  let kind=rf.kind
  parallelForWork(N,float64(N)*float64(trees.len)*8.0,proc(t0,t1:int) {.gcsafe.} =
    var vals: seq[int]
    var counts: seq[int]
    for i in t0..<t1:
      let row=offsetPtr(px,i*D)
      if kind==tkRegress:
        var s=0.0
        for tree in trees: s+=float64(treePredictOne(tree.root,row,D))
        pr[i]=Scalar(s/float64(trees.len))
      else:
        vals.setLen(0); counts.setLen(0)
        for tree in trees:
          let v=int(treePredictOne(tree.root,row,D))
          let k=classIndex(vals,v)
          if k==counts.len: counts.add(1)
          else: inc counts[k]
        var best=0; var bc = -1
        for k in 0..<vals.len:
          if counts[k]>bc: bc=counts[k]; best=vals[k]
        pr[i]=Scalar(best))

proc classicWidth*(t:DecisionTree):int =
  codecCheck(t!=nil and t.root!=nil and t.width>0 and t.maxDepth in 0..MaxTreeDepth and
    t.minSamples>=1,"invalid or manually assembled decision tree")
  t.width
proc validateLeaf(v:Scalar;kind:TreeKind) =
  codecCheck(finiteNumber(v),"invalid tree leaf")
  if kind==tkClassify: discard checkedClassId(float64(v))

proc writeNode(w:var ClassicWriter;n:Node;d,depth,maxDepth:int;kind:TreeKind;
               seen:var HashSet[pointer]) =
  codecCheck(n!=nil and depth<=maxDepth,"invalid tree depth or missing node")
  w.chargeNode()
  let address=cast[pointer](n)
  codecCheck(address notin seen,"shared/cyclic tree node")
  seen.incl(address)
  w.putBool(n.leaf)
  if n.leaf:
    codecCheck(n.left==nil and n.right==nil,"leaf has children")
    validateLeaf(n.value,kind)
    w.putF32(n.value)
  else:
    codecCheck(depth<maxDepth and n.feat>=0 and n.feat<d,"invalid tree branch")
    w.putInt(n.feat); w.putF32(n.thr)
    writeNode(w,n.left,d,depth+1,maxDepth,kind,seen)
    writeNode(w,n.right,d,depth+1,maxDepth,kind,seen)

proc readNode(r:var ClassicReader;d,depth,maxDepth:int;kind:TreeKind):Node =
  codecCheck(depth<=maxDepth,"invalid tree depth")
  r.chargeNode()
  let leaf=r.getBool()
  if leaf:
    let v=r.getF32()
    validateLeaf(v,kind)
    return Node(leaf:true,value:v)
  codecCheck(depth<maxDepth,"branch exceeds maximum tree depth")
  let feat=r.getInt()
  codecCheck(feat>=0 and feat<d,"tree feature outside input width")
  let thr=r.getF32()
  result=Node(leaf:false,feat:feat,thr:thr)
  result.left=readNode(r,d,depth+1,maxDepth,kind)
  result.right=readNode(r,d,depth+1,maxDepth,kind)

proc putKind(w:var ClassicWriter;kind:TreeKind) = w.putBool(kind==tkRegress)
proc getKind(r:var ClassicReader):TreeKind =
  if r.getBool(): tkRegress else: tkClassify

proc encodeClassicPayload*(w:var ClassicWriter;t:DecisionTree) =
  w.putInt(classicWidth(t)); w.putKind(t.kind)
  w.putInt(t.maxDepth); w.putInt(t.minSamples); w.putInt(t.maxFeatures)
  var seen=initHashSet[pointer]()
  writeNode(w,t.root,t.width,0,t.maxDepth,t.kind,seen)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[DecisionTree]):DecisionTree =
  let width=r.getInt(); let kind=r.getKind()
  let depth=r.getInt(); let samples=r.getInt(); let features=r.getInt()
  codecCheck(width>0 and depth in 0..MaxTreeDepth and samples>=1,"invalid tree metadata")
  result=DecisionTree(kind:kind,width:width,maxDepth:depth,minSamples:samples,maxFeatures:features)
  result.root=readNode(r,width,0,depth,kind)
  discard classicWidth(result)

proc classicWidth*(m:RandomForest):int =
  codecCheck(m.trees.len>0,"empty forest")
  result=classicWidth(m.trees[0])
  for t in m.trees:
    codecCheck(classicWidth(t)==result and t.kind==m.kind,"incompatible forest tree")
proc encodeClassicPayload*(w:var ClassicWriter;m:RandomForest) =
  discard classicWidth(m)
  w.putKind(m.kind); w.putCount(m.trees.len)
  for t in m.trees: w.encodeClassicPayload(t)
proc decodeClassicPayload*(r:var ClassicReader;_:typedesc[RandomForest]):RandomForest =
  result.kind=r.getKind()
  let n=r.getCount(38)
  codecCheck(n>0,"empty forest")
  for i in 0..<n: result.trees.add(r.decodeClassicPayload(DecisionTree))
  discard classicWidth(result)
