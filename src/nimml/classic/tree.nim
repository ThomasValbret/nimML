## CART (gini / variance) + RandomForest (bootstrap + features aléatoires).
## Build is iterative (bounded stack depth) and split search is O(D·N·C)
## via running left counts / sufficient statistics (no O(N²) right scans).
import std/[math, algorithm]
import ../core/[alloc, tensor]
import ../data/rng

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

  var bestGain = 1e-10
  var bestFeat = -1
  var bestThr: float32 = 0
  var bestPos = -1
  var bestSorted: seq[int] = @[]

  let nClass = classVals.len
  for feat in feats:
    let f = feat
    var sortedIdx = idx
    sort(sortedIdx, proc(a, b: int): int =
      cmp(px[a * D + f], px[b * D + f]))
    var countsL = newSeq[int](nClass)
    var sumL: float64 = 0
    var sumL2: float64 = 0
    for pos in 0..<sortedIdx.len - 1:
      let i = sortedIdx[pos]
      if t.kind == tkClassify:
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
      if t.kind == tkClassify:
        var countsR = newSeq[int](nClass)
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
        bestSorted = sortedIdx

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

proc fitDecisionTree*(X, y: Tensor, kind: TreeKind,
                      maxDepth = 8, minSamples = 2,
                      maxFeatures = 0, rng: Rng = nil): DecisionTree =
  if maxDepth < 0 or maxDepth > MaxTreeDepth:
    raise newException(ValueError, "maxDepth out of range 0.." & $MaxTreeDepth)
  if minSamples < 1:
    raise newException(ValueError, "minSamples must be >= 1")
  let N = X.shape[0]
  var idx = newSeq[int](N)
  for i in 0..<N: idx[i] = i
  result = DecisionTree(kind: kind, maxDepth: maxDepth,
                        minSamples: minSamples, maxFeatures: maxFeatures,
                        rng: (if not rng.isNil: rng else: globalRng()))
  result.root = buildTree(result, X, y, idx)

proc treePredictOne*(n: Node, x: ptr UncheckedArray[Scalar], D: int): float32 =
  discard D
  var cur = n
  while not cur.leaf:
    cur = if x[cur.feat] <= cur.thr: cur.left else: cur.right
  cur.value

proc predictTree*(t: DecisionTree, X: Tensor): Tensor =
  let N = X.shape[0]
  let D = X.shape[1]
  result = zeros([N, 1])
  let px = X.basePtr
  let pr = result.basePtr
  for i in 0..<N:
    pr[i] = treePredictOne(t.root, offsetPtr(px, i * D), D)

proc strideOf(y: Tensor): int =
  y.numel div y.shape[0]

proc fitRandomForest*(X, y: Tensor, kind: TreeKind, nTrees = 20,
                      maxDepth = 8, minSamples = 2,
                      rng: Rng = nil): RandomForest =
  let N = X.shape[0]
  let D = X.shape[1]
  let r = if not rng.isNil: rng else: globalRng()
  result.kind = kind
  let nFeat = max(1, int(sqrt(float64(D))))
  let sy = strideOf(y)
  for _ in 0..<nTrees:
    var idx = newSeq[int](N)
    for i in 0..<N: idx[i] = r.choice(N)
    var Xt = zeros([N, D])
    var yt = zeros(y.shape)
    for i in 0..<N:
      for j in 0..<D:
        Xt.basePtr[i * D + j] = X.basePtr[idx[i] * D + j]
      yt.basePtr[i * sy] = y.basePtr[idx[i] * sy]
    let tree = fitDecisionTree(Xt, yt, kind, maxDepth, minSamples,
                               nFeat, newRng(r.nextU32()))
    result.trees.add(tree)

proc predictForest*(rf: RandomForest, X: Tensor): Tensor =
  let N = X.shape[0]
  result = zeros([N, 1])
  let pr = result.basePtr
  var perTree = newSeq[Tensor](rf.trees.len)
  for t, tree in rf.trees:
    perTree[t] = predictTree(tree, X)
  if rf.kind == tkRegress:
    for i in 0..<N:
      var s: float64 = 0
      for t in 0..<rf.trees.len: s += float64(perTree[t].basePtr[i])
      pr[i] = Scalar(s / float64(rf.trees.len))
  else:
    for i in 0..<N:
      var vals: seq[int] = @[]
      var counts: seq[int] = @[]
      for t in 0..<rf.trees.len:
        let v = int(perTree[t].basePtr[i])
        let k = classIndex(vals, v)
        if k == counts.len: counts.add(1)
        else: inc counts[k]
      var best = 0
      var bc = -1
      for k in 0..<vals.len:
        if counts[k] > bc: bc = counts[k]; best = vals[k]
      pr[i] = Scalar(best)
