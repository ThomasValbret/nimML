## CART (gini / variance) + RandomForest (bootstrap + features aléatoires).
import std/[math, algorithm]
import ../core/[alloc, tensor]
import ../data/rng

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

proc gini(counts: seq[int], n: int): float64 =
  if n == 0: return 1.0
  var g = 1.0
  for c in counts:
    let p = float64(c) / float64(n)
    g -= p * p
  g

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
      var found = false
      for k in 0..<vals.len:
        if vals[k] == v: inc counts[k]; found = true; break
      if not found: vals.add(v); counts.add(1)
    var best = 0
    var bc = -1
    for k in 0..<vals.len:
      if counts[k] > bc: bc = counts[k]; best = vals[k]
    Scalar(best)

proc buildNode(t: DecisionTree, X, y: Tensor, idx: seq[int], depth: int): Node =
  let N = X.shape[0]
  let D = X.shape[1]
  let strideY = y.numel div N
  let px = X.basePtr
  let py = y.basePtr
  if depth >= t.maxDepth or idx.len < t.minSamples:
    return Node(leaf: true, value: leafValue(y, idx, strideY, t.kind))
  var curImp: float64 = 0
  if t.kind == tkClassify:
    var counts: seq[int] = @[]
    var vals: seq[int] = @[]
    for i in idx:
      let v = int(py[i * strideY])
      var found = false
      for k in 0..<vals.len:
        if vals[k] == v: inc counts[k]; found = true; break
      if not found: vals.add(v); counts.add(1)
    curImp = gini(counts, idx.len)
  else:
    var m: float64 = 0
    for i in idx: m += float64(py[i * strideY])
    m /= float64(idx.len)
    for i in idx:
      let d = float64(py[i * strideY]) - m
      curImp += d * d
    curImp /= float64(idx.len)
  if curImp < 1e-12:
    return Node(leaf: true, value: leafValue(y, idx, strideY, t.kind))

  var feats = newSeq[int](D)
  for j in 0..<D: feats[j] = j
  if t.maxFeatures > 0 and t.maxFeatures < D:
    var order = feats
    shuffle(t.rng, order)
    feats = order[0 ..< t.maxFeatures]

  var bestGain = 1e-10
  var bestFeat = -1
  var bestThr: float32 = 0
  var bestLeft: seq[int] = @[]

  for feat in feats:
    let f = feat
    var sortedIdx = idx
    sort(sortedIdx, proc(a, b: int): int =
      cmp(px[a * D + f], px[b * D + f]))
    var countsL: seq[int] = @[]
    var valsL: seq[int] = @[]
    var sumL: float64 = 0
    var sumL2: float64 = 0
    var left: seq[int] = @[]
    for pos in 0..<sortedIdx.len - 1:
      let i = sortedIdx[pos]
      left.add(i)
      if t.kind == tkClassify:
        let v = int(py[i * strideY])
        var found = false
        for k in 0..<valsL.len:
          if valsL[k] == v: inc countsL[k]; found = true; break
        if not found: valsL.add(v); countsL.add(1)
      else:
        let v = float64(py[i * strideY])
        sumL += v
        sumL2 += v * v
      let nxt = sortedIdx[pos + 1]
      if px[i * D + f] == px[nxt * D + f]: continue
      var gain: float64
      if t.kind == tkClassify:
        let gL = gini(countsL, left.len)
        var countsR: seq[int] = @[]
        var valsR: seq[int] = @[]
        for q in pos + 1..<sortedIdx.len:
          let v = int(py[sortedIdx[q] * strideY])
          var found = false
          for k in 0..<valsR.len:
            if valsR[k] == v: inc countsR[k]; found = true; break
          if not found: valsR.add(v); countsR.add(1)
        let gR = gini(countsR, sortedIdx.len - left.len)
        let nL = float64(left.len)
        let nR = float64(sortedIdx.len - left.len)
        let nT = nL + nR
        gain = curImp - (nL / nT) * gL - (nR / nT) * gR
      else:
        let nL = float64(left.len)
        let nR = float64(sortedIdx.len - left.len)
        let nT = nL + nR
        let mL = sumL / nL
        var sR: float64 = 0
        var sR2: float64 = 0
        for q in pos + 1..<sortedIdx.len:
          let v = float64(py[sortedIdx[q] * strideY])
          sR += v
          sR2 += v * v
        let mR = sR / nR
        let vL = sumL2 / nL - mL * mL
        let vR = sR2 / nR - mR * mR
        gain = curImp - (nL / nT) * vL - (nR / nT) * vR
      if gain > bestGain:
        bestGain = gain
        bestFeat = f
        bestThr = px[i * D + f]
        bestLeft = left

  if bestFeat < 0:
    return Node(leaf: true, value: leafValue(y, idx, strideY, t.kind))
  var right: seq[int] = @[]
  var inLeft = newSeq[bool](N)
  for i in bestLeft: inLeft[i] = true
  for i in idx:
    if not inLeft[i]: right.add(i)
  result = Node(leaf: false, feat: bestFeat, thr: bestThr)
  result.left = buildNode(t, X, y, bestLeft, depth + 1)
  result.right = buildNode(t, X, y, right, depth + 1)

proc fitDecisionTree*(X, y: Tensor, kind: TreeKind,
                      maxDepth = 8, minSamples = 2,
                      maxFeatures = 0, rng: Rng = nil): DecisionTree =
  let N = X.shape[0]
  var idx = newSeq[int](N)
  for i in 0..<N: idx[i] = i
  result = DecisionTree(kind: kind, maxDepth: maxDepth,
                        minSamples: minSamples, maxFeatures: maxFeatures,
                        rng: (if not rng.isNil: rng else: globalRng()))
  result.root = buildNode(result, X, y, idx, 0)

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
        var found = false
        for k in 0..<vals.len:
          if vals[k] == v: inc counts[k]; found = true; break
        if not found: vals.add(v); counts.add(1)
      var best = 0
      var bc = -1
      for k in 0..<vals.len:
        if counts[k] > bc: bc = counts[k]; best = vals[k]
      pr[i] = Scalar(best)
