## KNN : distances par GEMM (identité quadratique), top-k par tri partiel.
import std/algorithm
import ../core/[alloc, tensor]
import ../ops/[gemm, linalg]
import ../parallel/pool
import ../data/class_labels
import ./kmeans

type
  KNN* = object
    X*, y*: Tensor
    k*: int

proc fitKNN*(X, y: Tensor, k: int): KNN =
  doAssert X.shape.len == 2 and y.shape[0] == X.shape[0]
  doAssert k >= 1 and k <= X.shape[0]
  KNN(X: X, y: y, k: k)

proc knnDistances*(m: KNN, Xq: Tensor): Tensor =
  ## dist²[i, j] = ||Xq[i] - X[j]||²  — [Nq, Ntrain]
  if m.X==nil or Xq==nil or m.X.shape.len!=2 or Xq.shape.len!=2 or
     m.X.shape[0]<=0 or m.X.shape[1]!=Xq.shape[1]:
    raise newException(ValueError,"KNN feature mismatch")
  let Xq=Xq.contiguous; let train=m.X.contiguous
  let Nq = Xq.shape[0]
  let Nt = train.shape[0]
  let D = train.shape[1]
  var xT = empty([D, Nt])
  transpose2D(xT, train)
  result = zeros([Nq, Nt])
  matmul(result, Xq, xT)
  var qN = zeros([Nq])
  var tN = zeros([Nt])
  sqRowNorms(Xq, qN)
  sqRowNorms(train, tN)
  let pr = result.basePtr
  let pq = qN.basePtr
  let pt = tN.basePtr
  parallelForWork(Nq, float64(Nq)*float64(Nt), proc(t0, t1: int) {.gcsafe.} =
    for i in t0..<t1:
      for j in 0..<Nt:
        pr[i * Nt + j] = pq[i] + pt[j] - 2.0'f32 * pr[i * Nt + j])

proc nearestOrder(row: ptr UncheckedArray[Scalar]; nt,k: int;
                  order: var seq[int]) =
  # Preserve the historical stable full-sort ordering for large k and
  # unordered (NaN) distances. The heap compares (distance, original index).
  var useHeap = k <= nt div 4
  if useHeap:
    for j in 0..<nt:
      if row[j] != row[j]: useHeap = false; break
  if not useHeap:
    order.setLen(nt)
    for j in 0..<nt: order[j] = j
    order.sort(proc(a,b: int): int = cmp(row[a],row[b]))
    return
  template worse(a,b: int): bool =
    row[a] > row[b] or (row[a] == row[b] and a > b)
  order.setLen(k)
  for j in 0..<k:
    order[j] = j
    var child = j
    while child > 0:
      let parent = (child-1) div 2
      if not worse(order[child],order[parent]): break
      swap(order[child],order[parent])
      child = parent
  for j in k..<nt:
    if worse(order[0],j):
      order[0] = j
      var pos = 0
      while pos < k div 2:
        var child = pos*2+1
        if child+1 < k and worse(order[child+1],order[child]): inc child
        if not worse(order[child],order[pos]): break
        swap(order[child],order[pos])
        pos = child
  order.sort(proc(a,b: int): int =
    let c = cmp(row[a],row[b])
    if c == 0: cmp(a,b) else: c)

proc knnPredict*(m: KNN, Xq: Tensor, classify = true): Tensor =
  if m.X==nil or m.y==nil or Xq==nil or m.X.shape.len!=2 or Xq.shape.len!=2 or
     m.X.shape[0]<=0 or m.y.shape.len<1 or m.y.shape[0]!=m.X.shape[0] or
     m.y.numel div m.X.shape[0]<1 or m.k<1 or m.k>m.X.shape[0]:
    raise newException(ValueError,"invalid KNN model or query")
  let Nq = Xq.shape[0]
  let Nt = m.X.shape[0]
  let k = m.k
  let target=m.y.contiguous
  let py = target.basePtr
  let strideY = target.numel div Nt
  let dists = knnDistances(m, Xq)
  let pd = dists.basePtr
  result = empty([Nq,1])
  let pr = result.basePtr
  parallelForWork(Nq, float64(Nq)*float64(Nt)*4.0, proc(t0,t1: int) {.gcsafe.} =
    var order: seq[int]
    var labs: seq[int]
    for i in t0..<t1:
      nearestOrder(offsetPtr(pd,i*Nt),Nt,k,order)
      if classify:
        labs.setLen(k)
        for kk in 0..<k: labs[kk] = checkedClassId(float64(py[order[kk]*strideY]))
        labs.sort()
        var bestC = 0
        var bestCnt = -1
        var idx = 0
        while idx < labs.len:
          var j = idx
          while j < labs.len and labs[j] == labs[idx]: inc j
          if j-idx > bestCnt: bestCnt = j-idx; bestC = labs[idx]
          idx = j
        pr[i] = Scalar(bestC)
      else:
        var s: Scalar = 0
        for kk in 0..<k: s += py[order[kk]*strideY]
        pr[i] = s / Scalar(k))
