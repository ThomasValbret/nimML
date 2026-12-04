## KNN : distances par GEMM (identité quadratique), top-k par tri partiel.
import std/[algorithm, math]
import ../core/[alloc, tensor]
import ../ops/[gemm, linalg]
import ../parallel/pool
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
  let Nq = Xq.shape[0]
  let Nt = m.X.shape[0]
  let D = m.X.shape[1]
  var xT = empty([D, Nt])
  transpose2D(xT, m.X)
  var cross = zeros([Nq, Nt])
  matmul(cross, Xq, xT)
  var qN = zeros([Nq])
  var tN = zeros([Nt])
  sqRowNorms(Xq, qN)
  sqRowNorms(m.X, tN)
  result = zeros([Nq, Nt])
  let pc = cross.basePtr
  let pr = result.basePtr
  let pq = qN.basePtr
  let pt = tN.basePtr
  parallelForChunks(Nq, proc(t0, t1: int) {.gcsafe.} =
    for i in t0..<t1:
      for j in 0..<Nt:
        pr[i * Nt + j] = pq[i] + pt[j] - 2.0'f32 * pc[i * Nt + j])

proc knnPredict*(m: KNN, Xq: Tensor, classify = true): Tensor =
  let Nq = Xq.shape[0]
  let Nt = m.X.shape[0]
  let dists = knnDistances(m, Xq)
  let pd = dists.basePtr
  let strideY = m.y.numel div Nt
  if classify:
    result = zeros([Nq, 1])
    let pr = result.basePtr
    for i in 0..<Nq:
      var order = newSeq[int](Nt)
      for j in 0..<Nt: order[j] = j
      sort(order, proc(a, b: int): int =
        cmp(pd[i * Nt + a], pd[i * Nt + b]))
      var labs: seq[int] = @[]
      for kk in 0..<m.k: labs.add(int(m.y.basePtr[order[kk] * strideY]))
      labs.sort()
      var bestC = 0
      var bestCnt = -1
      var idx = 0
      while idx < labs.len:
        var j = idx
        while j < labs.len and labs[j] == labs[idx]: inc j
        if j - idx > bestCnt: bestCnt = j - idx; bestC = labs[idx]
        idx = j
      pr[i] = Scalar(bestC)
  else:
    result = zeros([Nq, 1])
    let pr = result.basePtr
    for i in 0..<Nq:
      var order = newSeq[int](Nt)
      for j in 0..<Nt: order[j] = j
      sort(order, proc(a, b: int): int =
        cmp(pd[i * Nt + a], pd[i * Nt + b]))
      var s: Scalar = 0
      for kk in 0..<m.k: s += m.y.basePtr[order[kk] * strideY]
      pr[i] = s / Scalar(m.k)
