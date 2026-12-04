## K-means : init k-means++, Lloyd. Assignation vectorisée par GEMM.
import std/math
import ../core/[alloc, tensor]
import ../ops/[gemm, simd]
import ../data/rng
import ../parallel/pool

type
  KMeans* = object
    k*: int
    centers*: Tensor          # [k, D]
    inertia*: float32
    nIter*: int

proc sqRowNorms*(X: Tensor, outN: Tensor) =
  ## outN[i] = ||X[i,:]||²  — vectorisé par dotRangePS
  let N = X.shape[0]
  let D = X.shape[1]
  let px = X.basePtr
  let po = outN.basePtr
  parallelForChunks(N, proc(t0, t1: int) {.gcsafe.} =
    for i in t0..<t1:
      po[i] = dotRangePS(offsetPtr(px, i * D), offsetPtr(px, i * D), D))

proc fitKMeans*(X: Tensor, k: int, iters = 50, rng: Rng = nil): KMeans =
  doAssert X.shape.len == 2 and k >= 1 and k <= X.shape[0]
  let N = X.shape[0]
  let D = X.shape[1]
  let r = if not rng.isNil: rng else: globalRng()
  result.k = k
  result.centers = zeros([k, D])
  let pc = result.centers.basePtr

  # ---------- k-means++ ----------
  let first = r.choice(N)
  for j in 0..<D: pc[j] = X.basePtr[first * D + j]
  var minD = zeros([N])
  for c in 1..<k:
    let norms = zeros([N])
    sqRowNorms(X, norms)
    var cT = zeros([D, c])
    for cc in 0..<c:
      for j in 0..<D: cT.basePtr[j * c + cc] = pc[cc * D + j]
    var xc = zeros([N, c])
    matmul(xc, X, cT)
    let pxc = xc.basePtr
    let pn = norms.basePtr
    let pmd = minD.basePtr
    for i in 0..<N:
      var best = Inf
      for cc in 0..<c:
        var cn: Scalar = 0
        for j in 0..<D: cn += pc[cc * D + j] * pc[cc * D + j]
        let d = pn[i] + cn - 2.0'f32 * pxc[i * c + cc]
        if d < best: best = d
      if c == 1 or best < pmd[i]: pmd[i] = best
    var tot: float64 = 0
    for i in 0..<N: tot += float64(pmd[i])
    var target = float64(r.nextF32()) * tot
    var pick = N - 1
    for i in 0..<N:
      target -= float64(pmd[i])
      if target <= 0: pick = i; break
    for j in 0..<D: pc[c * D + j] = X.basePtr[pick * D + j]

  # ---------- Lloyd ----------
  var assign = newSeq[int](N)
  for i in 0..<N: assign[i] = -1
  var cNorm = zeros([k])
  var xNorm = zeros([N])
  var cT = zeros([D, k])
  var xc = zeros([N, k])
  var dists = zeros([N, k])
  for it in 0..<iters:
    result.nIter = it + 1
    sqRowNorms(result.centers, cNorm)
    sqRowNorms(X, xNorm)
    for cc in 0..<k:
      for j in 0..<D: cT.basePtr[j * k + cc] = pc[cc * D + j]
    matmul(xc, X, cT)
    let pxc = xc.basePtr
    let pd = dists.basePtr
    let pxn = xNorm.basePtr
    let pcn = cNorm.basePtr
    parallelForChunks(N, proc(t0, t1: int) {.gcsafe.} =
      for i in t0..<t1:
        for cc in 0..<k:
          pd[i * k + cc] = pxn[i] + pcn[cc] - 2.0'f32 * pxc[i * k + cc])
    let pdp = dists.basePtr
    var changed = false
    var inertia: float64 = 0
    for i in 0..<N:
      var best = 0
      var bv = pdp[i * k]
      for cc in 1..<k:
        if pdp[i * k + cc] < bv: bv = pdp[i * k + cc]; best = cc
      if assign[i] != best: changed = true
      assign[i] = best
      inertia += float64(bv)
    result.inertia = Scalar(inertia)
    if not changed: break
    var counts = newSeq[int](k)
    for cc in 0..<k*D: pc[cc] = 0.0'f32
    for i in 0..<N:
      let a = assign[i]
      inc counts[a]
      let pxi = offsetPtr(X.basePtr, i * D)
      axpyPS(offsetPtr(pc, a * D), pxi, 1.0'f32, D)
    for cc in 0..<k:
      if counts[cc] > 0:
        let inv = 1.0'f32 / Scalar(counts[cc])
        scalePS(offsetPtr(pc, cc * D), offsetPtr(pc, cc * D), inv, D)
      else:
        # centre vide : réinitialiser sur un point aléatoire
        let pick = r.choice(N)
        for j in 0..<D: pc[cc * D + j] = X.basePtr[pick * D + j]

proc predictKMeans*(m: KMeans, X: Tensor): seq[int] =
  ## Assignation au centre le plus proche (même astuce GEMM).
  let N = X.shape[0]
  let D = X.shape[1]
  var cT = zeros([D, m.k])
  let pc = m.centers.basePtr
  for cc in 0..<m.k:
    for j in 0..<D: cT.basePtr[j * m.k + cc] = pc[cc * D + j]
  var xc = zeros([N, m.k])
  matmul(xc, X, cT)
  var xNorm = zeros([N])
  var cNorm = zeros([m.k])
  sqRowNorms(X, xNorm)
  sqRowNorms(m.centers, cNorm)
  let pxc = xc.basePtr
  let pxn = xNorm.basePtr
  let pcn = cNorm.basePtr
  result = newSeq[int](N)
  for i in 0..<N:
    var best = 0
    var bv = pxn[i] + pcn[0] - 2.0'f32 * pxc[i * m.k]
    for cc in 1..<m.k:
      let d = pxn[i] + pcn[cc] - 2.0'f32 * pxc[i * m.k + cc]
      if d < bv: bv = d; best = cc
    result[i] = best
