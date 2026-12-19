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
  parallelForWork(N, float64(N)*float64(D), proc(t0, t1: int) {.gcsafe.} =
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
  let xNorm = zeros([N])
  if k > 1 or iters > 0: sqRowNorms(X, xNorm)
  let pn = xNorm.basePtr
  # The initialization historically sums center norms in scalar order.
  # Each chosen center remains unchanged throughout k-means++.
  var initNorm = newSeq[Scalar](k)
  let pInitNorm = cast[ptr UncheckedArray[Scalar]](addr initNorm[0])
  for c in 1..<k:
    var cn: Scalar = 0
    for j in 0..<D: cn += pc[(c-1)*D+j] * pc[(c-1)*D+j]
    pInitNorm[c-1] = cn
    var cT = zeros([D, c])
    for cc in 0..<c:
      for j in 0..<D: cT.basePtr[j * c + cc] = pc[cc * D + j]
    var xc = zeros([N, c])
    matmul(xc, X, cT)
    let pxc = xc.basePtr
    let pmd = minD.basePtr
    parallelForWork(N, float64(N)*float64(c), proc(t0,t1: int) {.gcsafe.} =
      for i in t0..<t1:
        var best = Inf
        for cc in 0..<c:
          let d = pn[i] + pInitNorm[cc] - 2.0'f32 * pxc[i*c+cc]
          if d < best: best = d
        if c == 1 or best < pmd[i]: pmd[i] = best)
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
  var cT = zeros([D, k])
  var xc = zeros([N, k])
  var nearest = newSeq[int](N)
  let pNearest = cast[ptr UncheckedArray[int]](addr nearest[0])
  let bestDist = empty([N])
  let pd = bestDist.basePtr
  for it in 0..<iters:
    result.nIter = it + 1
    sqRowNorms(result.centers, cNorm)
    for cc in 0..<k:
      for j in 0..<D: cT.basePtr[j * k + cc] = pc[cc * D + j]
    matmul(xc, X, cT)
    let pxc = xc.basePtr
    let pcn = cNorm.basePtr
    # Fuse distance generation and the stable first-minimum selection.
    parallelForWork(N, float64(N)*float64(k), proc(t0,t1: int) {.gcsafe.} =
      for i in t0..<t1:
        var best = 0
        var bv = pn[i] + pcn[0] - 2.0'f32 * pxc[i*k]
        for cc in 1..<k:
          let d = pn[i] + pcn[cc] - 2.0'f32 * pxc[i*k+cc]
          if d < bv: bv = d; best = cc
        pNearest[i] = best
        pd[i] = bv)
    var changed = false
    var inertia: float64 = 0
    for i in 0..<N:
      let best = pNearest[i]
      if assign[i] != best: changed = true
      assign[i] = best
      inertia += float64(pd[i])
    result.inertia = Scalar(inertia)
    if not changed: break
    var counts = newSeq[int](k)
    for cc in 0..<k*D: pc[cc] = 0.0'f32
    let px = X.basePtr
    if k > 1 and float64(N)*float64(D) >= 65536.0 and parallelCapacity() > 1:
      for a in assign: inc counts[a]
      var offsets = newSeq[int](k+1)
      for cc in 0..<k: offsets[cc+1] = offsets[cc]+counts[cc]
      var cursor = newSeq[int](k)
      for cc in 0..<k: cursor[cc] = offsets[cc]
      var rows = newSeq[int](N)
      for i,a in assign:
        rows[cursor[a]] = i
        inc cursor[a]
      let pOffsets = cast[ptr UncheckedArray[int]](addr offsets[0])
      let pRows = cast[ptr UncheckedArray[int]](addr rows[0])
      parallelForWork(k, float64(N)*float64(D), proc(t0,t1: int) {.gcsafe.} =
        for cc in t0..<t1:
          for ri in pOffsets[cc]..<pOffsets[cc+1]:
            axpyPS(offsetPtr(pc,cc*D),offsetPtr(px,pRows[ri]*D),1.0'f32,D))
    else:
      for i in 0..<N:
        let a = assign[i]
        inc counts[a]
        axpyPS(offsetPtr(pc,a*D),offsetPtr(px,i*D),1.0'f32,D)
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
  if X==nil or X.shape.len!=2 or m.centers==nil or m.k<1 or
     m.centers.shape!= @[m.k,X.shape[1]]:
    raise newException(ValueError,"KMeans feature mismatch")
  let X=X.contiguous; let centers=m.centers.contiguous
  let N = X.shape[0]
  let D = X.shape[1]
  var cT = zeros([D, m.k])
  let pc = centers.basePtr
  for cc in 0..<m.k:
    for j in 0..<D: cT.basePtr[j * m.k + cc] = pc[cc * D + j]
  var xc = zeros([N, m.k])
  matmul(xc, X, cT)
  var xNorm = zeros([N])
  var cNorm = zeros([m.k])
  sqRowNorms(X, xNorm)
  sqRowNorms(centers, cNorm)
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
