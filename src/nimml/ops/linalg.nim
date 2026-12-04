## Algèbre linéaire dense : LU, solve, inv, Cholesky, Jacobi eigh.
import std/math
import ../core/tensor
import ./simd

proc transpose2D*(dst, src: Tensor) =
  doAssert src.shape.len == 2 and dst.shape.len == 2
  let M = src.shape[0]; let N = src.shape[1]
  doAssert dst.shape == @[N, M]
  let sc = src.contiguous
  let ps = sc.basePtr; let pd = dst.basePtr
  const BS = 32
  var bi = 0
  while bi < M:
    let mi = min(BS, M - bi)
    var bj = 0
    while bj < N:
      let nj = min(BS, N - bj)
      for i in bi ..< bi + mi:
        for j in bj ..< bj + nj:
          pd[j * M + i] = ps[i * N + j]
      bj += BS
    bi += BS

proc lu*(A: Tensor, pivot: var seq[int]): int =
  ## LU en place, pivot partiel. Retourne 0 si succès, 1 si singulière.
  doAssert A.shape.len == 2 and A.shape[0] == A.shape[1]
  let n = A.shape[0]
  pivot = newSeq[int](n)
  let p = A.basePtr
  for k in 0..<n:
    var maxv = abs(p[k * n + k])
    var maxi = k
    for i in k + 1 ..< n:
      let v = abs(p[i * n + k])
      if v > maxv: maxv = v; maxi = i
    pivot[k] = maxi
    if maxv < 1e-20: return 1
    if maxi != k:
      for j in 0..<n: swap(p[k * n + j], p[maxi * n + j])
    let akk = p[k * n + k]
    let len = n - k - 1
    if len <= 0: continue
    let rowk = offsetPtr(p, k * n + k + 1)
    # séquentiel : dépendances entre lignes OK, axpyPS suffit
    for ii in 0..<len:
      let i = k + 1 + ii
      let lik = p[i * n + k]
      if lik != 0.0:
        let f = lik / akk
        p[i * n + k] = f
        axpyPS(offsetPtr(p, i * n + k + 1), rowk, -f, n - k - 1)
  return 0

proc luSolve*(x, LU: Tensor, pivot: seq[int]) =
  ## Résout A x = b ; x = b préremplit (sur place).
  let n = LU.shape[0]
  let pl = LU.basePtr
  let px = x.basePtr
  for k in 0..<n:
    if pivot[k] != k: swap(px[k], px[pivot[k]])
    let yk = px[k]
    if yk != 0.0:
      for i in k + 1 ..< n:
        px[i] -= pl[i * n + k] * yk
  for k in countdown(n - 1, 0):
    let s = px[k] / pl[k * n + k]
    px[k] = s
    if s != 0.0:
      for i in 0..<k:
        px[i] -= pl[i * n + k] * s

proc solve*(A, b: Tensor): Tensor =
  var luA = empty(A.shape); luA.copyInto(A)
  var piv: seq[int]
  if lu(luA, piv) != 0:
    raise newException(ValueError, "solve: matrice singulière")
  result = empty(b.shape); result.copyInto(b)
  luSolve(result, luA, piv)

proc inv*(A: Tensor): Tensor =
  let n = A.shape[0]
  doAssert A.shape.len == 2 and A.shape[1] == n
  var luA = empty(A.shape); luA.copyInto(A)
  var piv: seq[int]
  if lu(luA, piv) != 0:
    raise newException(ValueError, "inv: matrice singulière")
  result = zeros([n, n])
  var e = zeros([n])
  let er = e.basePtr
  let pr = result.basePtr
  for j in 0..<n:
    for i in 0..<n: er[i] = 0.0
    er[j] = 1.0
    luSolve(e, luA, piv)
    for i in 0..<n: pr[i * n + j] = er[i]

proc cholesky*(A: Tensor): Tensor =
  ## A définie positive -> L telle que A = L * L^T.
  doAssert A.shape.len == 2 and A.shape[0] == A.shape[1]
  let n = A.shape[0]
  result = zeros([n, n])
  let pa = A.basePtr
  let pl = result.basePtr
  for j in 0..<n:
    var s = pa[j * n + j]
    if j > 0:
      s -= dotRangePS(offsetPtr(pl, j * n), offsetPtr(pl, j * n), j)
    if s <= 0.0:
      raise newException(ValueError, "cholesky: non définie positive")
    let ljj = sqrt(s)
    pl[j * n + j] = ljj
    let invLjj = 1.0 / ljj
    for i in j + 1 ..< n:
      var t = pa[i * n + j]
      if j > 0:
        t -= dotRangePS(offsetPtr(pl, i * n), offsetPtr(pl, j * n), j)
      pl[i * n + j] = t * invLjj

proc eigh*(A: Tensor, eigvals: var Tensor, eigvecs: var Tensor,
           maxSweeps = 60, tol = 1e-7) =
  ## Diagonalisation symétrique A = V * diag(lambda) * Vᵀ (Jacobi cyclique).
  ## Correctif T9 : Rᵀ·B·R explicite (l'ancienne mise à jour colonnes+miroir
  ## produisait des valeurs propres négatives sur des covariance PSD).
  doAssert A.shape.len == 2 and A.shape[0] == A.shape[1]
  let n = A.shape[0]
  var B = empty(A.shape); B.copyInto(A)
  var V = eye(n)
  let pb = B.basePtr
  let pv = V.basePtr
  for sweepIdx in 0..<maxSweeps:
    discard sweepIdx
    var off = 0.0
    for p in 0..<n:
      for q in p + 1 ..< n:
        let v = pb[p * n + q]
        off += v * v
    if sqrt(off) < tol: break
    for p in 0..<n:
      for q in p + 1 ..< n:
        let apq = pb[p * n + q]
        if abs(apq) < 1e-15: continue
        let app = pb[p * n + p]
        let aqq = pb[q * n + q]
        let theta = (aqq - app) / (2.0 * apq)
        let sg = if theta >= 0.0: 1.0 else: -1.0
        let t = sg / (abs(theta) + sqrt(theta * theta + 1.0))
        let c = 1.0 / sqrt(t * t + 1.0)
        let s = t * c
        # Diagonale + couple (p,q)
        pb[p * n + p] = app - t * apq
        pb[q * n + q] = aqq + t * apq
        pb[p * n + q] = 0.0
        pb[q * n + p] = 0.0
        # Autres entrées des lignes/colonnes p,q
        for i in 0..<n:
          if i == p or i == q: continue
          let bip = pb[i * n + p]
          let biq = pb[i * n + q]
          let nip = c * bip - s * biq
          let niq = s * bip + c * biq
          pb[i * n + p] = nip
          pb[p * n + i] = nip
          pb[i * n + q] = niq
          pb[q * n + i] = niq
        # Accumulateur V := V · R
        for i in 0..<n:
          let vpi = pv[i * n + p]
          let vqi = pv[i * n + q]
          pv[i * n + p] = c * vpi - s * vqi
          pv[i * n + q] = s * vpi + c * vqi
  eigvals = empty([n])
  let pe = eigvals.basePtr
  for i in 0..<n: pe[i] = pb[i * n + i]
  eigvecs = V
