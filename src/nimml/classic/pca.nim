## PCA : covariance par GEMM + eigh (Jacobi, T3), projection sur top-k.
import std/[math, algorithm]
import ../core/[alloc, tensor]
import ../ops/[gemm, linalg, simd]

type
  PCA* = object
    mean*: Tensor          # [D]
    components*: Tensor    # [D, k] : vecteurs propres en colonnes
    explained*: seq[float] # ratio de variance expliquée
    totalVar*: float

proc fitPCA*(X: Tensor, k: int): PCA =
  doAssert X.shape.len == 2
  let N = X.shape[0]
  let D = X.shape[1]
  doAssert k >= 1 and k <= D
  result.mean = zeros([D])
  let pm = result.mean.basePtr
  let px = X.basePtr
  for i in 0..<N:
    axpyPS(pm, offsetPtr(px, i * D), 1.0'f32, D)
  scalePS(pm, pm, 1.0'f32 / Scalar(N), D)
  var Xc = empty([N, D])
  let pxc = Xc.basePtr
  for i in 0..<N:
    for j in 0..<D: pxc[i * D + j] = px[i * D + j] - pm[j]
  var XcT = empty([D, N])
  transpose2D(XcT, Xc)
  var cov = zeros([D, D])
  matmul(cov, XcT, Xc)
  let pc = cov.basePtr
  let inv = 1.0'f32 / Scalar(max(1, N - 1))
  for i in 0..<D * D: pc[i] *= inv
  var vals, vecs: Tensor
  eigh(cov, vals, vecs, maxSweeps = 40)
  var order = newSeq[int](D)
  for i in 0..<D: order[i] = i
  let pv = vals.basePtr
  sort(order, proc(a, b: int): int = cmp(pv[b], pv[a]))  # décroissant
  result.totalVar = 0.0
  for i in 0..<D: result.totalVar += float64(max(pv[i], 0.0'f32))
  result.components = zeros([D, k])
  let pcomp = result.components.basePtr
  let pvec = vecs.basePtr
  result.explained = newSeq[float](k)
  for c in 0..<k:
    let ei = order[c]
    result.explained[c] = float64(max(pv[ei], 0.0'f32)) / max(result.totalVar, 1e-12)
    for j in 0..<D:
      pcomp[j * k + c] = pvec[j * D + ei]

proc pcaTransform*(p: PCA, X: Tensor): Tensor =
  ## [N, D] → [N, k]
  let N = X.shape[0]
  let D = X.shape[1]
  let k = p.components.shape[1]
  var Xc = empty([N, D])
  let px = X.basePtr
  let pxc = Xc.basePtr
  let pm = p.mean.basePtr
  for i in 0..<N:
    for j in 0..<D: pxc[i * D + j] = px[i * D + j] - pm[j]
  result = zeros([N, k])
  matmul(result, Xc, p.components)

proc pcaInverse*(p: PCA, Z: Tensor): Tensor =
  ## Reconstruction [N, k] → [N, D] (approximation rang-k)
  let N = Z.shape[0]
  let D = p.components.shape[0]
  let k = p.components.shape[1]
  var CT = empty([k, D])
  transpose2D(CT, p.components)
  result = zeros([N, D])
  matmul(result, Z, CT)
  let pr = result.basePtr
  let pm = p.mean.basePtr
  for i in 0..<N:
    for j in 0..<D: pr[i * D + j] += pm[j]
