import std/math
import nimml

proc approx(a, b, eps: float): bool =
  abs(a - b) <= eps * max(1.0, max(abs(a), abs(b)))

proc approxMat(a, b: Tensor, eps = 1e-3): bool =
  if a.shape != b.shape: return false
  for i in 0..<a.numel:
    let x = a.basePtr[i]; let y = b.basePtr[i]
    if abs(x - y) > eps * max(1.0, max(abs(x), abs(y))): return false
  true

proc oracleMatmul(a, b: Tensor): Tensor =
  let M = a.shape[0]; let K = a.shape[1]; let N = b.shape[1]
  result = zeros([M, N])
  for i in 0..<M:
    for j in 0..<N:
      var s = 0.0
      for k in 0..<K: s += a[i, k] * b[k, j]
      result[i, j] = s

block gemm_small:
  var A = empty([8, 8]); A.randomUniformInPlace(0.1, 1.0)
  var B = empty([8, 8]); B.randomUniformInPlace(0.1, 1.0)
  let C = zeros([8, 8]); matmul(C, A, B)
  doAssert approxMat(C, oracleMatmul(A, B), 1e-4)

block gemm_awkward:
  ## Correctifs : formes non multiples de MR/NR/KC
  for (M, K, N) in [(7, 13, 5), (8, 257, 8), (129, 513, 17)]:
    var A = empty([M, K]); A.randomUniformInPlace(-0.5, 0.5)
    var B = empty([K, N]); B.randomUniformInPlace(-0.5, 0.5)
    let C = zeros([M, N]); matmul(C, A, B)
    doAssert approxMat(C, oracleMatmul(A, B), 2e-3),
      "gemm fail M=" & $M & " K=" & $K & " N=" & $N

block gemm_rect:
  let M = 200; let K = 300; let N = 150
  let A = full([M, K], 1.0)
  let B = full([K, N], 2.0)
  let C = zeros([M, N]); matmul(C, A, B)
  doAssert approxMat(C, full([M, N], 2.0 * float32(K)), 1e-3)

block gemm_alias_reject:
  let A = full([4, 4], 1.0)
  var raised = false
  try:
    matmul(A, A, A)
  except ValueError:
    raised = true
  doAssert raised

block solve_inv:
  let n = 32
  var A = zeros([n, n])
  for i in 0..<n:
    for j in 0..<n: A[i, j] = if i == j: 4.0 else: 1.0
  let b = full([n], 1.0)
  let x = solve(A, b)
  let y = zeros([n]); matvec(y, A, x)
  doAssert approxMat(y, b, 1e-4)
  let Ai = inv(A)
  let I = zeros([n, n]); matmul(I, A, Ai)
  doAssert approxMat(I, eye(n), 1e-3)

block cholesky:
  let n = 16
  var A = zeros([n, n])
  for i in 0..<n:
    for j in 0..<n: A[i, j] = if i == j: 10.0 else: 0.5
  let L = cholesky(A)
  let LLt = zeros([n, n])
  let Lt = L.transpose.contiguous
  matmul(LLt, L, Lt)
  doAssert approxMat(LLt, A, 1e-3)

block eigen:
  let n = 6
  var A = zeros([n, n])
  for i in 0..<n:
    for j in 0..<n: A[i, j] = if i == j: float32(i + 1) else: 0.0
  var vals, vecs: Tensor
  eigh(A, vals, vecs)
  for i in 0..<n:
    doAssert abs(vals.basePtr[i] - float32(i + 1)) < 1e-4

block tensor_copy_slice:
  let src = arange(12).reshape([3, 4])
  let sl = src.slice(0, 1, 3)  # rows 1..2
  var dst = zeros([2, 4])
  dst.copyInto(sl.contiguous)
  doAssert approx(dst[0, 0], 4.0, 1e-6)
  doAssert approx(dst[1, 3], 11.0, 1e-6)

shutdownPool()
echo "T3 OK"
