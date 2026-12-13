## Parité numérique des accélérations CPU (GEMM pack reuse, residual SIMD, bias fusionné).
import std/math
import nimml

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

block gemm_tile_tails:
  ## Formes non multiples de MR/NR/KC + multi-KC.
  for (M, K, N) in [(7, 13, 5), (8, 257, 17), (129, 513, 33), (16, 16, 16), (64, 64, 64)]:
    var A = empty([M, K]); A.randomUniformInPlace(-0.5, 0.5)
    var B = empty([K, N]); B.randomUniformInPlace(-0.5, 0.5)
    let C = zeros([M, N]); matmul(C, A, B)
    doAssert approxMat(C, oracleMatmul(A, B), 2e-3),
      "gemm fail M=" & $M & " K=" & $K & " N=" & $N

block matmul_accum_parity:
  var A = empty([48, 96]); A.randomUniformInPlace(-0.3, 0.3)
  var B = empty([96, 40]); B.randomUniformInPlace(-0.3, 0.3)
  let C0 = zeros([48, 40])
  matmul(C0, A, B)
  let C1 = full([48, 40], 0.25)
  matmulAccum(C1, A, B)
  let expect = empty([48, 40])
  for i in 0..<expect.numel:
    expect.basePtr[i] = C0.basePtr[i] + 0.25'f32
  doAssert approxMat(C1, expect, 2e-3)

block residual_simd_parity:
  var a = empty([1024]); a.randomUniformInPlace(-2.0, 2.0)
  var b = empty([1024]); b.randomUniformInPlace(-2.0, 2.0)
  let r = trAdd(a, b)
  for i in 0..<1024:
    doAssert abs(r.basePtr[i] - (a.basePtr[i] + b.basePtr[i])) < 1e-6

block seq_linear_bias_fusion:
  let layer = seqLinear(32, 48)
  layer.training = false
  var x = empty([2, 7, 32]); x.randomUniformInPlace(-0.5, 0.5)
  let y = forward(layer, x)
  let rows = 2 * 7
  let x2 = x.contiguous.reshape([rows, 32])
  let refY = zeros([rows, 48])
  matmul(refY, x2, layer.params[0])
  for i in 0..<rows:
    for j in 0..<48:
      refY.basePtr[i*48+j] += layer.params[1].basePtr[j]
  doAssert approxMat(y.contiguous.reshape([rows, 48]), refY, 2e-3)

block dense_bias_fusion:
  let d = dense(16, 24)
  var x = empty([5, 16]); x.randomUniformInPlace(-0.4, 0.4)
  let y = forward(d, x)
  let refY = zeros([5, 24])
  matmul(refY, x, d.W)
  addBiasRows(refY, d.b)
  doAssert approxMat(y, refY, 2e-3)

echo "test_cpu_accel ok"
