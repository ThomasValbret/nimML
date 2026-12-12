## Audit leftovers: M5 integer token IDs, F2 SIMD log, F4 CART complexity.
import std/math
import nimml

setGlobalSeed(7)

proc close(a, b: float64, atol = 1e-5, rtol = 1e-5): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

block m5_token_ids_roundtrip:
  let ids = tokenIds([2, 3], [1, 2, 0, 4, 5, 3])
  doAssert ids.shape == @[2, 3]
  doAssert ids.numel == 6
  doAssert int(ids[0]) == 1 and int(ids[5]) == 3
  let t = ids.toTensor()
  let back = tokenIdsFromTensor(t, vocab = 8)
  for i in 0..<6:
    doAssert back[i] == ids[i]
  echo "✔ M5 TokenIds ↔ Tensor roundtrip"

block m5_beyond_float_exact_range:
  doAssert MaxTokenVocab > ExactFloatTokenLimit
  doAssert checkedTokenId(ExactFloatTokenLimit + 99,
                          ExactFloatTokenLimit + 200) == ExactFloatTokenLimit + 99
  let huge = tokenIds([1, 2], [ExactFloatTokenLimit + 3, 0])
  var raised = false
  try: discard huge.toTensor()
  except ValueError: raised = true
  doAssert raised, "toTensor must reject ids past ExactFloatTokenLimit"
  echo "✔ M5 IDs past float32 exact range"

block m5_embedding_integer_path:
  let emb = tokenEmbedding(32, 4, padId = 0)
  let ids = tokenIds([1, 3], [7, 0, 7])
  let y = embedTokens(emb, ids)
  doAssert y.shape == @[1, 3, 4]
  for j in 0..<4:
    doAssert y.basePtr[j] == emb.params[0].basePtr[7 * 4 + j]
    doAssert y.basePtr[4 + j] == 0 # pad
    doAssert y.basePtr[8 + j] == emb.params[0].basePtr[7 * 4 + j]
  zeroLayerGrads(emb)
  discard backward(emb, ones(y.shape))
  for j in 0..<4:
    doAssert emb.grads[0].basePtr[7 * 4 + j] == 2
    doAssert emb.grads[0].basePtr[j] == 0
  # Tensor bridge still works for ids inside the exact float range.
  let y2 = forward(emb, ids.toTensor())
  for i in 0..<y.numel:
    doAssert y2.basePtr[i] == y.basePtr[i]
  echo "✔ M5 embedTokens + Tensor bridge"

block m5_generate_uses_integer_path:
  let cfg = transformerConfig(8, 2, 16, causal = true)
  let m = languageModel(17, 8, 1, cfg, padId = 0)
  let gen = generate(m, [1, 2], 2, temperature = 0)
  doAssert gen.len == 4
  echo "✔ M5 generate via TokenIds step"

block f2_log_matches_libm:
  var a = empty([64])
  var logged = empty([64])
  for i in 0..<64:
    a.basePtr[i] = Scalar(exp(float64(i - 32) * 0.15))
  logPS(logged.basePtr, a.basePtr, 64)
  for i in 0..<64:
    let got = float64(logged.basePtr[i])
    let expv = ln(float64(a.basePtr[i]))
    doAssert close(got, expv, 2e-5, 2e-5),
      "logPS mismatch at " & $i & ": " & $got & " vs " & $expv
  # Special: ln(2) historically broken (~1.6) in the bad Cephes port.
  var two = empty([8])
  var logTwo = empty([8])
  for i in 0..<8: two.basePtr[i] = 2
  logPS(logTwo.basePtr, two.basePtr, 8)
  for i in 0..<8:
    doAssert close(float64(logTwo.basePtr[i]), ln(2.0), 1e-6, 1e-6)
  echo "✔ F2 logPS ≈ libm (incl. ln2)"

block f4_cart_xor_and_depth_cap:
  var X = empty([8, 2])
  var Y = empty([8, 1])
  let pts = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0],
             [0.1, 0.05], [0.05, 0.9], [0.9, 0.1], [0.95, 0.95]]
  for i in 0..<8:
    X.basePtr[i * 2] = pts[i][0]
    X.basePtr[i * 2 + 1] = pts[i][1]
    let a = int(pts[i][0] + 0.5)
    let b = int(pts[i][1] + 0.5)
    Y.basePtr[i] = Scalar(a xor b)
  let t = fitDecisionTree(X, Y, tkClassify, maxDepth = 4, minSamples = 1)
  let pred = predictTree(t, X)
  for i in 0..<8:
    doAssert abs(pred.basePtr[i] - Y.basePtr[i]) < 1e-6
  var bad = false
  try:
    discard fitDecisionTree(X, Y, tkClassify, maxDepth = MaxTreeDepth + 1)
  except ValueError:
    bad = true
  doAssert bad
  echo "✔ F4 CART XOR + maxDepth cap"

block f4_cart_incremental_split_regression:
  # Larger N stresses the former O(N²) right-side rescans.
  const N = 200
  var X = empty([N, 2])
  var Y = empty([N, 1])
  for i in 0..<N:
    let x0 = float64(i mod 20) * 0.1
    let x1 = float64(i div 20) * 0.1
    X.basePtr[i * 2] = x0
    X.basePtr[i * 2 + 1] = x1
    Y.basePtr[i] = Scalar(x0 + 2.0 * x1)
  let t = fitDecisionTree(X, Y, tkRegress, maxDepth = 6, minSamples = 4)
  let pred = predictTree(t, X)
  var sse = 0.0
  var sst = 0.0
  var mean = 0.0
  for i in 0..<N: mean += float64(Y.basePtr[i])
  mean /= float64(N)
  for i in 0..<N:
    let e = float64(pred.basePtr[i]) - float64(Y.basePtr[i])
    sse += e * e
    let d = float64(Y.basePtr[i]) - mean
    sst += d * d
  let r2 = 1.0 - sse / sst
  doAssert r2 > 0.95, "CART regression R²=" & $r2
  echo "✔ F4 CART regression N=200 R²=", r2

echo "M5/F2/F4 OK"
