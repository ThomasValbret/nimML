## Hygiene fixes from audit v2 (M1–M11 / F* excluding E4/E5).
import std/[math, os, tables, strutils]
import nimml

proc close(a, b: Scalar, tol = 1e-5'f32) =
  doAssert abs(a - b) <= tol, $a & " != " & $b

block unbroadcastContiguous:
  let base = ones([1, 3])
  let broad = base.broadcastTo([2, 3])
  # Non-contiguous broadcast view as gradient input.
  let g = empty([2, 3])
  for i in 0..<6: g.basePtr[i] = Scalar(i + 1)
  let u = unbroadcast(g, [1, 3])
  doAssert u.shape == @[1, 3]
  close(u.basePtr[0], 1 + 4)
  close(u.basePtr[1], 2 + 5)
  close(u.basePtr[2], 3 + 6)
  var rejected = false
  try: discard unbroadcast(ones([2, 2]), [0, high(int), 2])
  except ValueError: rejected = true
  doAssert rejected
  discard broad

block rngUnbiasedBounds:
  let r = newRng(99)
  for n in [1'u32, 2, 3, 5, 7, 100]:
    for _ in 0..<200:
      let x = nextBounded(r, n)
      doAssert x < n
  var rejected = false
  try: discard choice(r, 0)
  except ValueError: rejected = true
  doAssert rejected

block prefetchQualified:
  ## M6r : prefetchDepth > 0 est supporté (voir aussi test_ci_robustesse).
  var X = ones([4, 2])
  var Y = zeros([4, 1])
  let ds = tensorDataset(X, Y)
  let dl = dataLoader(ds, 2, shuffle = false, prefetchDepth = 1)
  var n = 0
  for (xb, yb) in dl.batches():
    doAssert xb.shape[0] == 2
    inc n
  doAssert n == 2
  discard dataLoader(ds, 2, prefetchDepth = 0)

block batchNormAndEmbedding:
  let bn = batchNorm1d(3)
  let x = ones([4, 3])
  bn.training = true
  let y = forward(bn, x)
  doAssert y.shape == @[4, 3]
  zeroLayerGrads(bn)
  discard backward(bn, ones(y.shape))
  doAssert bn.grads[0].numel == 3
  let emb = embedding(5, 2, padId = 0)
  var ids = empty([3])
  ids.basePtr[0] = 1
  ids.basePtr[1] = 1
  ids.basePtr[2] = 0
  let e = forward(emb, ids)
  doAssert e.shape == @[3, 2]
  zeroLayerGrads(emb)
  discard backward(emb, ones(e.shape))
  close(emb.grads[0].basePtr[1 * 2], 2)
  close(emb.grads[0].basePtr[0], 0)

block schedulerBeforeEpoch:
  let opt = adam(lr = 1.0'f32)
  let sch = warmupCosine(opt, warmup = 4, tMax = 10)
  close(lrAt(sch, 0), 0.25'f32)  # (0+1)/4 * base
  close(lrAt(sch, 1), 0.5'f32)

block earlyStopRestoresBest:
  # Toy identity: model that can overfit then be restored via early stop.
  var X = zeros([8, 1])
  var Y = zeros([8, 1])
  for i in 0..<8:
    X.basePtr[i] = Scalar(i)
    Y.basePtr[i] = Scalar(2)  # constant target
  let ds = tensorDataset(X, Y)
  let (tr, va) = trainTestSplit(ds, 0.25'f32, newRng(1))
  let dlTr = dataLoader(tr, 2, shuffle = false, rng = newRng(2))
  let dlVa = dataLoader(va, 2, shuffle = false)
  let m = sequential(dense(1, 1, "fc"))
  # Force a known initial weight that is already near-optimal for constant 2.
  m.layers[0].params[0].fill(0.0)
  m.layers[0].params[1].fill(2.0)
  let before = m.layers[0].params[1].basePtr[0]
  let opt = sgd(lr = 1.0'f32)  # large LR will ruin weights if kept
  discard fit(m, dlTr, lossMSE(), opt, epochs = 6, valDl = dlVa,
              earlyStopPatience = 2, earlyStopMinDelta = 0.0'f32, verbose = false)
  # Best snapshot should have been restored (bias near 2, not blown away forever).
  doAssert abs(m.layers[0].params[1].basePtr[0] - before) < 2.0

block safetensorsDuplicateKeys:
  let path = getTempDir() / "nimml_dup_keys.safetensors"
  # Hand-crafted header with duplicate top-level key "a".
  let header = """{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"""
  var h = header
  while h.len mod 8 != 0: h.add(' ')
  var f: File
  doAssert open(f, path, fmWrite)
  var lenBuf: array[8, char]
  let hl = uint64(h.len)
  for i in 0..<8: lenBuf[i] = char((hl shr (8 * i)) and 255'u64)
  discard f.writeBuffer(addr lenBuf[0], 8)
  discard f.writeBuffer(addr h[0], h.len)
  var payload: array[8, char]
  discard f.writeBuffer(addr payload[0], 8)
  close(f)
  var rejected = false
  try: discard loadF32(path, maxBytes = 1024, maxHeader = 1024)
  except ValueError: rejected = true
  doAssert rejected
  removeFile(path)

echo "mf hygiene OK"
