## Qualification RNN / GRU / LSTM : formes, parité, différences finies, reprise.
import std/[math, os]
import nimml

proc close(a, b: float32, tol = 1e-4'f32) =
  doAssert abs(a - b) <= tol + 1e-4'f32 * max(abs(a), abs(b)), $a & " != " & $b

proc closeT(a, b: Tensor, tol = 1e-4'f32) =
  doAssert a.shape == b.shape, $a.shape & " vs " & $b.shape
  for i in 0..<a.numel:
    close(a.basePtr[i], b.basePtr[i], tol)

proc gradCheckRecurrent(name: string, l: RecurrentLayer, x: Tensor,
                        tol = 5e-2'f32): bool =
  ## Différences finies sur un sous-ensemble d'entrées (smoke numérique).
  var xp = empty(x.shape)
  xp.copyInto(x)
  let y = forward(l, xp)
  var seed = ones(y.shape)
  zeroLayerGrads(l)
  let gx = backward(l, seed)
  let eps = 1e-3'f32
  # Sonde quelques indices (coin + milieu) pour rester rapide.
  var idxs: seq[int] = @[0, x.numel div 2, x.numel - 1]
  if x.numel > 8:
    idxs.add(x.shape[2]) # un offset temporel
  result = true
  for i in idxs:
    if i < 0 or i >= x.numel: continue
    let old = xp.basePtr[i]
    xp.basePtr[i] = old + eps
    var yp: float32 = 0
    let y1 = forward(l, xp)
    for k in 0..<y1.numel: yp += y1.basePtr[k]
    xp.basePtr[i] = old - eps
    var ym: float32 = 0
    let y0 = forward(l, xp)
    for k in 0..<y0.numel: ym += y0.basePtr[k]
    xp.basePtr[i] = old
    let num = (yp - ym) / (2.0'f32 * eps)
    let ana = gx.basePtr[i]
    if abs(ana - num) > tol * max(1.0'f32, max(abs(ana), abs(num))):
      echo "FAIL ", name, " i=", i, " ana=", ana, " num=", num
      result = false
      break
  if result: echo "OK ", name

block shapes_rnn_gru_lstm:
  setGlobalSeed(1)
  var x = empty([2, 5, 4])
  x.randomUniformInPlace(-0.3, 0.3)
  for (name, l) in [
    ("rnn", rnnLayer(4, 6)),
    ("gru", gruLayer(4, 6)),
    ("lstm", lstmLayer(4, 6))
  ]:
    let y = forward(l, x)
    doAssert y.shape == @[2, 6], name & " " & $y.shape
    zeroLayerGrads(l)
    let gx = backward(l, ones(y.shape))
    doAssert gx.shape == @[2, 5, 4], name & " gx " & $gx.shape
    doAssert l.grads[0].shape[0] == 4
    doAssert l.grads[1].shape[0] == 6
    echo "OK shapes ", name

block finite_diff_smoke:
  setGlobalSeed(2)
  var x = empty([1, 3, 3])
  x.randomUniformInPlace(-0.2, 0.2)
  doAssert gradCheckRecurrent("RNN", rnnLayer(3, 4), x)
  doAssert gradCheckRecurrent("GRU", gruLayer(3, 4), x)
  doAssert gradCheckRecurrent("LSTM", lstmLayer(3, 4), x)

block buffer_reuse_no_alloc_growth:
  setGlobalSeed(3)
  let l = gruLayer(8, 16)
  var x = empty([4, 10, 8])
  x.randomUniformInPlace(-0.5, 0.5)
  let gy = ones([4, 16])
  discard forward(l, x)
  zeroLayerGrads(l)
  discard backward(l, gy)
  resetBufferAllocCount()
  for _ in 0..<5:
    discard forward(l, x)
    zeroLayerGrads(l)
    discard backward(l, gy)
  # Sorties forward/backward copiées (2/pas) ; zéro alloc hors ces copies.
  let got = bufferAllocCount()
  doAssert got == 10, "attendu 10 allocs sorties (2×5), got=" & $got
  echo "OK buffer reuse allocs=", got

block sequence_classifier_fit:
  setGlobalSeed(11)
  # Données synthétiques : classe = signe de la somme sur T.
  let n = 64
  let T = 6
  let d = 4
  var X = empty([n, T, d])
  var Y = empty([n, 1])
  X.randomUniformInPlace(-1.0, 1.0)
  for i in 0..<n:
    var s: float32 = 0
    for t in 0..<T:
      for j in 0..<d: s += X.basePtr[(i * T + t) * d + j]
    Y.basePtr[i] = if s > 0: 1.0'f32 else: 0.0'f32
  let ds = tensorDataset(X, Y)
  let dl = dataLoader(ds, 16, shuffle = true, dropLast = true, rng = newRng(11))
  let m = sequenceClassifier(d, 12, 1, rkGru, "sigmoid")
  configure(m, adam(lr = 0.05'f32), lossBCE(), prepareOptimizations = true)
  let hist = fit(m, dl, epochs = 8, verbose = false)
  doAssert hist.trainLoss[^1] < hist.trainLoss[0] or hist.trainLoss[^1] < 0.7
  echo "OK classifier fit loss=", hist.trainLoss[^1]

block resume_checkpoint:
  setGlobalSeed(9)
  let m = sequenceClassifier(3, 5, 2, rkLstm)
  for p in m.params: p.randomNormalInPlace(0.0, 0.1)
  let dir = getTempDir() / "nimml_rnn_ckpt"
  createDir(dir)
  let path = dir / "rnn.safetensors"
  saveModel(m, path)
  let m2 = sequenceClassifier(3, 5, 2, rkLstm)
  for p in m2.params: p.fill(0.0)
  loadModel(m2, path)
  for i in 0..<m.params.len:
    closeT(m.params[i], m2.params[i])
  var x = empty([2, 4, 3])
  x.randomUniformInPlace(-0.2, 0.2)
  closeT(forward(m.layers[0], x), forward(m2.layers[0], x), 1e-5)
  echo "OK resume"

echo "test_recurrent: OK"
