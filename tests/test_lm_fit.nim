## Qualification : entraînement LM via configure / fit (F-API4).
import std/math
import nimml

proc close(a, b: float64, atol = 1e-5, rtol = 1e-4): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

proc tokenTensor(ids: openArray[int]): Tensor =
  result = empty([1, ids.len])
  for i, id in ids:
    result.basePtr[i] = Scalar(id)

proc tokenBatch(rows: seq[seq[int]]): Tensor =
  let t = rows[0].len
  result = empty([rows.len, t])
  for b, row in rows:
    doAssert row.len == t
    for i, id in row:
      result.basePtr[b * t + i] = Scalar(id)

block token_lm_dataset_shift:
  let tokens = tokenBatch(@[@[1, 2, 3, 4], @[2, 3, 4, 5]])
  let ds = tokenLmDataset(tokens)
  doAssert ds.len == 2
  let (x0, y0) = ds.get(0)
  doAssert x0.shape == @[3]
  doAssert y0.shape == @[3]
  doAssert int(x0.basePtr[0]) == 1 and int(y0.basePtr[0]) == 2
  doAssert int(x0.basePtr[2]) == 3 and int(y0.basePtr[2]) == 4

block loss_masked_token_matches:
  let cfg = transformerConfig(8, 2, 16, true)
  let lm = languageModel(6, 8, 1, cfg)
  let tokens = tokenTensor([1, 2, 3, 4, 1, 2])
  let s = shiftTokens(tokens)
  lm.training = false
  let logits = lm.forwardMasked(s.input, s.lengths)
  let direct = maskedTokenLoss(logits, s.labels)
  let loss = lossMaskedToken()
  doAssert close(float64(computeValue(loss, logits, s.labels)), direct.loss)
  let g = computeGrad(loss, logits, s.labels)
  doAssert g.shape == logits.shape
  var diff = 0.0
  for i in 0..<g.numel:
    diff += abs(float64(g.basePtr[i] - direct.grad.basePtr[i]))
  doAssert diff < 1e-5

block fit_lm_overfit_tiny:
  setGlobalSeed(7)
  let cfg = transformerConfig(8, 2, 16, true)
  let lm = languageModel(6, 8, 1, cfg)
  let tokens = tokenBatch(@[
    @[1, 2, 3, 4, 1, 2],
    @[2, 3, 4, 1, 2, 3],
    @[3, 4, 1, 2, 3, 4],
    @[1, 2, 3, 4, 1, 2],
  ])
  let ds = tokenLmDataset(tokens)
  let dl = dataLoader(ds, batchSize = 2, shuffle = false)
  # prepareOptimizations remplace Layer.grads sur le Model sans suivre
  # les pointeurs `attach` enfants — laisser false pour les LM composés.
  let m = configureLanguageModel(lm, adamw(lr = 0.05'f32, wd = 0.0'f32))
  doAssert isConfigured(m)
  doAssert m.name == "LanguageModel"
  let before = evaluateLanguageModel(lm, tokenTensor([1, 2, 3, 4, 1, 2])).loss
  let hist = fit(m, dl, epochs = 60, verbose = false)
  doAssert hist.trainLoss.len == 60
  doAssert hist.trainLoss[^1] < hist.trainLoss[0] * 0.5
  let after = evaluateLanguageModel(lm, tokenTensor([1, 2, 3, 4, 1, 2])).loss
  doAssert after < before * 0.5
  # révision incrémentée (caches invalidés)
  doAssert lm.revision > 0

block metric_token_accuracy:
  var logits = zeros([1, 2, 3])
  # pos0 → class 1, pos1 → class 2
  logits.basePtr[1] = 5.0
  logits.basePtr[5] = 5.0
  var y = zeros([1, 2])
  y.basePtr[0] = 1
  y.basePtr[1] = 2
  doAssert close(tokenAccuracy(logits, y), 1.0)
  let m = metricTokenAccuracy()
  reset(m)
  update(m, logits, y)
  doAssert close(float64(result(m)), 1.0)

echo "test_lm_fit: ok"
