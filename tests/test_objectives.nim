## Qualification objectifs MLM et corruption de spans (TokenIds).
import std/math
import nimml

setGlobalSeed(11)

proc countNonIgnore(labels: TokenIds; ignoreId: int): int =
  for id in labels.data:
    if int(id) != ignoreId: inc result

block mlm_basic:
  let rng = newRng(42)
  let toks = tokenIdsBatched(@[@[1, 2, 3, 4, 5, 6, 7, 8],
                               @[8, 7, 6, 5, 4, 3, 2, 1]])
  let batch = maskLanguageModeling(toks, vocab = 32, maskId = 0, rng = rng,
                                   maskProb = 0.5, padId = -1, ignoreId = -100)
  doAssert batch.input.shape == @[2, 8]
  doAssert batch.labels.shape == @[2, 8]
  doAssert batch.maskCount == countNonIgnore(batch.labels, -100)
  doAssert batch.maskCount > 0
  doAssert batch.lengths == @[8, 8]
  ## Chaque label non-ignoré égale le token d'origine.
  for i in 0..<toks.numel:
    if int(batch.labels.data[i]) != -100:
      doAssert batch.labels.data[i] == toks.data[i]
      let inp = int(batch.input.data[i])
      doAssert inp == 0 or inp == int(toks.data[i]) or (inp > 0 and inp < 32)

block mlm_respects_pad_and_special:
  let rng = newRng(7)
  let toks = tokenIdsBatched(@[@[1, 2, 3, 0, 0]])  # padId = 0
  let batch = maskLanguageModeling(toks, vocab = 16, maskId = 15, rng = rng,
                                   maskProb = 0.9, padId = 0, ignoreId = -100,
                                   specialIds = [1])
  doAssert batch.lengths == @[3]
  for i in 3..<5:
    doAssert int(batch.labels.data[i]) == -100
    doAssert int(batch.input.data[i]) == 0
  ## Token spécial 1 jamais supervisé.
  doAssert int(batch.labels.data[0]) == -100

block span_corruption_shape:
  let rng = newRng(99)
  let toks = tokenIdsBatched(@[@[10, 11, 12, 13, 14, 15, 16, 17],
                               @[20, 21, 22, 23, 24, 25, 26, 27]])
  let batch = spanCorruption(toks, vocab = 100, sentinelStart = 90, eosId = 1,
                             rng = rng, noiseDensity = 0.4, meanSpanLen = 2.0,
                             padId = -1, ignoreId = -100)
  doAssert batch.input.shape[0] == 2
  doAssert batch.labels.shape[0] == 2
  doAssert batch.spanCount > 0
  for b in 0..<2:
    doAssert batch.lengths[b] > 0 and batch.lengths[b] <= batch.input.shape[1]
    doAssert batch.labelLengths[b] > 0 and
             batch.labelLengths[b] <= batch.labels.shape[1]
    ## Dernier label utile = eos.
    let last = batch.labels.data[b * batch.labels.shape[1] + batch.labelLengths[b] - 1]
    doAssert int(last) == 1
    ## Au moins une sentinelle dans l'encodeur.
    var hasSent = false
    for i in 0..<batch.lengths[b]:
      let id = int(batch.input.data[b * batch.input.shape[1] + i])
      if id >= 90 and id < 100: hasSent = true
    doAssert hasSent

block span_with_padding:
  let rng = newRng(3)
  let toks = tokenIdsBatched(@[@[5, 6, 7, 8, 0, 0]])
  let batch = spanCorruption(toks, vocab = 50, sentinelStart = 40, eosId = 2,
                             rng = rng, noiseDensity = 0.5, meanSpanLen = 2.0,
                             padId = 0, ignoreId = -100)
  doAssert batch.lengths[0] > 0
  ## Padding encodeur à droite si présent.
  let te = batch.input.shape[1]
  for i in batch.lengths[0]..<te:
    doAssert int(batch.input.data[i]) == 0

block mlm_to_masked_loss:
  let rng = newRng(123)
  let toks = tokenIdsBatched(@[@[1, 2, 3, 4, 5, 6]])
  let batch = maskLanguageModeling(toks, vocab = 20, maskId = 0, rng = rng,
                                   maskProb = 0.6)
  let labels = mlmLabelsTensor(batch)
  ## Logits fictifs : one-hot soft sur le label.
  let logits = zeros([1, 6, 20])
  for i in 0..<6:
    let y = int(batch.labels.data[i])
    if y == -100: continue
    logits.basePtr[i * 20 + y] = 5.0'f32
  let loss = maskedTokenLoss(logits, labels, ignoreId = -100)
  doAssert loss.count == batch.maskCount
  doAssert loss.loss >= 0.0 and loss.loss < Inf

echo "test_objectives: ok"
