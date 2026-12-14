## Weight tying, LoRA adapters, LM perplexity evaluation.
import std/[math, os]
import nimml

setGlobalSeed(11)

proc close(a, b: float64, atol = 0.002, rtol = 0.02): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

proc tokenTensor(ids: openArray[int]): Tensor =
  result = empty([1, ids.len])
  for i, id in ids: result.basePtr[i] = Scalar(id)

proc values(shape: openArray[int], scale = 0.2): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar(scale * sin(float64(i + 1) * 1.31))

block weight_tying:
  let emb = tokenEmbedding(8, 4)
  for i in 0..<emb.params[0].numel:
    emb.params[0].basePtr[i] = Scalar(0.01 * float64(i + 1))
  let tiedHead = tiedLmHead(emb)
  tiedHead.params[0].fill(0)
  let free = seqLinear(4, 8, "freeHead")
  transpose2D(free.params[0], emb.params[0])
  free.params[1].fill(0)
  let x = values([2, 3, 4], 0.35)
  tiedHead.training = false
  free.training = false
  let zTied = forward(tiedHead, x)
  let zFree = forward(free, x)
  for i in 0..<zTied.numel:
    doAssert close(float64(zTied.basePtr[i]), float64(zFree.basePtr[i]), 1e-5, 1e-5)
  # Gradients accumulate into the shared embedding table.
  tiedHead.training = true
  zeroLayerGrads(tiedHead)
  zeroLayerGrads(emb)
  let zTrain = forward(tiedHead, x)
  discard backward(tiedHead, values(zTrain.shape, 0.5))
  var norm = 0.0
  for i in 0..<emb.grads[0].numel:
    norm += abs(float64(emb.grads[0].basePtr[i]))
  doAssert norm > 0
  let cfg = transformerConfig(4, 2, 6, true)
  let lm = languageModel(8, 8, 1, cfg, tieEmbeddings = true)
  doAssert lm.tiedEmbeddings
  doAssert lm.head of TiedLmHeadLayer
  doAssert lm.head.params.len == 1 # bias only
  var seen: seq[pointer]
  for p in lm.params:
    let addrP = cast[pointer](unsafeBuf(p))
    for s in seen: doAssert s != addrP, "tied weight listed twice"
    seen.add(addrP)
  lm.training = true
  zeroLayerGrads(lm)
  let ids = tokenTensor([1, 2, 3])
  let logits = lm.forwardMasked(ids, @[3])
  discard backward(lm, values(logits.shape, 0.4))
  var eNorm = 0.0
  for i in 0..<lm.backbone.embedding.grads[0].numel:
    eNorm += abs(float64(lm.backbone.embedding.grads[0].basePtr[i]))
  doAssert eNorm > 0

block lora_wrap_merge_save:
  setGlobalSeed(3)
  let base = seqLinear(4, 5, "proj")
  for i in 0..<base.params[0].numel:
    base.params[0].basePtr[i] = Scalar(0.05 * float64(i + 1))
  base.params[1].fill(0)
  let lora = wrapLora(base, rank = 2, alpha = 4.0'f32, freezeBase = true)
  doAssert lora.params.len == 2
  doAssert lora.scale == 2.0'f32 # α/r
  # Zero B ⇒ forward equals base.
  lora.training = false
  base.training = false
  let x = values([2, 3, 4], 0.4)
  let y0 = forward(base, x)
  let y1 = forward(lora, x)
  for i in 0..<y0.numel:
    doAssert close(float64(y0.basePtr[i]), float64(y1.basePtr[i]), 1e-6, 1e-6)
  # Non-zero adapters change the output; merge folds them.
  for i in 0..<lora.params[1].numel:
    lora.params[1].basePtr[i] = Scalar(0.02 * float64((i mod 5) + 1))
  let yLora = forward(lora, x)
  var diff = 0.0
  for i in 0..<y0.numel: diff += abs(float64(yLora.basePtr[i] - y0.basePtr[i]))
  doAssert diff > 1e-4
  let path = getTempDir() / "nimml_lora_test.safetensors"
  saveLora(lora, path)
  let lora2 = wrapLora(seqLinear(4, 5), rank = 2, alpha = 4.0'f32)
  loadLora(lora2, path)
  for i in 0..<lora.params[0].numel:
    doAssert lora2.params[0].basePtr[i] == lora.params[0].basePtr[i]
  for i in 0..<lora.params[1].numel:
    doAssert lora2.params[1].basePtr[i] == lora.params[1].basePtr[i]
  removeFile(path)
  mergeLora(lora)
  doAssert lora.merged
  let yMerged = forward(lora, x)
  for i in 0..<yLora.numel:
    doAssert close(float64(yLora.basePtr[i]), float64(yMerged.basePtr[i]), 1e-5, 1e-5)
  # Finite-diff on adapter params (freezeBase).
  setGlobalSeed(9)
  let b = seqLinear(3, 2)
  let ad = wrapLora(b, rank = 1, alpha = 1.0'f32, freezeBase = true)
  for i in 0..<ad.params[1].numel: ad.params[1].basePtr[i] = 0.1'f32
  let xin = values([1, 2, 3], 0.3)
  ad.training = true
  zeroLayerGrads(ad)
  zeroLayerGrads(b)
  let g = values(forward(ad, xin).shape, 0.6)
  discard backward(ad, g)
  const eps = 0.001'f32
  for k in 0..1:
    for i in 0..<ad.params[k].numel:
      let v = ad.params[k].basePtr[i]
      ad.params[k].basePtr[i] = v + eps
      ad.training = false
      let a = block:
        var s = 0.0
        let y = forward(ad, xin)
        for j in 0..<y.numel: s += float64(y.basePtr[j]) * float64(g.basePtr[j])
        s
      ad.params[k].basePtr[i] = v - eps
      let bb = block:
        var s = 0.0
        let y = forward(ad, xin)
        for j in 0..<y.numel: s += float64(y.basePtr[j]) * float64(g.basePtr[j])
        s
      ad.params[k].basePtr[i] = v
      ad.training = true
      doAssert close(float64(ad.grads[k].basePtr[i]), (a - bb) / (2.0 * float64(eps)),
                     0.05, 0.1)

block lora_on_lm_head:
  let cfg = transformerConfig(4, 2, 6, true)
  let m = languageModel(6, 8, 1, cfg)
  let ad = attachLoraHead(m, rank = 2, alpha = 2.0'f32)
  doAssert m.loraHead == ad
  let tokens = tokenTensor([1, 2, 3, 4])
  m.training = true
  zeroLayerGrads(m)
  let loss = maskedTokenLoss(m.forwardMasked(tokens, @[4]),
                             tokenTensor([2, 3, 4, 1]))
  discard backward(m, loss.grad)
  # B starts at 0 ⇒ ∂L/∂A = 0, but ∂L/∂B must be nonzero when A is random.
  var bNorm = 0.0
  for i in 0..<ad.grads[1].numel: bNorm += abs(float64(ad.grads[1].basePtr[i]))
  doAssert bNorm > 0

block lora_tied_merge_refused:
  let cfg = transformerConfig(4, 2, 6, true)
  let m = languageModel(6, 8, 1, cfg, tieEmbeddings = true)
  let ad = attachLoraHead(m, rank = 2, alpha = 4.0'f32)
  var refused = false
  try: mergeLora(ad)
  except ValueError: refused = true
  doAssert refused

block lm_eval_perplexity:
  let cfg = transformerConfig(4, 2, 8, true)
  let m = languageModel(5, 8, 1, cfg)
  m.training = false
  let tokens = tokenTensor([1, 2, 3, 1, 2])
  let one = evaluateLanguageModel(m, tokens)
  doAssert one.tokens > 0 and one.batches == 1
  doAssert close(one.perplexity, exp(one.loss), 1e-9, 1e-9)
  doAssert one.perplexity >= 1.0
  let multi = lmEvalLoop(m, [tokens, tokenTensor([2, 1, 3, 2])], seed = 7)
  doAssert multi.batches == 2 and multi.tokens > one.tokens
  doAssert multi.perplexity == perplexity(multi.loss)
  # Uniform logits over V ⇒ NLL = ln(V) on a zeroed head+emb path is hard;
  # check deterministic reseed instead.
  let a = lmEvalLoop(m, [tokens], seed = 99)
  let b = lmEvalLoop(m, [tokens], seed = 99)
  doAssert a.loss == b.loss and a.perplexity == b.perplexity

echo "LM extensions (tying/LoRA/eval): all tests passed"
