## T15 — LM / classifier / seq2seq + génération + pertes tokens.
import std/math
import ../../../core/[alloc,tensor,token_ids]
import ../../../ops/gemm
import ../../layer
import ../../../optim/optimizer
import ../../../data/rng
import ../../../nlp/sampling
import ../../[transformer_ops,attention,transformer]
export samplingConfig, SamplingConfig, sampleToken, BeamHypothesis, beamSearch,
       beamSearchStep, applyPenalties

type TokenBackbone* = ref object of Layer
  cfg*: TransformerConfig
  embedding*: TokenEmbeddingLayer
  position*: PositionLayer
  blocks*: seq[TransformerBlockLayer]
  norm*: SeqNormLayer

proc tokenBackbone*(vocab,maxLen,depth: int,cfg: TransformerConfig,
                    pos = pkLearned,padId = -1): TokenBackbone =
  trCheck(depth > 0,"empty backbone")
  result = TokenBackbone(name: "tokenBackbone",training: true,cfg: cfg)
  result.embedding = tokenEmbedding(vocab,cfg.d,padId)
  result.position = positionLayer(cfg.d,maxLen,pos)
  attach(result,result.embedding); attach(result,result.position)
  for i in 0..<depth:
    let b = transformerBlock(cfg)
    result.blocks.add(b); attach(result,b)
  result.norm = seqNorm(cfg.d,cfg.norm,cfg.eps)
  attach(result,result.norm)

proc forwardMasked*(m: TokenBackbone,ids: TokenIds,lengths: seq[int]): Tensor =
  m.embedding.training = m.training; m.position.training = m.training
  m.norm.training = m.training
  result = forward(m.position,embedTokens(m.embedding,ids))
  for b in m.blocks:
    b.training = m.training
    result = b.forwardMasked(result,lengths)
  result = forward(m.norm,result)

proc forwardMasked*(m: TokenBackbone,ids: Tensor,lengths: seq[int]): Tensor =
  m.forwardMasked(tokenIdsFromTensor(ids, m.embedding.vocab), lengths)

method forward*(m: TokenBackbone,ids: Tensor): Tensor = m.forwardMasked(ids,@[])

method backward*(m: TokenBackbone,gy: Tensor): Tensor =
  result = backward(m.norm,gy)
  for i in countdown(m.blocks.high,0):
    result = backward(m.blocks[i],result)
  result = backward(m.embedding,backward(m.position,result))

type TiedLmHeadLayer* = ref object of SeqLinearLayer
  ## LM head with W = Eᵀ (shared embedding table). Own params = bias only.
  embedding*: TokenEmbeddingLayer
  cacheX: Tensor

proc tiedLmHead*(emb: TokenEmbeddingLayer, name = "lmHead"): TiedLmHeadLayer =
  trCheck(emb != nil and emb.vocab > 0 and emb.d > 0, "tied head embedding")
  result = TiedLmHeadLayer(name: name, training: true, inF: emb.d, outF: emb.vocab,
                           embedding: emb)
  result.params = @[zeros([emb.vocab])]
  result.grads = @[zeros([emb.vocab])]

method forward*(l: TiedLmHeadLayer, x: Tensor): Tensor =
  ## y = x @ Eᵀ + b  (E is [V,D]).
  trCheck(x.shape.len in {2,3} and x.shape[^1] == l.inF, "tied head shape")
  let rows = x.numel div l.inF
  trCheck(rows > 0, "empty tied projection")
  let xc = x.contiguous
  let x2 = xc.reshape([rows, l.inF])
  let y2 = zeros([rows, l.outF])
  matmulBA(y2, x2, l.embedding.params[0])
  for i in 0..<rows:
    for j in 0..<l.outF:
      y2.basePtr[i*l.outF+j] += l.params[0].basePtr[j]
  var shape = x.shape
  shape[^1] = l.outF
  result = y2.reshape(shape)
  l.cacheX = if l.training: trCopy(xc) else: nil

method backward*(l: TiedLmHeadLayer, gy: Tensor): Tensor =
  trCheck(l.cacheX != nil, "tied head backward without training forward")
  var expected = l.cacheX.shape
  expected[^1] = l.outF
  trCheck(gy.shape == expected, "tied head gradient shape")
  let rows = l.cacheX.numel div l.inF
  let x2 = l.cacheX.reshape([rows, l.inF])
  let gc = gy.contiguous
  let g2 = gc.reshape([rows, l.outF])
  let dx = zeros([rows, l.inF])
  # dx = gy @ E
  matmul(dx, g2, l.embedding.params[0])
  # dE = gyᵀ @ x  (E is [V,D])
  let gt = g2.transpose.contiguous
  matmulAccum(l.embedding.grads[0], gt, x2)
  for i in 0..<rows:
    for j in 0..<l.outF:
      l.grads[0].basePtr[j] += g2.basePtr[i*l.outF+j]
  result = dx.reshape(l.cacheX.shape)
  l.cacheX = nil

type LanguageModelLayer* = ref object of Layer
  backbone*: TokenBackbone
  head*: SeqLinearLayer
  headQuant*: Layer ## optional INT4/INT8 LM head for eval
  tiedEmbeddings*: bool
  loraHead*: Layer ## optional LoRA wrapper around `head` (see nn/layers/lora)
  revision*: uint64
  ## true après `freezeForInference` : F32 des projections libéré, pas de train.
  compactInference*: bool

proc languageModel*(vocab,maxLen,depth: int,cfg: TransformerConfig,
                    pos = pkLearned,padId = -1,
                    tieEmbeddings = false): LanguageModelLayer =
  trCheck(cfg.causal,"language model needs causal attention")
  result = LanguageModelLayer(name: "languageModel",training: true,
                              tiedEmbeddings: tieEmbeddings)
  result.backbone = tokenBackbone(vocab,maxLen,depth,cfg,pos,padId)
  if tieEmbeddings:
    result.head = tiedLmHead(result.backbone.embedding, "lmHead")
  else:
    result.head = seqLinear(cfg.d,vocab,"lmHead")
  attach(result,result.backbone); attach(result,result.head)

proc lmHeadForward(m: LanguageModelLayer, h: Tensor): Tensor =
  if m.headQuant != nil:
    trCheck(not m.training, "quantized LM head is eval-only")
    m.headQuant.training = false
    return forward(m.headQuant, h)
  if m.loraHead != nil:
    m.loraHead.training = m.training
    return forward(m.loraHead, h)
  m.head.training = m.training
  forward(m.head, h)

proc lmHeadBackward(m: LanguageModelLayer, gy: Tensor): Tensor =
  trCheck(not m.compactInference,
          "compact inference model: training/backward unavailable")
  trCheck(m.headQuant == nil, "quantized LM cannot train")
  if m.loraHead != nil: backward(m.loraHead, gy) else: backward(m.head, gy)

proc forwardMasked*(m: LanguageModelLayer,ids: TokenIds,lengths: seq[int]): Tensor =
  m.backbone.training = m.training
  if m.training:
    trCheck(not m.compactInference,
            "compact inference model: training/backward unavailable")
    trCheck(m.headQuant == nil, "quantized LM cannot train")
  if m.loraHead != nil: m.loraHead.training = m.training
  lmHeadForward(m, m.backbone.forwardMasked(ids,lengths))

proc forwardMasked*(m: LanguageModelLayer,ids: Tensor,lengths: seq[int]): Tensor =
  m.forwardMasked(tokenIdsFromTensor(ids, m.backbone.embedding.vocab), lengths)

method forward*(m: LanguageModelLayer,ids: Tensor): Tensor = m.forwardMasked(ids,@[])
method backward*(m: LanguageModelLayer,gy: Tensor): Tensor =
  trCheck(not m.compactInference,
          "compact inference model: training/backward unavailable")
  trCheck(m.headQuant == nil, "quantized LM cannot train")
  backward(m.backbone, lmHeadBackward(m, gy))

proc weightsChanged*(m: LanguageModelLayer) =
  trCheck(m.revision < high(uint64),"revision overflow")
  inc m.revision

method afterTrainStep*(m: LanguageModelLayer) =
  ## Invalide les caches après un pas `fit` (équivalent `trainLanguageBatch`).
  weightsChanged(m)

type EncoderClassifierLayer* = ref object of Layer
  backbone*: TokenBackbone
  head*: SeqLinearLayer
  savedLengths: seq[int]
  savedT: int

proc encoderClassifier*(vocab,maxLen,depth,classes: int,cfg: TransformerConfig,
                        pos = pkLearned,padId = -1): EncoderClassifierLayer =
  trCheck(not cfg.causal and classes > 1,"classifier config")
  result = EncoderClassifierLayer(name: "encoderClassifier",training: true)
  result.backbone = tokenBackbone(vocab,maxLen,depth,cfg,pos,padId)
  result.head = seqLinear(cfg.d,classes,"classifier")
  attach(result,result.backbone); attach(result,result.head)

proc forwardMasked*(m: EncoderClassifierLayer,ids: Tensor,lengths: seq[int]): Tensor =
  m.backbone.training = m.training; m.head.training = m.training
  let h = m.backbone.forwardMasked(ids,lengths)
  result = forward(m.head,meanPool(h,lengths))
  m.savedLengths = if m.training: lengths else: @[]
  m.savedT = h.shape[1]

method forward*(m: EncoderClassifierLayer,ids: Tensor): Tensor =
  trCheck(ids.shape.len == 2,"classifier token shape")
  var lengths = newSeq[int](ids.shape[0])
  for b in 0..<ids.shape[0]:
    lengths[b] = ids.shape[1]
    if m.backbone.embedding.padId >= 0:
      let xc = ids.contiguous
      var seenPad = false
      for i in 0..<ids.shape[1]:
        let id = checkedToken(xc.basePtr[b*ids.shape[1]+i],m.backbone.embedding.vocab)
        if id == m.backbone.embedding.padId:
          if not seenPad: lengths[b] = i
          seenPad = true
        elif seenPad: raise newException(ValueError,"only right padding supported")
  m.forwardMasked(ids,lengths)

method backward*(m: EncoderClassifierLayer,gy: Tensor): Tensor =
  trCheck(m.savedLengths.len > 0,"classifier cache")
  result = backward(m.backbone,meanPoolBackward(backward(m.head,gy),m.savedT,m.savedLengths))
  m.savedLengths = @[]

type Seq2SeqModel* = ref object of Layer
  encoder*: TokenBackbone
  targetEmbedding*: TokenEmbeddingLayer
  targetPosition*: PositionLayer
  decoder*: seq[DecoderBlockLayer]
  norm*: SeqNormLayer
  head*: SeqLinearLayer
  memoryShape: seq[int]

proc seq2seqModel*(srcVocab,dstVocab,maxLen,encDepth,decDepth: int,
                   encCfg,decCfg: TransformerConfig,
                   pos = pkLearned,srcPad = -1,dstPad = -1): Seq2SeqModel =
  trCheck(not encCfg.causal and decCfg.causal and encCfg.d == decCfg.d and
          decDepth > 0,"encoder-decoder config")
  result = Seq2SeqModel(name: "seq2seq",training: true)
  result.encoder = tokenBackbone(srcVocab,maxLen,encDepth,encCfg,pos,srcPad)
  result.targetEmbedding = tokenEmbedding(dstVocab,decCfg.d,dstPad)
  result.targetPosition = positionLayer(decCfg.d,maxLen,pos)
  for ch in [Layer(result.encoder),Layer(result.targetEmbedding),Layer(result.targetPosition)]:
    attach(result,ch)
  for i in 0..<decDepth:
    let d = decoderBlock(decCfg)
    result.decoder.add(d); attach(result,d)
  result.norm = seqNorm(decCfg.d,decCfg.norm,decCfg.eps)
  result.head = seqLinear(decCfg.d,dstVocab,"seq2seqHead")
  attach(result,result.norm); attach(result,result.head)

proc forwardSeq2Seq*(m: Seq2SeqModel,source,target: Tensor,
                     srcLengths: seq[int] = @[], dstLengths: seq[int] = @[]): Tensor =
  for ch in [Layer(m.encoder),Layer(m.targetEmbedding),Layer(m.targetPosition),
             Layer(m.norm),Layer(m.head)]: ch.training = m.training
  let memory = m.encoder.forwardMasked(source,srcLengths)
  result = forward(m.targetPosition,forward(m.targetEmbedding,target))
  for d in m.decoder:
    d.training = m.training
    result = d.forwardCross(result,memory,dstLengths,srcLengths)
  result = forward(m.head,forward(m.norm,result))
  m.memoryShape = if m.training: memory.shape else: @[]

proc backwardSeq2Seq*(m: Seq2SeqModel,gy: Tensor): tuple[dSource,dTarget:Tensor] =
  trCheck(m.memoryShape.len == 3,"seq2seq cache")
  var g = backward(m.norm,backward(m.head,gy))
  var dm = zeros(m.memoryShape)
  for i in countdown(m.decoder.high,0):
    let pair = m.decoder[i].backwardCross(g)
    g = pair.dTarget
    dm = trAdd(dm,pair.dMemory)
  result.dTarget = backward(m.targetEmbedding,backward(m.targetPosition,g))
  result.dSource = backward(m.encoder,dm)
  m.memoryShape = @[]

method forward*(m: Seq2SeqModel,x: Tensor): Tensor =
  raise newException(ValueError,"use forwardSeq2Seq(source,target)")
method backward*(m: Seq2SeqModel,gy: Tensor): Tensor =
  raise newException(ValueError,"use backwardSeq2Seq")

proc maskedTokenLoss*(logits,labels: Tensor,ignoreId = -100):
                     tuple[loss:float64,grad:Tensor,count:int,correct:int] =
  trCheck(logits.shape.len == 3 and labels.shape == @[logits.shape[0],logits.shape[1]],
          "token loss shapes")
  let v = logits.shape[2]
  trCheck(v > 0 and v <= MaxTokenVocab and (ignoreId < 0 or ignoreId >= v),
          "vocabulary/ignore id")
  let z = logits.contiguous
  let y = labels.contiguous
  result.grad = zeros(logits.shape)
  for i in 0..<labels.numel:
    if y.basePtr[i] == Scalar(ignoreId): continue
    let label = checkedTokenId(int(fromFloatToken(y.basePtr[i], v)), v)
    var mx = -Inf
    var best = 0
    for j in 0..<v:
      let x = float64(z.basePtr[i*v+j])
      trCheck(x > -Inf and x < Inf,"non-finite logit")
      if x > mx: mx = x; best = j
    var s = 0.0
    for j in 0..<v: s += exp(float64(z.basePtr[i*v+j])-mx)
    result.loss += mx+ln(s)-float64(z.basePtr[i*v+label])
    for j in 0..<v:
      let p = exp(float64(z.basePtr[i*v+j])-mx)/s
      result.grad.basePtr[i*v+j] = Scalar(p-(if j == label: 1.0 else: 0.0))
    inc result.count
    if best == label: inc result.correct
  trCheck(result.count > 0,"all tokens ignored")
  result.loss /= float64(result.count)
  for i in 0..<result.grad.numel: result.grad.basePtr[i] /= Scalar(result.count)

proc shiftTokens*(tokens: Tensor,padId = -1,ignoreId = -100):
                  tuple[input,labels:Tensor,lengths:seq[int]] =
  trCheck(tokens.shape.len == 2 and tokens.shape[1] >= 2,"need at least 2 tokens")
  let xc = tokens.contiguous
  let bsz = tokens.shape[0]; let t = tokens.shape[1]-1
  result.input = empty([bsz,t]); result.labels = empty([bsz,t])
  result.lengths = newSeq[int](bsz)
  for b in 0..<bsz:
    result.lengths[b] = t
    var seenPad = false
    for i in 0..t:
      let x = xc.basePtr[b*(t+1)+i]
      if padId >= 0 and x == Scalar(padId):
        if not seenPad: result.lengths[b] = min(i,t)
        seenPad = true
      elif seenPad: raise newException(ValueError,"only right padding supported")
    for i in 0..<t:
      let x = xc.basePtr[b*(t+1)+i]
      let y = xc.basePtr[b*(t+1)+i+1]
      result.input.basePtr[b*t+i] = x
      result.labels.basePtr[b*t+i] = if padId >= 0 and y == Scalar(padId):
        Scalar(ignoreId) else: y

proc trainLanguageBatch*(m: LanguageModelLayer,opt: Optimizer,tokens: Tensor,
                         ignoreId = -100): float64 =
  let batch = shiftTokens(tokens,m.backbone.embedding.padId,ignoreId)
  m.training = true
  zeroLayerGrads(m)
  let logits = m.forwardMasked(batch.input,batch.lengths)
  let loss = maskedTokenLoss(logits,batch.labels,ignoreId)
  discard backward(m,loss.grad)
  # Invalidate caches even if optimizer fails after a partial update.
  m.weightsChanged()
  step(opt,m.params,m.grads)
  loss.loss

proc trainSeq2SeqBatch*(m: Seq2SeqModel,opt: Optimizer,source,target: Tensor,
                        srcLengths: seq[int] = @[],ignoreId = -100): float64 =
  let batch = shiftTokens(target,m.targetEmbedding.padId,ignoreId)
  m.training = true
  zeroLayerGrads(m)
  let z = m.forwardSeq2Seq(source,batch.input,srcLengths,batch.lengths)
  let loss = maskedTokenLoss(z,batch.labels,ignoreId)
  discard m.backwardSeq2Seq(loss.grad)
  step(opt,m.params,m.grads)
  loss.loss

type LanguageCache* = ref object
  owner: LanguageModelLayer
  revision: uint64
  capacity*,batch*,used*: int
  valid: bool
  layers: seq[KVCache]

type PagedLanguageCache* = ref object
  owner: LanguageModelLayer
  revision: uint64
  capacity*,batch*,pageSize*,used*: int
  valid: bool
  ring: bool
  layers: seq[PagedKVCache]

proc newLanguageCache*(m: LanguageModelLayer,batch,capacity: int): LanguageCache =
  trCheck(batch > 0 and capacity > 0 and capacity <= m.backbone.position.maxLen,
          "LM cache dimensions")
  result = LanguageCache(owner: m,revision: m.revision,capacity: capacity,batch: batch,valid: true)
  for b in m.backbone.blocks:
    result.layers.add(newKVCache(b.attn,batch,capacity,m.revision))

proc languageCacheStorageBytes*(c: LanguageCache): int =
  for layer in c.layers: result += kvCacheStorageBytes(layer)

proc newPagedLanguageCache*(m: LanguageModelLayer; batch, capacity: int;
                            pageSize = 16; ring = false): PagedLanguageCache =
  trCheck(batch > 0 and capacity > 0 and capacity <= m.backbone.position.maxLen,
          "paged LM cache dimensions")
  result = PagedLanguageCache(owner: m, revision: m.revision, capacity: capacity,
    batch: batch, pageSize: pageSize, valid: true, ring: ring)
  for b in m.backbone.blocks:
    result.layers.add(newPagedKVCache(b.attn, batch, capacity, pageSize,
                                      m.revision, ring))

proc pagedLanguageCacheStorageBytes*(c: PagedLanguageCache): int =
  for layer in c.layers: result += pagedKVStorageBytes(layer)

proc pagesAllocated*(c: PagedLanguageCache): int =
  if c.layers.len == 0: return 0
  pagesAllocated(c.layers[0])

proc pagedLanguageMaterializeCalls*(c: PagedLanguageCache): int =
  ## Somme des appels `materialize` (0 attendu sur le chemin chaud M-ATTN).
  for layer in c.layers: result += layer.materializeCalls

proc cachedStep*(m: LanguageModelLayer,ids: TokenIds,c: LanguageCache): Tensor =
  trCheck(not m.training and c != nil and c.valid and c.owner == m and
    c.revision == m.revision and c.used < c.capacity and ids.shape == @[c.batch,1],
    "invalid LM cache/step")
  for k in c.layers: trCheck(k.used == c.used,"cache layers out of sync")
  # Any partial failure poisons the cache until recreated.
  c.valid = false
  let bb = m.backbone
  bb.embedding.training = false; bb.position.training = false
  bb.norm.training = false; m.head.training = false
  result = bb.position.forwardAt(embedTokens(bb.embedding,ids),c.used)
  for i,b in bb.blocks:
    b.training = false
    result = b.cachedStep(result,c.layers[i],m.revision)
  result = lmHeadForward(m, forward(bb.norm,result))
  inc c.used
  c.valid = true

proc cachedStep*(m: LanguageModelLayer,ids: Tensor,c: LanguageCache): Tensor =
  m.cachedStep(tokenIdsFromTensor(ids, m.backbone.embedding.vocab), c)

proc cachedPrefill*(m: LanguageModelLayer, ids: TokenIds,
                    c: LanguageCache): Tensor =
  ## Batched prompt prefill into a contiguous KV cache; returns logits for all T.
  let t = ids.shape[1]
  trCheck(not m.training and c != nil and c.valid and c.owner == m and
    c.revision == m.revision and t > 0 and c.used + t <= c.capacity and
    ids.shape[0] == c.batch, "invalid LM prefill")
  for k in c.layers: trCheck(k.used == c.used, "cache layers out of sync")
  c.valid = false
  let bb = m.backbone
  bb.embedding.training = false; bb.position.training = false
  bb.norm.training = false
  let start = c.used
  result = bb.position.forwardAt(embedTokens(bb.embedding, ids), start)
  for i, b in bb.blocks:
    b.training = false
    result = b.cachedPrefill(result, c.layers[i], m.revision)
  result = lmHeadForward(m, forward(bb.norm, result))
  c.used = start + t
  c.valid = true

proc cachedPrefill*(m: LanguageModelLayer, ids: Tensor,
                    c: LanguageCache): Tensor =
  m.cachedPrefill(tokenIdsFromTensor(ids, m.backbone.embedding.vocab), c)

proc cachedStep*(m: LanguageModelLayer, ids: TokenIds,
                 c: PagedLanguageCache): Tensor =
  trCheck(not m.training and c != nil and c.valid and c.owner == m and
    c.revision == m.revision and ids.shape == @[c.batch, 1],
    "invalid paged LM cache/step")
  if not c.ring: trCheck(c.used < c.capacity, "paged LM cache full")
  for k in c.layers: trCheck(k.used == c.used, "paged cache layers out of sync")
  c.valid = false
  let bb = m.backbone
  bb.embedding.training = false; bb.position.training = false
  bb.norm.training = false
  let pos = if c.ring: c.layers[0].absPos else: c.used
  # RoPE / absolute positions follow the paged cache cursor.
  result = bb.position.forwardAt(embedTokens(bb.embedding, ids),
    if c.ring: pos mod m.backbone.position.maxLen else: pos)
  for i, b in bb.blocks:
    b.training = false
    result = b.cachedStep(result, c.layers[i], m.revision)
  result = lmHeadForward(m, forward(bb.norm, result))
  c.used = c.layers[0].used
  c.valid = true

proc cachedStep*(m: LanguageModelLayer, ids: Tensor,
                 c: PagedLanguageCache): Tensor =
  m.cachedStep(tokenIdsFromTensor(ids, m.backbone.embedding.vocab), c)

proc cachedPrefill*(m: LanguageModelLayer, ids: TokenIds,
                    c: PagedLanguageCache): Tensor =
  let t = ids.shape[1]
  trCheck(not m.training and c != nil and c.valid and c.owner == m and
    c.revision == m.revision and t > 0 and ids.shape[0] == c.batch,
    "invalid paged LM prefill")
  if not c.ring: trCheck(c.used + t <= c.capacity, "paged LM prefill capacity")
  for k in c.layers: trCheck(k.used == c.used, "paged cache layers out of sync")
  c.valid = false
  let bb = m.backbone
  bb.embedding.training = false; bb.position.training = false
  bb.norm.training = false
  let start = if c.ring: c.layers[0].absPos else: c.used
  result = bb.position.forwardAt(embedTokens(bb.embedding, ids),
    if c.ring: start mod m.backbone.position.maxLen else: start)
  for i, b in bb.blocks:
    b.training = false
    result = b.cachedPrefill(result, c.layers[i], m.revision)
  result = lmHeadForward(m, forward(bb.norm, result))
  c.used = c.layers[0].used
  c.valid = true

proc cachedPrefill*(m: LanguageModelLayer, ids: Tensor,
                    c: PagedLanguageCache): Tensor =
  m.cachedPrefill(tokenIdsFromTensor(ids, m.backbone.embedding.vocab), c)

proc lastTokenLogits(z: Tensor, vocab: int): Tensor =
  ## Keep the final time step as [B,1,V] for decode sampling.
  trCheck(z.shape.len == 3 and z.shape[2] == vocab and z.shape[1] >= 1,
          "logits shape")
  let bsz = z.shape[0]; let t = z.shape[1]
  result = empty([bsz, 1, vocab])
  for b in 0..<bsz:
    for j in 0..<vocab:
      result.basePtr[b*vocab + j] = z.basePtr[(b*t + (t-1))*vocab + j]

proc generate*(m: LanguageModelLayer, prompt: openArray[int], maxNew: int,
               cfg: SamplingConfig, eos = -1, seed = 42'u64): seq[int] =
  ## Decode with full sampling config (penalties use the growing prefix).
  ## Prompt tokens are filled via batched prefill, then decode steps.
  let vocab = m.backbone.embedding.vocab
  let maxLen = m.backbone.position.maxLen
  trCheck(prompt.len > 0 and maxNew >= 0 and prompt.len <= maxLen and
          maxNew <= maxLen - prompt.len and eos >= -1 and eos < vocab,
          "generation length/eos")
  for id in prompt: trCheck(id >= 0 and id < vocab, "prompt token")
  result = @prompt
  if maxNew == 0: return
  let prev = m.training
  m.training = false
  let r = newRng(seed)
  try:
    let c = newLanguageCache(m, 1, prompt.len + maxNew)
    var promptIds = tokenIds([1, prompt.len], prompt)
    var z = lastTokenLogits(m.cachedPrefill(promptIds, c), vocab)
    var stepIds = tokenIds([1, 1], [0])
    var logits = newSeq[Scalar](vocab)
    for i in 0..<maxNew:
      for j in 0..<vocab: logits[j] = z.basePtr[j]
      let id = sampleToken(logits, r, cfg, result)
      result.add(id)
      if id == eos or i + 1 == maxNew: break
      stepIds.data[0] = TokenId(id)
      z = m.cachedStep(stepIds, c)
  finally:
    m.training = prev

proc generate*(m: LanguageModelLayer, prompt: openArray[int], maxNew: int,
               eos = -1, temperature = 1.0, topK = 0, topP = 1.0,
               seed = 42'u64): seq[int] =
  ## Compatibility overload — delegates to `nlp/sampling`.
  generate(m, prompt, maxNew,
           samplingConfig(temperature = temperature, topK = topK, topP = topP),
           eos = eos, seed = seed)
