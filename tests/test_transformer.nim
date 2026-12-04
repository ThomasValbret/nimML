## T16 — qualification transformers (finite-diff + smoke).
import std/math
import nimml

setGlobalSeed(42)

proc close(a,b: float64,atol = 0.002,rtol = 0.02): bool =
  abs(a-b) <= atol+rtol*max(abs(a),abs(b))

proc same(a,b: Tensor,tol = 0.002) =
  doAssert a.shape == b.shape
  let ac = a.contiguous; let bc = b.contiguous
  for i in 0..<a.numel:
    doAssert close(float64(ac.basePtr[i]),float64(bc.basePtr[i]),tol,tol)

proc values(shape: openArray[int],scale = 0.2): Tensor =
  result = empty(shape)
  for i in 0..<result.numel:
    result.basePtr[i] = Scalar(scale*sin(float64(i+1)*1.31))

proc objective(y,g: Tensor): float64 =
  doAssert y.shape == g.shape
  let yc = y.contiguous; let gc = g.contiguous
  for i in 0..<y.numel: result += float64(yc.basePtr[i])*float64(gc.basePtr[i])

proc checkGrad(l: Layer,x: Tensor,checkParams = true) =
  const eps = 0.001'f32
  l.training = true
  zeroLayerGrads(l)
  let g = values(forward(l,x).shape,0.7)
  let dx = backward(l,g)
  l.training = false
  for i in 0..<x.numel:
    let v = x.basePtr[i]
    x.basePtr[i] = v+eps
    let a = objective(forward(l,x),g)
    x.basePtr[i] = v-eps
    let b = objective(forward(l,x),g)
    x.basePtr[i] = v
    doAssert close(float64(dx.basePtr[i]),(a-b)/(2.0*float64(eps))),
      l.name & " input gradient " & $i
  if checkParams:
    for k,p in l.params:
      for i in 0..<p.numel:
        let v = p.basePtr[i]
        p.basePtr[i] = v+eps
        let a = objective(forward(l,x),g)
        p.basePtr[i] = v-eps
        let b = objective(forward(l,x),g)
        p.basePtr[i] = v
        doAssert close(float64(l.grads[k].basePtr[i]),(a-b)/(2.0*float64(eps))),
          l.name & " parameter gradient " & $k & ":" & $i
  l.training = true

proc tokenTensor(ids: openArray[int]): Tensor =
  result = empty([1,ids.len])
  for i,id in ids: result.basePtr[i] = Scalar(id)

block primitives:
  checkGrad(seqLinear(4,3),values([2,3,4]))
  for kind in [snLayer,snRms]:
    let n = seqNorm(4,kind)
    for i in 0..<4: n.params[0].basePtr[i] = Scalar(i+1)*0.4'f32
    checkGrad(n,values([1,3,4],0.7))
  for kind in [saGelu,saSilu]: checkGrad(seqActivation(kind),values([1,2,4]))
  for kind in [ffGelu,ffSwiGlu,ffGeGlu]:
    checkGrad(feedForward(4,5,kind),values([1,2,4]))
  let emb = tokenEmbedding(7,4,padId=0)
  let y = forward(emb,tokenTensor([2,2,0]))
  discard backward(emb,ones(y.shape))
  for j in 0..<4:
    doAssert emb.grads[0].basePtr[2*4+j] == 2
    doAssert emb.grads[0].basePtr[j] == 0
  checkGrad(positionLayer(4,6,pkLearned),values([1,3,4]))

block attention_grad:
  checkGrad(attention(4,2,2),values([1,3,4]))
  checkGrad(attention(4,2,1,true,ropeBase=10000.0),values([1,3,4]))
  checkGrad(attention(4,2,1,true,window=2,slopes= @[0.1,0.2]),values([1,3,4]))
  # Cross attention: both independent input gradients must match finite differences.
  let a = attention(4,2,1)
  let q = values([1,2,4]); let mem = values([1,3,4],0.7)
  zeroLayerGrads(a)
  let g = values(a.forwardCross(q,mem).shape,0.8)
  let dx = a.backwardCross(g)
  a.training = false
  for pair in [(q,dx.dQuery),(mem,dx.dMemory)]:
    for i in 0..<pair[0].numel:
      let old = pair[0].basePtr[i]
      pair[0].basePtr[i] = old+0.001'f32
      let plus = objective(a.forwardCross(q,mem),g)
      pair[0].basePtr[i] = old-0.001'f32
      let minus = objective(a.forwardCross(q,mem),g)
      pair[0].basePtr[i] = old
      doAssert close(float64(pair[1].basePtr[i]),(plus-minus)/0.002)

block causal_mask:
  let a = attention(4,2,1,true,ropeBase=10000.0)
  a.training = false
  let x = values([1,4,4])
  let y = forward(a,x)
  let changed = trCopy(x)
  for j in 12..<16: changed.basePtr[j] += 100
  let z = forward(a,changed)
  for j in 0..<12:
    doAssert close(float64(y.basePtr[j]),float64(z.basePtr[j]))
  let masked = a.forwardCross(x,x,@[4],@[0])
  for j in 0..<masked.numel: doAssert masked.basePtr[j] == 0
  a.training = true
  let none = a.forwardCross(x,x,@[4],@[0])
  let grad = a.backwardCross(ones(none.shape))
  for j in 0..<grad.dQuery.numel: doAssert grad.dQuery.basePtr[j] == 0
  for j in 0..<grad.dMemory.numel: doAssert grad.dMemory.basePtr[j] == 0

block block_grad:
  var cfg = transformerConfig(4,2,6)
  checkGrad(transformerBlock(cfg),values([1,2,4]))
  cfg.preNorm = false
  checkGrad(transformerBlock(cfg),values([1,2,4]))
  cfg = transformerConfig(4,2,6,true)
  cfg.norm = snRms; cfg.ffn = ffSwiGlu; cfg.kvHeads = 1; cfg.ropeBase = 10000
  checkGrad(transformerBlock(cfg),values([1,3,4]))

block cache_equivalence:
  var cfg = transformerConfig(4,2,8,true)
  cfg.kvHeads = 1; cfg.ropeBase = 10000; cfg.window = 2
  for pos in [pkLearned,pkSinusoidal,pkNone]:
    let m = languageModel(8,10,2,cfg,pos)
    m.training = false
    let ids = tokenTensor([1,2,4,3])
    let full = forward(m,ids)
    let c = newLanguageCache(m,1,6)
    for i,id in [1,2,4,3]:
      let one = m.cachedStep(tokenTensor([id]),c)
      for j in 0..<8:
        doAssert close(float64(full.basePtr[i*8+j]),float64(one.basePtr[j]),0.0005,0.001)
    m.weightsChanged()
    var rejected = false
    try: discard m.cachedStep(tokenTensor([1]),c)
    except ValueError: rejected = true
    doAssert rejected

block token_loss:
  let z = zeros([1,3,4])
  let labels = tokenTensor([1,-100,2])
  let l = maskedTokenLoss(z,labels)
  doAssert l.count == 2
  doAssert close(l.loss,ln(4.0))
  for j in 4..<8: doAssert l.grad.basePtr[j] == 0
  let s = shiftTokens(tokenTensor([1,2,3,0,0]),padId=0)
  doAssert s.lengths == @[3]
  doAssert s.labels.basePtr[2] == -100 and s.labels.basePtr[3] == -100

block model_api:
  let cfg = transformerConfig(4,2,6)
  let m = sequential("encoder")
  m.add(encoderClassifier(12,6,1,3,cfg,padId=0))
  let x = tokenTensor([1,3,0])
  let y = forward(m,x)
  doAssert y.shape == @[1,3]
  zeroModelGrads(m)
  discard backward(m,values([1,3]))
  doAssert m.params.len == m.grads.len
  doAssert m.numParams > 0
  eval(m)
  same(forward(m,x),forward(m,x))

block seq2seq:
  let e = transformerConfig(4,2,6)
  let d = transformerConfig(4,2,6,true)
  let m = seq2seqModel(9,8,8,1,2,e,d)
  let src = tokenTensor([1,2,3])
  let dst = tokenTensor([1,4])
  zeroLayerGrads(m)
  let z = m.forwardSeq2Seq(src,dst)
  doAssert z.shape == @[1,2,8]
  discard m.backwardSeq2Seq(values(z.shape,0.8))
  var norm = 0.0
  for i in 0..<m.encoder.embedding.grads[0].numel:
    norm += abs(float64(m.encoder.embedding.grads[0].basePtr[i]))
  doAssert norm > 0
  m.training = false
  let a = m.forwardSeq2Seq(src,dst)
  let b = m.forwardSeq2Seq(tokenTensor([4,5,6]),dst)
  var diff = 0.0
  for i in 0..<a.numel: diff += abs(float64(a.basePtr[i]-b.basePtr[i]))
  doAssert diff > 0

block overfit_tiny:
  let cfg = transformerConfig(8,2,16,true)
  let m = languageModel(6,8,1,cfg)
  let opt = adamw(lr=0.01'f32,wd=0.0'f32)
  let tokens = tokenTensor([1,2,3,4,1,2])
  let s = shiftTokens(tokens)
  m.training = false
  let before = maskedTokenLoss(m.forwardMasked(s.input,s.lengths),s.labels).loss
  for i in 0..<150: discard trainLanguageBatch(m,opt,tokens)
  m.training = false
  let after = maskedTokenLoss(m.forwardMasked(s.input,s.lengths),s.labels).loss
  doAssert after < before*0.5
  doAssert generate(m,[1,2],3,temperature=0).len == 5

echo "Transformer qualification candidate: all tests passed"
