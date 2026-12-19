import ../../../core/[alloc,tensor]
import ../../layer
import ../../transformer_ops
import ../../attention
import ../../layers/feedforward
import ../../layers/rope
import ../moe/moe
import ./kv_paged
export feedforward, kv_paged, rope, moe

type
  FfnBackend* = enum
    fbDense ## classic FeedForwardLayer (default; checkpoint/HF/quant paths)
    fbMoe   ## MoeFfnLayer sparse FFN

type TransformerConfig* = object
  d*, heads*, kvHeads*, hidden*: int
  causal*, preNorm*: bool
  norm*: SeqNormKind
  ffn*: FfnKind
  dropout*, eps*, ropeBase*: float64
  rope*: RopeConfig              ## Config RoPE complète (NTK / YaRN / …).
  window*: int
  slopes*: seq[float64]
  gradientCheckpoint*: bool      ## Recalcule le forward en backward (P7).
  ffnBackend*: FfnBackend        ## default fbDense — MoE opt-in
  moe*: MoeConfig                ## used when ffnBackend == fbMoe

proc transformerConfig*(d,heads,hidden: int, causal = false): TransformerConfig =
  TransformerConfig(d: d,heads: heads,kvHeads: heads,hidden: hidden,
    causal: causal,preNorm: true,norm: snLayer,ffn: ffGelu,
    dropout: 0.0,eps: 1e-5,ropeBase: 0.0,rope: ropeDisabled(),window: 0,
    gradientCheckpoint: false, ffnBackend: fbDense)

proc enableMoe*(cfg: var TransformerConfig; nExperts: int; topK = 1) =
  ## Opt into MoE-FFN; keeps d/hidden/ffn from the transformer config.
  cfg.ffnBackend = fbMoe
  cfg.moe = moeConfig(cfg.d, cfg.hidden, nExperts, topK, cfg.ffn)

proc resolveBlockMoe(cfg: TransformerConfig): MoeConfig =
  trCheck(cfg.ffnBackend == fbMoe, "resolveBlockMoe: ffnBackend is not MoE")
  result = cfg.moe
  result.d = cfg.d
  result.hidden = cfg.hidden
  result.ffn = cfg.ffn
  if result.nExperts <= 0: result.nExperts = 4
  if result.topK <= 0: result.topK = 1
  validateMoeConfig(result)

proc effectiveRope(cfg: TransformerConfig): RopeConfig =
  if cfg.rope.base != 0.0: return cfg.rope
  if cfg.ropeBase != 0.0: return ropeConfig(cfg.ropeBase)
  ropeDisabled()

type TransformerBlockLayer* = ref object of Layer
  cfg*: TransformerConfig
  attn*: AttentionLayer
  norm1*,norm2*: SeqNormLayer
  ff*: FeedForwardLayer       ## Public dense FFN (nil for opt-in MoE)
  moeFfnLayer: MoeFfnLayer     ## Alternative, allocated only for MoE
  drop1*,drop2*: SeqDropLayer
  live: bool
  checkpointed: bool
  ckptX: Tensor
  ckptLens: seq[int]

proc denseFfn*(b: TransformerBlockLayer): FeedForwardLayer =
  ## Dense FFN view; nil when the block uses MoE.
  b.ff

proc asMoeFfn*(b: TransformerBlockLayer): MoeFfnLayer =
  ## MoE FFN view; nil when the block uses dense FFN.
  b.moeFfnLayer

proc activeFfn*(b: TransformerBlockLayer): Layer {.inline.} =
  if b.moeFfnLayer != nil: Layer(b.moeFfnLayer) else: Layer(b.ff)

proc requireDenseFfn*(b: TransformerBlockLayer): FeedForwardLayer =
  ## Dense-only helpers (HF map, quant, compact). Raises on MoE blocks.
  result = denseFfn(b)
  trCheck(result != nil, "block FFN is MoE; dense FeedForward required")

proc transformerBlock*(cfg: TransformerConfig): TransformerBlockLayer =
  result = TransformerBlockLayer(name: "transformerBlock",training: true,cfg: cfg)
  result.attn = attention(cfg.d,cfg.heads,cfg.kvHeads,cfg.causal,
    cfg.window,cfg.ropeBase,cfg.slopes, rope = effectiveRope(cfg))
  result.norm1 = seqNorm(cfg.d,cfg.norm,cfg.eps)
  result.norm2 = seqNorm(cfg.d,cfg.norm,cfg.eps)
  case cfg.ffnBackend
  of fbDense: result.ff = feedForward(cfg.d, cfg.hidden, cfg.ffn)
  of fbMoe: result.moeFfnLayer = moeFfn(resolveBlockMoe(cfg), "moeFfn")
  result.drop1 = seqDropout(cfg.dropout)
  result.drop2 = seqDropout(cfg.dropout)
  for ch in [Layer(result.attn),Layer(result.norm1),Layer(result.norm2),
             activeFfn(result),Layer(result.drop1),Layer(result.drop2)]:
    attach(result,ch)

proc sync(l: TransformerBlockLayer) =
  for ch in [Layer(l.attn),Layer(l.norm1),Layer(l.norm2),
             activeFfn(l),Layer(l.drop1),Layer(l.drop2)]:
    ch.training = l.training

proc blockForwardBody(l: TransformerBlockLayer; x: Tensor;
                      lengths: seq[int]): Tensor =
  ## Corps forward (pre/post-norm) sans gérer `live` / checkpoint.
  sync(l)
  if l.cfg.preNorm:
    let a = forward(l.norm1, x)
    let z = trAdd(x, forward(l.drop1, l.attn.forwardMasked(a, lengths)))
    let h = forward(l.norm2, z)
    result = trAdd(z, forward(l.drop2, forward(activeFfn(l), h)))
  else:
    let z = forward(l.norm1, trAdd(x, forward(l.drop1,
                    l.attn.forwardMasked(x, lengths))))
    result = forward(l.norm2, trAdd(z, forward(l.drop2, forward(activeFfn(l), z))))

proc transformerBlockRetainedBytes*(bsz, t, d, kvHeads, dh: int): int =
  ## Estimation des activations attention Q/K/V retenues sans checkpoint.
  attentionTrainingCacheBytes(bsz, t, t, d, kvHeads, dh)

proc forwardMasked*(l: TransformerBlockLayer,x: Tensor,lengths: seq[int]): Tensor =
  seqShape(x,l.cfg.d)
  if l.training and l.cfg.gradientCheckpoint:
    ## Garde seulement l'entrée ; forward « froid » (pas de caches enfants).
    ## Exact si dropout=0 (défaut) ; avec dropout>0 le masque est retiré au recompute.
    l.ckptX = trCopy(x)
    l.ckptLens = lengths
    let wantTrain = l.training
    l.training = false
    result = blockForwardBody(l, x, lengths)
    l.training = wantTrain
    sync(l)
    l.live = true
    l.checkpointed = true
  else:
    result = blockForwardBody(l, x, lengths)
    l.live = l.training
    l.checkpointed = false
    l.ckptX = nil
    l.ckptLens = @[]

method forward*(l: TransformerBlockLayer,x: Tensor): Tensor =
  l.forwardMasked(x,@[])

method backward*(l: TransformerBlockLayer,gy: Tensor): Tensor =
  trCheck(l.live,"transformer backward without training forward")
  if l.checkpointed:
    trCheck(l.ckptX != nil, "checkpoint sans entrée")
    ## Recompute pour reconstruire les caches d'entraînement.
    discard blockForwardBody(l, l.ckptX, l.ckptLens)
    l.checkpointed = false
    l.ckptX = nil
    l.ckptLens = @[]
  if l.cfg.preNorm:
    let dz = trAdd(gy,backward(l.norm2,backward(activeFfn(l),backward(l.drop2,gy))))
    result = trAdd(dz,backward(l.norm1,backward(l.attn,backward(l.drop1,dz))))
  else:
    let g2 = backward(l.norm2,gy)
    let gz = trAdd(g2,backward(activeFfn(l),backward(l.drop2,g2)))
    let g1 = backward(l.norm1,gz)
    result = trAdd(g1,backward(l.attn,backward(l.drop1,g1)))
  l.live = false

proc cachedStep*(l: TransformerBlockLayer,x: Tensor,c: KVCache,revision: uint64): Tensor =
  trCheck(not l.training and l.cfg.causal,"block cache: eval causal only")
  sync(l)
  if l.cfg.preNorm:
    let a = forward(l.norm1,x)
    let z = trAdd(x,l.attn.cachedStep(a,c,revision))
    result = trAdd(z,forward(activeFfn(l),forward(l.norm2,z)))
  else:
    let z = forward(l.norm1,trAdd(x,l.attn.cachedStep(x,c,revision)))
    result = forward(l.norm2,trAdd(z,forward(activeFfn(l),z)))
  l.live = false

proc cachedPrefill*(l: TransformerBlockLayer, x: Tensor, c: KVCache,
                    revision: uint64): Tensor =
  trCheck(not l.training and l.cfg.causal, "block prefill: eval causal only")
  sync(l)
  if l.cfg.preNorm:
    let a = forward(l.norm1, x)
    let z = trAdd(x, l.attn.cachedPrefill(a, c, revision))
    result = trAdd(z, forward(activeFfn(l), forward(l.norm2, z)))
  else:
    let z = forward(l.norm1, trAdd(x, l.attn.cachedPrefill(x, c, revision)))
    result = forward(l.norm2, trAdd(z, forward(activeFfn(l), z)))
  l.live = false

proc cachedStep*(l: TransformerBlockLayer, x: Tensor, c: PagedKVCache,
                 revision: uint64): Tensor =
  trCheck(not l.training and l.cfg.causal, "block paged cache: eval causal only")
  sync(l)
  if l.cfg.preNorm:
    let a = forward(l.norm1, x)
    let z = trAdd(x, l.attn.cachedStep(a, c, revision))
    result = trAdd(z, forward(activeFfn(l), forward(l.norm2, z)))
  else:
    let z = forward(l.norm1, trAdd(x, l.attn.cachedStep(x, c, revision)))
    result = forward(l.norm2, trAdd(z, forward(activeFfn(l), z)))
  l.live = false

proc cachedPrefill*(l: TransformerBlockLayer, x: Tensor, c: PagedKVCache,
                    revision: uint64): Tensor =
  trCheck(not l.training and l.cfg.causal, "block paged prefill: eval causal only")
  sync(l)
  if l.cfg.preNorm:
    let a = forward(l.norm1, x)
    let z = trAdd(x, l.attn.cachedPrefill(a, c, revision))
    result = trAdd(z, forward(activeFfn(l), forward(l.norm2, z)))
  else:
    let z = forward(l.norm1, trAdd(x, l.attn.cachedPrefill(x, c, revision)))
    result = forward(l.norm2, trAdd(z, forward(activeFfn(l), z)))
  l.live = false

proc cachedAppendBatch*[C: KVCache|PagedKVCache](l: TransformerBlockLayer;
    x: Tensor; caches: openArray[C]; revision: uint64): Tensor =
  ## One FFN/norm/output path for multiple independent causal histories.
  trCheck(not l.training and l.cfg.causal,"block batch append: eval causal only")
  sync(l)
  if l.cfg.preNorm:
    let a = forward(l.norm1,x)
    let z = trAdd(x,l.attn.cachedAppendBatch(a,caches,revision))
    result = trAdd(z,forward(activeFfn(l),forward(l.norm2,z)))
  else:
    let z = forward(l.norm1,trAdd(x,l.attn.cachedAppendBatch(x,caches,revision)))
    result = forward(l.norm2,trAdd(z,forward(activeFfn(l),z)))
  l.live = false

type DecoderBlockLayer* = ref object of Layer
  ## Encoder-decoder with pre-norm self attention, cross attention, FFN.
  cfg*: TransformerConfig
  selfAttn*,crossAttn*: AttentionLayer
  n1*,n2*,n3*: SeqNormLayer
  ff*: FeedForwardLayer
  dr1*,dr2*,dr3*: SeqDropLayer
  live: bool

proc decoderBlock*(cfg: TransformerConfig): DecoderBlockLayer =
  trCheck(cfg.causal and cfg.preNorm,"cross decoder requires causal pre-norm")
  result = DecoderBlockLayer(name: "decoderBlock",training: true,cfg: cfg)
  result.selfAttn = attention(cfg.d,cfg.heads,cfg.kvHeads,true,
    cfg.window,cfg.ropeBase,cfg.slopes, rope = effectiveRope(cfg))
  result.crossAttn = attention(cfg.d,cfg.heads,cfg.kvHeads,false)
  result.n1 = seqNorm(cfg.d,cfg.norm,cfg.eps)
  result.n2 = seqNorm(cfg.d,cfg.norm,cfg.eps)
  result.n3 = seqNorm(cfg.d,cfg.norm,cfg.eps)
  result.ff = feedForward(cfg.d,cfg.hidden,cfg.ffn)
  result.dr1 = seqDropout(cfg.dropout)
  result.dr2 = seqDropout(cfg.dropout)
  result.dr3 = seqDropout(cfg.dropout)
  for ch in [Layer(result.selfAttn),Layer(result.crossAttn),Layer(result.n1),
             Layer(result.n2),Layer(result.n3),Layer(result.ff),Layer(result.dr1),
             Layer(result.dr2),Layer(result.dr3)]:
    attach(result,ch)

proc forwardCross*(l: DecoderBlockLayer,x,memory: Tensor,
                   targetLengths: seq[int] = @[], sourceLengths: seq[int] = @[]): Tensor =
  seqShape(x,l.cfg.d); seqShape(memory,l.cfg.d)
  for ch in [Layer(l.selfAttn),Layer(l.crossAttn),Layer(l.n1),Layer(l.n2),
             Layer(l.n3),Layer(l.ff),Layer(l.dr1),Layer(l.dr2),Layer(l.dr3)]:
    ch.training = l.training
  let a = l.selfAttn.forwardMasked(forward(l.n1,x),targetLengths)
  let z1 = trAdd(x,forward(l.dr1,a))
  let cross = l.crossAttn.forwardCross(forward(l.n2,z1),memory,targetLengths,sourceLengths)
  let z2 = trAdd(z1,forward(l.dr2,cross))
  result = trAdd(z2,forward(l.dr3,forward(l.ff,forward(l.n3,z2))))
  l.live = l.training

proc backwardCross*(l: DecoderBlockLayer,gy: Tensor): tuple[dTarget,dMemory:Tensor] =
  trCheck(l.live,"decoder cache")
  let dz2 = trAdd(gy,backward(l.n3,backward(l.ff,backward(l.dr3,gy))))
  let cr = l.crossAttn.backwardCross(backward(l.dr2,dz2))
  let dz1 = trAdd(dz2,backward(l.n2,cr.dQuery))
  result.dTarget = trAdd(dz1,backward(l.n1,backward(l.selfAttn,backward(l.dr1,dz1))))
  result.dMemory = cr.dMemory
  l.live = false

method forward*(l: DecoderBlockLayer,x: Tensor): Tensor =
  raise newException(ValueError,"decoderBlock requires forwardCross(x,memory)")
method backward*(l: DecoderBlockLayer,gy: Tensor): Tensor =
  raise newException(ValueError,"decoderBlock requires backwardCross(gy)")
