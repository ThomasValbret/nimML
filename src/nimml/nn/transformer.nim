## T14 — FFN, transformer / decoder blocks.
import ../core/[alloc,tensor]
import ../ops/nn_layers
import ./[transformer_ops,attention]

type FfnKind* = enum ffRelu, ffGelu, ffSwiGlu, ffGeGlu
type FeedForwardLayer* = ref object of Layer
  d*, hidden*: int
  kind*: FfnKind
  up*, gate*, down*: SeqLinearLayer
  savedUp,savedGate: Tensor

proc feedForward*(d,hidden: int, kind = ffGelu): FeedForwardLayer =
  trCheck(d > 0 and hidden > 0,"FFN dimensions")
  result = FeedForwardLayer(name: "feedForward",training: true,d: d,hidden: hidden,kind: kind)
  result.up = seqLinear(d,hidden,"up")
  attach(result,result.up)
  if kind in {ffSwiGlu,ffGeGlu}:
    result.gate = seqLinear(d,hidden,"gate")
    attach(result,result.gate)
  result.down = seqLinear(hidden,d,"down")
  attach(result,result.down)

proc activationKind(l: FeedForwardLayer): SeqActKind =
  case l.kind
  of ffRelu: saRelu
  of ffGelu,ffGeGlu: saGelu
  of ffSwiGlu: saSilu

method forward*(l: FeedForwardLayer,x: Tensor): Tensor =
  seqShape(x,l.d)
  l.up.training = l.training
  l.down.training = l.training
  let u = forward(l.up,x)
  let z = empty(u.shape)
  let ak = activationKind(l)
  var g: Tensor = nil
  if l.gate != nil:
    l.gate.training = l.training
    g = forward(l.gate,x)
    for i in 0..<z.numel:
      z.basePtr[i] = u.basePtr[i]*Scalar(actValue(ak,float64(g.basePtr[i])))
  else:
    for i in 0..<z.numel: z.basePtr[i] = Scalar(actValue(ak,float64(u.basePtr[i])))
  l.savedUp = if l.training: u else: nil
  l.savedGate = if l.training: g else: nil
  result = forward(l.down,z)

method backward*(l: FeedForwardLayer,gy: Tensor): Tensor =
  trCheck(l.savedUp != nil,"FFN cache")
  let dz = backward(l.down,gy)
  let du = empty(dz.shape)
  let ak = activationKind(l)
  if l.gate == nil:
    for i in 0..<dz.numel:
      du.basePtr[i] = dz.basePtr[i]*Scalar(actDerivative(ak,float64(l.savedUp.basePtr[i])))
    result = backward(l.up,du)
  else:
    let dg = empty(dz.shape)
    for i in 0..<dz.numel:
      let v = float64(l.savedGate.basePtr[i])
      du.basePtr[i] = dz.basePtr[i]*Scalar(actValue(ak,v))
      dg.basePtr[i] = dz.basePtr[i]*l.savedUp.basePtr[i]*Scalar(actDerivative(ak,v))
    result = trAdd(backward(l.up,du),backward(l.gate,dg))
  l.savedUp = nil
  l.savedGate = nil

type TransformerConfig* = object
  d*, heads*, kvHeads*, hidden*: int
  causal*, preNorm*: bool
  norm*: SeqNormKind
  ffn*: FfnKind
  dropout*, eps*, ropeBase*: float64
  window*: int
  slopes*: seq[float64]

proc transformerConfig*(d,heads,hidden: int, causal = false): TransformerConfig =
  TransformerConfig(d: d,heads: heads,kvHeads: heads,hidden: hidden,
    causal: causal,preNorm: true,norm: snLayer,ffn: ffGelu,
    dropout: 0.0,eps: 1e-5,ropeBase: 0.0,window: 0)

type TransformerBlockLayer* = ref object of Layer
  cfg*: TransformerConfig
  attn*: AttentionLayer
  norm1*,norm2*: SeqNormLayer
  ff*: FeedForwardLayer
  drop1*,drop2*: SeqDropLayer
  live: bool

proc transformerBlock*(cfg: TransformerConfig): TransformerBlockLayer =
  result = TransformerBlockLayer(name: "transformerBlock",training: true,cfg: cfg)
  result.attn = attention(cfg.d,cfg.heads,cfg.kvHeads,cfg.causal,
    cfg.window,cfg.ropeBase,cfg.slopes)
  result.norm1 = seqNorm(cfg.d,cfg.norm,cfg.eps)
  result.norm2 = seqNorm(cfg.d,cfg.norm,cfg.eps)
  result.ff = feedForward(cfg.d,cfg.hidden,cfg.ffn)
  result.drop1 = seqDropout(cfg.dropout)
  result.drop2 = seqDropout(cfg.dropout)
  for ch in [Layer(result.attn),Layer(result.norm1),Layer(result.norm2),
             Layer(result.ff),Layer(result.drop1),Layer(result.drop2)]:
    attach(result,ch)

proc sync(l: TransformerBlockLayer) =
  for ch in [Layer(l.attn),Layer(l.norm1),Layer(l.norm2),
             Layer(l.ff),Layer(l.drop1),Layer(l.drop2)]:
    ch.training = l.training

proc forwardMasked*(l: TransformerBlockLayer,x: Tensor,lengths: seq[int]): Tensor =
  seqShape(x,l.cfg.d)
  sync(l)
  if l.cfg.preNorm:
    let a = forward(l.norm1,x)
    let z = trAdd(x,forward(l.drop1,l.attn.forwardMasked(a,lengths)))
    let h = forward(l.norm2,z)
    result = trAdd(z,forward(l.drop2,forward(l.ff,h)))
  else:
    let z = forward(l.norm1,trAdd(x,forward(l.drop1,l.attn.forwardMasked(x,lengths))))
    result = forward(l.norm2,trAdd(z,forward(l.drop2,forward(l.ff,z))))
  l.live = l.training

method forward*(l: TransformerBlockLayer,x: Tensor): Tensor =
  l.forwardMasked(x,@[])

method backward*(l: TransformerBlockLayer,gy: Tensor): Tensor =
  trCheck(l.live,"transformer backward without training forward")
  if l.cfg.preNorm:
    let dz = trAdd(gy,backward(l.norm2,backward(l.ff,backward(l.drop2,gy))))
    result = trAdd(dz,backward(l.norm1,backward(l.attn,backward(l.drop1,dz))))
  else:
    let g2 = backward(l.norm2,gy)
    let gz = trAdd(g2,backward(l.ff,backward(l.drop2,g2)))
    let g1 = backward(l.norm1,gz)
    result = trAdd(g1,backward(l.attn,backward(l.drop1,g1)))
  l.live = false

proc cachedStep*(l: TransformerBlockLayer,x: Tensor,c: KVCache,revision: uint64): Tensor =
  trCheck(not l.training and l.cfg.causal,"block cache: eval causal only")
  sync(l)
  if l.cfg.preNorm:
    let a = forward(l.norm1,x)
    let z = trAdd(x,l.attn.cachedStep(a,c,revision))
    result = trAdd(z,forward(l.ff,forward(l.norm2,z)))
  else:
    let z = forward(l.norm1,trAdd(x,l.attn.cachedStep(x,c,revision)))
    result = forward(l.norm2,trAdd(z,forward(l.ff,z)))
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
    cfg.window,cfg.ropeBase,cfg.slopes)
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
