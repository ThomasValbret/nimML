import ../../core/[alloc,tensor]
import ../../ops/simd
import ../layer
import ../transformer_ops

type FfnKind* = enum ffRelu, ffGelu, ffSwiGlu, ffGeGlu
type FeedForwardLayer* = ref object of Layer
  d*, hidden*: int
  kind*: FfnKind
  up*, gate*, down*: SeqLinearLayer
  ## Optional INT4/INT8 overlays for eval (set via backend/quantization).
  upQuant*, gateQuant*, downQuant*: Layer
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

proc ffnProj(floatL: SeqLinearLayer, quantL: Layer, x: Tensor,
             training: bool): Tensor =
  if quantL != nil:
    trCheck(not training, "quantized FFN projections are eval-only")
    quantL.training = false
    return forward(quantL, x)
  floatL.training = training
  forward(floatL, x)

proc feedForwardUsesQuant*(l: FeedForwardLayer): bool {.inline.} =
  l.upQuant != nil or l.gateQuant != nil or l.downQuant != nil

method forward*(l: FeedForwardLayer,x: Tensor): Tensor =
  seqShape(x,l.d)
  if l.training: trCheck(not feedForwardUsesQuant(l), "quantized FFN cannot train")
  let u = ffnProj(l.up, l.upQuant, x, l.training)
  let z = empty(u.shape)
  let ak = activationKind(l)
  var g: Tensor = nil
  if l.gate != nil:
    g = ffnProj(l.gate, l.gateQuant, x, l.training)
    for i in 0..<z.numel:
      z.basePtr[i] = u.basePtr[i]*Scalar(actValue(ak,float64(g.basePtr[i])))
  elif ak == saRelu:
    ## Fusion linear→ReLU sans boucle scalaire (P3).
    reluPS(z.basePtr, u.basePtr, z.numel)
  else:
    for i in 0..<z.numel: z.basePtr[i] = Scalar(actValue(ak,float64(u.basePtr[i])))
  l.savedUp = if l.training: u else: nil
  l.savedGate = if l.training: g else: nil
  result = ffnProj(l.down, l.downQuant, z, l.training)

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

proc clearFeedForwardTrainState*(l: FeedForwardLayer) =
  if l == nil: return
  l.savedUp = nil
  l.savedGate = nil

