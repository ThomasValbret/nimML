import std/math
import ../../core/[alloc, tensor, autograd]
import ../../ops/functional
import ../layer

type
  ActivationCtx* = ref object of LayerCtx
    cacheY*: Tensor

  ActivationLayer* = ref object of Layer
    actName*: string ## "relu" | "sigmoid" | "tanh" | "gelu" — sérialisable
    act: proc(x: Tensor): Tensor {.gcsafe.}
    bwdMask: proc(y, g: Tensor): Tensor {.gcsafe.}

proc geluApprox*(x: Tensor): Tensor =
  ## Approximation tanh (même formule que `saGelu` / ONNX Gelu approximatif).
  result = empty(x.shape)
  let px = x.contiguous.basePtr
  let pr = result.basePtr
  let c = sqrt(2.0 / PI)
  for i in 0..<x.numel:
    let v = float64(px[i])
    pr[i] = Scalar(0.5 * v * (1.0 + tanh(c * (v + 0.044715 * v * v * v))))

# ============================================================ Activations
proc activationLayer*(act: string, name = ""): ActivationLayer =
  result = ActivationLayer(name: name, training: true, actName: act)
  case act
  of "relu":
    result.act = proc(x: Tensor): Tensor {.gcsafe.} = relu(x)
    result.bwdMask = proc(y, g: Tensor): Tensor {.gcsafe.} =
      result = empty(g.shape)
      for i in 0..<g.numel:
        result.basePtr[i] = if y.basePtr[i] > 0.0: g.basePtr[i] else: 0.0
  of "sigmoid":
    result.act = proc(x: Tensor): Tensor {.gcsafe.} = sigmoid(x)
    result.bwdMask = proc(y, g: Tensor): Tensor {.gcsafe.} =
      result = empty(g.shape)
      for i in 0..<g.numel:
        let v = y.basePtr[i]
        result.basePtr[i] = g.basePtr[i] * v * (1.0 - v)
  of "tanh":
    result.act = proc(x: Tensor): Tensor {.gcsafe.} = tanh(x)
    result.bwdMask = proc(y, g: Tensor): Tensor {.gcsafe.} =
      result = empty(g.shape)
      for i in 0..<g.numel:
        let v = y.basePtr[i]
        result.basePtr[i] = g.basePtr[i] * (1.0 - v * v)
  of "gelu":
    result.act = proc(x: Tensor): Tensor {.gcsafe.} = geluApprox(x)
    result.bwdMask = proc(y, g: Tensor): Tensor {.gcsafe.} =
      ## Backward via dérivée de l'approx tanh (entrée reconstruite non stockée:
      ## utilise y≈gelu(x) de façon numérique faible — pour l'inférence ONNX
      ## le backward n'est pas requis ; stub identité pour compiler le graphe.
      discard y
      result = g.contiguous
  else:
    raise newException(ValueError, "activation inconnue: " & act)

proc forwardActCtx(l: ActivationLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  var y: Tensor
  noGrad:
    y = l.act(x)
  (y, LayerCtx(ActivationCtx(cacheY: y)))

proc backwardActCtx(l: ActivationLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  let c = ActivationCtx(ctx)
  l.bwdMask(c.cacheY, gy)

method forwardCtx*(l: ActivationLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardActCtx(l, x)

method backwardCtx*(l: ActivationLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardActCtx(l, ctx, gy)

method forward*(l: ActivationLayer, x: Tensor): Tensor =
  let pair = forwardActCtx(l, x)
  stashRunCtx(l, pair.ctx)
  # Keep legacy cacheY for any external reader during the step.
  l.cacheY = ActivationCtx(pair.ctx).cacheY
  pair.y

method backward*(l: ActivationLayer, gy: Tensor): Tensor =
  result = backwardActCtx(l, takeRunCtx(l), gy)
  l.cacheY = nil
