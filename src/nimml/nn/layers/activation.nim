import std/math
import ../../core/[alloc, tensor, autograd]
import ../../ops/functional
import ../layer

type
  ActivationCtx* = ref object of LayerCtx
    cacheY*: Tensor
    cacheX: Tensor

  ActivationLayer* = ref object of Layer
    actName*: string ## "relu" | "sigmoid" | "tanh" | "gelu" — sérialisable
    constructorName: string ## immutable factory identity for backend export
    act: proc(x: Tensor): Tensor {.gcsafe.}
    bwdMask: proc(y, g: Tensor): Tensor {.gcsafe.}

proc geluApprox*(x: Tensor): Tensor =
  ## Approximation tanh (même formule que `saGelu` / ONNX Gelu approximatif).
  result = empty(x.shape)
  let xc = x.contiguous
  let px = xc.basePtr
  let pr = result.basePtr
  let c = sqrt(2.0 / PI)
  for i in 0..<x.numel:
    let v = float64(px[i])
    pr[i] = Scalar(0.5 * v * (1.0 + tanh(c * (v + 0.044715 * v * v * v))))

# ============================================================ Activations
proc activationLayer*(act: string, name = ""): ActivationLayer =
  result = ActivationLayer(name: name, training: true, actName: act, constructorName: act)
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
  of "gelu", "gelu_tanh":
    # ONNX Gelu defaults to the exact erf form; tanh is opt-in.
    if act == "gelu_tanh":
      result.act = proc(x: Tensor): Tensor {.gcsafe.} = geluApprox(x)
    else:
      result.act = proc(x: Tensor): Tensor {.gcsafe.} =
        result = empty(x.shape)
        let xc = x.contiguous
        for i in 0..<x.numel:
          let v = float64(xc.basePtr[i])
          result.basePtr[i] = Scalar(0.5 * v * (1.0 + erf(v / sqrt(2.0))))
  else:
    raise newException(ValueError, "activation inconnue: " & act)

proc canonicalActivationName*(l: ActivationLayer): string =
  ## Backend export must not trust a mutable label over a different closure.
  if l == nil or l.act == nil or l.constructorName.len == 0 or
      l.actName != l.constructorName:
    raise newException(ValueError,"activation metadata does not match its factory")
  l.constructorName

proc forwardActCtx(l: ActivationLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  var y: Tensor
  noGrad:
    y = l.act(x)
  (y, LayerCtx(ActivationCtx(cacheY: y, cacheX: (if l.actName in ["gelu", "gelu_tanh"]: x else: nil))))

proc backwardActCtx(l: ActivationLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  let c = ActivationCtx(ctx)
  if l.actName in ["gelu", "gelu_tanh"]:
    result = empty(gy.shape)
    let xc = c.cacheX.contiguous
    let gc = gy.contiguous
    for i in 0..<gy.numel:
      let v = float64(xc.basePtr[i])
      let d = if l.actName == "gelu":
                0.5 * (1.0 + erf(v / sqrt(2.0))) + v * exp(-v*v/2.0) / sqrt(2.0*PI)
              else:
                let k = sqrt(2.0/PI)
                let h = tanh(k*(v+0.044715*v*v*v))
                0.5*(1.0+h) + 0.5*v*(1.0-h*h)*k*(1.0+3.0*0.044715*v*v)
      result.basePtr[i] = Scalar(d) * gc.basePtr[i]
  else:
    result = l.bwdMask(c.cacheY, gy)

method parallelGraphSafe*(l: ActivationLayer): bool =
  l.params.len == 0 and l.grads.len == 0

method parallelAutogradSafe*(l: ActivationLayer): bool = l.parallelGraphSafe()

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
