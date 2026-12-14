import std/math
import ../../core/[alloc,tensor,autograd]
import ../../data/rng
import ../../ops/[elementwise,gemm,linalg,functional]
import ../layer

type
  ActivationLayer* = ref object of Layer
    actName*: string ## "relu" | "sigmoid" | "tanh" — sérialisable (checkpoints)
    act: proc(x: Tensor): Tensor {.gcsafe.}
    bwdMask: proc(y, g: Tensor): Tensor {.gcsafe.}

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
  else:
    raise newException(ValueError, "activation inconnue: " & act)

proc forwardAct(l: ActivationLayer, x: Tensor): Tensor =
  noGrad:
    l.cacheY = l.act(x)
  result = l.cacheY

proc backwardAct(l: ActivationLayer, gy: Tensor): Tensor =
  l.bwdMask(l.cacheY, gy)


method forward*(l: ActivationLayer,x: Tensor): Tensor = forwardAct(l,x)
method backward*(l: ActivationLayer,gy: Tensor): Tensor = backwardAct(l,gy)
