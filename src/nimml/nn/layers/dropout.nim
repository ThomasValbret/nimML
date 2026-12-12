import std/math
import ../../core/[alloc,tensor,autograd]
import ../../data/rng
import ../../ops/[elementwise,gemm,linalg,functional]
import ../layer

type
  DropoutLayer* = ref object of Layer
    p*: float32
    cacheMask: Tensor

# ============================================================ Dropout
proc dropoutLayer*(p: float32, name = ""): DropoutLayer =
  if not (p >= 0 and p < 1): raise newException(ValueError,"invalid dropout probability")
  DropoutLayer(name: name, training: true, p: p)

proc forwardDropout(l: DropoutLayer, x: Tensor): Tensor =
  result = empty(x.shape)
  result.copyInto(x)
  if not l.training or l.p == 0.0:
    l.cacheMask = nil
    return
  l.cacheMask = empty(x.shape)
  let scale = 1.0 / (1.0 - l.p)
  let rng = globalRng()
  for i in 0..<x.numel:
    let keep = rng.nextF32() >= l.p
    l.cacheMask.basePtr[i] = if keep: Scalar(scale) else: 0.0
    result.basePtr[i] *= l.cacheMask.basePtr[i]

proc backwardDropout(l: DropoutLayer, gy: Tensor): Tensor =
  result = empty(gy.shape)
  if l.cacheMask == nil:
    result.copyInto(gy)
    return
  result.mulInto(gy, l.cacheMask)


method forward*(l: DropoutLayer,x: Tensor): Tensor = forwardDropout(l,x)
method backward*(l: DropoutLayer,gy: Tensor): Tensor = backwardDropout(l,gy)
