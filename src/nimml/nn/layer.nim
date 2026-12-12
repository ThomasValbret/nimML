## Shared neural layer contract; architecture-specific implementations override methods.
import ../core/[alloc,tensor]
import ../ops/elementwise

type
  Layer* = ref object of RootObj
    name*: string
    training*: bool
    params*: seq[Tensor]
    grads*: seq[Tensor]
    cacheY*: Tensor

method forward*(l: Layer,x: Tensor): Tensor {.base.} =
  raise newException(ValueError,"forward: unsupported layer")

method backward*(l: Layer,gy: Tensor): Tensor {.base.} =
  raise newException(ValueError,"backward: unsupported layer")

proc zeroLayerGrads*(l: Layer) =
  for g in l.grads:
    if g != nil: g.fill(0.0)

proc sgdStep*(l: Layer, lr: Scalar) =
  for i in 0..<l.params.len:
    axpy(l.params[i], l.grads[i], -lr)
