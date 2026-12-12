import std/math
import ../../core/[alloc,tensor,autograd]
import ../../data/rng
import ../../ops/[elementwise,gemm,linalg,functional]
import ../layer

type
  FlattenLayer* = ref object of Layer
    inShape: seq[int]

# ============================================================ Flatten
proc flattenTensor*(x: Tensor): Tensor =
  doAssert x.shape.len >= 2, "flatten: besoin batch"
  result = empty([x.shape[0], x.numel div x.shape[0]])
  result.copyInto(x)

proc flatten*(name = ""): FlattenLayer =
  FlattenLayer(name: name, training: true)

proc forwardFlatten(l: FlattenLayer, x: Tensor): Tensor =
  l.inShape = x.shape
  flattenTensor(x)

proc backwardFlatten(l: FlattenLayer, gy: Tensor): Tensor =
  result = empty(l.inShape)
  result.copyInto(gy)


method forward*(l: FlattenLayer,x: Tensor): Tensor = forwardFlatten(l,x)
method backward*(l: FlattenLayer,gy: Tensor): Tensor = backwardFlatten(l,gy)
