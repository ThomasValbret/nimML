import ../../core/[alloc, tensor]
import ../layer

type
  FlattenCtx* = ref object of LayerCtx
    inShape*: seq[int]

  FlattenLayer* = ref object of Layer

# ============================================================ Flatten
proc flattenTensor*(x: Tensor): Tensor =
  doAssert x.shape.len >= 2, "flatten: besoin batch"
  result = empty([x.shape[0], x.numel div x.shape[0]])
  result.copyInto(x)

proc flatten*(name = ""): FlattenLayer =
  FlattenLayer(name: name, training: true)

proc forwardFlattenCtx(l: FlattenLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  discard l
  (flattenTensor(x), LayerCtx(FlattenCtx(inShape: x.shape)))

proc backwardFlattenCtx(l: FlattenLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  discard l
  let c = FlattenCtx(ctx)
  result = empty(c.inShape)
  result.copyInto(gy)

method forwardCtx*(l: FlattenLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardFlattenCtx(l, x)

method backwardCtx*(l: FlattenLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardFlattenCtx(l, ctx, gy)

method forward*(l: FlattenLayer, x: Tensor): Tensor =
  let pair = forwardFlattenCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: FlattenLayer, gy: Tensor): Tensor =
  backwardFlattenCtx(l, takeRunCtx(l), gy)
