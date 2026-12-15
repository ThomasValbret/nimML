## Softmax Layer — rank 2 [N, C] along the last axis.
import ../../core/tensor
import ../../ops/losses
import ../layer

type
  SoftmaxCtx = ref object of LayerCtx
    y: Tensor
  SoftmaxLayer* = ref object of Layer

proc softmaxLayer*(name = ""): SoftmaxLayer =
  SoftmaxLayer(name: name, training: true)

method forwardCtx*(l: SoftmaxLayer; x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  if x.shape.len != 2:
    raise newException(ValueError, "SoftmaxLayer: expected rank-2 [N,C], got " & $x.shape)
  let y = softmax(x)
  (y, LayerCtx(SoftmaxCtx(y: y)))

method backwardCtx*(l: SoftmaxLayer; ctx: LayerCtx; gy: Tensor): Tensor =
  if ctx == nil: raise newException(ValueError, "softmax backward without context")
  let y = SoftmaxCtx(ctx).y
  if y.shape != gy.shape: raise newException(ValueError, "softmax gradient shape")
  let g = gy.contiguous
  result = empty(y.shape)
  let cols = y.shape[1]
  for r in 0..<y.shape[0]:
    var dot = 0'f32
    for c in 0..<cols:
      let i = r*cols+c
      dot += y.basePtr[i]*g.basePtr[i]
    for c in 0..<cols:
      let i = r*cols+c
      result.basePtr[i] = y.basePtr[i]*(g.basePtr[i]-dot)

method forward*(l: SoftmaxLayer; x: Tensor): Tensor =
  let pair = forwardCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: SoftmaxLayer; gy: Tensor): Tensor =
  backwardCtx(l, takeRunCtx(l), gy)
