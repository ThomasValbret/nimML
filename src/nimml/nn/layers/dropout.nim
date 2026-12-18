import ../../core/[alloc, tensor]
import ../../data/rng
import ../../ops/elementwise
import ../layer

type
  DropoutCtx* = ref object of LayerCtx
    cacheMask*: Tensor

  DropoutLayer* = ref object of Layer
    p*: float32

# ============================================================ Dropout
proc dropoutLayer*(p: float32, name = ""): DropoutLayer =
  if not (p >= 0 and p < 1): raise newException(ValueError,"invalid dropout probability")
  DropoutLayer(name: name, training: true, p: p)

proc forwardDropoutCtx(l: DropoutLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  var y = empty(x.shape)
  y.copyInto(x)
  if not l.training or l.p == 0.0:
    return (y, LayerCtx(DropoutCtx(cacheMask: nil)))
  let mask = empty(x.shape)
  let scale = 1.0 / (1.0 - l.p)
  let rng = globalRng()
  for i in 0..<x.numel:
    let keep = rng.nextF32() >= l.p
    mask.basePtr[i] = if keep: Scalar(scale) else: 0.0
    y.basePtr[i] *= mask.basePtr[i]
  (y, LayerCtx(DropoutCtx(cacheMask: mask)))

proc backwardDropoutCtx(l: DropoutLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  discard l
  let c = DropoutCtx(ctx)
  result = empty(gy.shape)
  if c.cacheMask == nil:
    result.copyInto(gy)
    return
  result.mulInto(gy, c.cacheMask)

method parallelAutogradSafe*(l: DropoutLayer): bool =
  ## Backward reads the private saved mask, never the RNG. The stochastic
  ## forward remains serial (parallelGraphSafe is deliberately false).
  l.params.len == 0 and l.grads.len == 0

method forwardCtx*(l: DropoutLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardDropoutCtx(l, x)

method backwardCtx*(l: DropoutLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardDropoutCtx(l, ctx, gy)

method forward*(l: DropoutLayer, x: Tensor): Tensor =
  let pair = forwardDropoutCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: DropoutLayer, gy: Tensor): Tensor =
  backwardDropoutCtx(l, takeRunCtx(l), gy)
