import std/math
import ../../core/[alloc,tensor]
import ../../ops/[gemm, simd]
import ../../data/rng
import ../layer
import ./sequence_common

type
  SeqLinearCtx* = ref object of LayerCtx
    saved*: Tensor

  SeqLinearLayer* = ref object of Layer
    inF*, outF*: int

proc seqLinear*(inF, outF: int, name = "seqLinear"): SeqLinearLayer =
  trCheck(inF > 0 and outF > 0, "invalid projection")
  result = SeqLinearLayer(name: name, training: true, inF: inF, outF: outF)
  result.params = @[initWeight([inF, outF], inF, outF), zeros([outF])]
  result.grads = @[zeros([inF, outF]), zeros([outF])]

proc forwardSeqLinearCtx(l: SeqLinearLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  trCheck(x.shape.len in {2,3} and x.shape[^1] == l.inF, "linear shape")
  let rows = x.numel div l.inF
  trCheck(rows > 0, "empty projection")
  let xc = x.contiguous
  let x2 = xc.reshape([rows, l.inF])
  let y2 = zeros([rows, l.outF])
  matmul(y2, x2, l.params[0])
  addBiasRows(y2, l.params[1])
  var shape = x.shape
  shape[^1] = l.outF
  let y = y2.reshape(shape)
  let saved = if l.training: trCopy(xc) else: nil
  (y, LayerCtx(SeqLinearCtx(saved: saved)))

proc backwardSeqLinearCtx(l: SeqLinearLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  let c = SeqLinearCtx(ctx)
  trCheck(c.saved != nil, "linear backward without training forward")
  var expected = c.saved.shape
  expected[^1] = l.outF
  trCheck(gy.shape == expected, "linear gradient shape")
  let rows = c.saved.numel div l.inF
  let x2 = c.saved.reshape([rows,l.inF])
  let gc = gy.contiguous
  let g2 = gc.reshape([rows,l.outF])
  let dx = zeros([rows,l.inF])
  matmulBA(dx, g2, l.params[0])
  let xt = x2.transpose.contiguous
  matmulAccum(l.grads[0], xt, g2)
  addBiasRowsGradPS(l.grads[1].basePtr, g2.basePtr, rows, l.outF)
  dx.reshape(c.saved.shape)

method parallelGraphSafe*(l: SeqLinearLayer): bool = true

method parallelAutogradSafe*(l: SeqLinearLayer): bool =
  l.parallelGraphSafe() and l.params.len==2 and l.grads.len==2 and
    l.params[0]!=nil and l.params[1]!=nil and l.grads[0]!=nil and l.grads[1]!=nil

method forwardCtx*(l: SeqLinearLayer, x: Tensor): tuple[y: Tensor, ctx: LayerCtx] =
  forwardSeqLinearCtx(l, x)

method backwardCtx*(l: SeqLinearLayer, ctx: LayerCtx, gy: Tensor): Tensor =
  backwardSeqLinearCtx(l, ctx, gy)

method forward*(l: SeqLinearLayer, x: Tensor): Tensor =
  let pair = forwardSeqLinearCtx(l, x)
  stashRunCtx(l, pair.ctx)
  pair.y

method backward*(l: SeqLinearLayer, gy: Tensor): Tensor =
  backwardSeqLinearCtx(l, takeRunCtx(l), gy)

proc clearSeqLinearTrainState*(l: SeqLinearLayer) =
  ## Libère cache forward + tenseurs params/grads (freeze compact).
  if l == nil: return
  l.runCtx = nil
  l.params = @[]
  l.grads = @[]
