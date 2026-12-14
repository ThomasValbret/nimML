import std/math
import ../../core/[alloc,tensor]
import ../../ops/[gemm, simd]
import ../../data/rng
import ../layer
import ./sequence_common

type
  SeqLinearLayer* = ref object of Layer
    inF*, outF*: int
    saved: Tensor

proc seqLinear*(inF, outF: int, name = "seqLinear"): SeqLinearLayer =
  trCheck(inF > 0 and outF > 0, "invalid projection")
  result = SeqLinearLayer(name: name, training: true, inF: inF, outF: outF)
  result.params = @[initWeight([inF, outF], inF, outF), zeros([outF])]
  result.grads = @[zeros([inF, outF]), zeros([outF])]

method forward*(l: SeqLinearLayer, x: Tensor): Tensor =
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
  result = y2.reshape(shape)
  l.saved = if l.training: trCopy(xc) else: nil

method backward*(l: SeqLinearLayer, gy: Tensor): Tensor =
  trCheck(l.saved != nil, "linear backward without training forward")
  var expected = l.saved.shape
  expected[^1] = l.outF
  trCheck(gy.shape == expected, "linear gradient shape")
  let rows = l.saved.numel div l.inF
  let x2 = l.saved.reshape([rows,l.inF])
  let gc = gy.contiguous
  let g2 = gc.reshape([rows,l.outF])
  let dx = zeros([rows,l.inF])
  matmulBA(dx, g2, l.params[0])
  let xt = x2.transpose.contiguous
  matmulAccum(l.grads[0], xt, g2)
  addBiasRowsGradPS(l.grads[1].basePtr, g2.basePtr, rows, l.outF)
  result = dx.reshape(l.saved.shape)
  l.saved = nil

proc clearSeqLinearTrainState*(l: SeqLinearLayer) =
  ## Libère cache forward + tenseurs params/grads (freeze compact).
  if l == nil: return
  l.saved = nil
  l.params = @[]
  l.grads = @[]

