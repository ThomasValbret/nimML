import std/math
import ../../core/[alloc,tensor]
import ../../ops/gemm
import ../../data/rng
import ../layer
import ./sequence_common

type SeqDropLayer* = ref object of Layer
  p*: float64
  mask: Tensor

proc seqDropout*(p = 0.0): SeqDropLayer =
  trCheck(p >= 0 and p < 1, "dropout probability")
  SeqDropLayer(name: "seqDropout", training: true, p: p)

method forward*(l: SeqDropLayer, x: Tensor): Tensor =
  result = trCopy(x)
  l.mask = nil
  if l.training:
    l.mask = ones(x.shape)
    let r = globalRng()
    for i in 0..<x.numel:
      if l.p > 0:
        l.mask.basePtr[i] = if float64(r.nextF32()) < l.p: 0.0'f32
                           else: Scalar(1.0/(1.0-l.p))
      result.basePtr[i] *= l.mask.basePtr[i]

method backward*(l: SeqDropLayer, gy: Tensor): Tensor =
  trCheck(l.mask != nil and gy.shape == l.mask.shape, "dropout cache")
  result = trCopy(gy)
  for i in 0..<gy.numel: result.basePtr[i] *= l.mask.basePtr[i]
  l.mask = nil

