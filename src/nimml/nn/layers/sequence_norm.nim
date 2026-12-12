import std/math
import ../../core/[alloc,tensor]
import ../../ops/gemm
import ../../data/rng
import ../layer
import ./sequence_common

type
  SeqNormKind* = enum snLayer, snRms
  SeqNormLayer* = ref object of Layer
    d*: int
    kind*: SeqNormKind
    eps*: float64
    savedZ, savedInv: Tensor

proc seqNorm*(d: int, kind = snLayer, eps = 1e-5,
              name = "seqNorm"): SeqNormLayer =
  trCheck(d > 0 and eps > 0 and eps < Inf, "invalid norm")
  result = SeqNormLayer(name: name, training: true, d: d, kind: kind, eps: eps)
  result.params = @[ones([d])]
  result.grads = @[zeros([d])]
  if kind == snLayer:
    result.params.add(zeros([d]))
    result.grads.add(zeros([d]))

method forward*(l: SeqNormLayer, x: Tensor): Tensor =
  trCheck(x.shape.len in {2,3} and x.shape[^1] == l.d, "norm shape")
  let xc = x.contiguous
  let rows = xc.numel div l.d
  let z = empty(x.shape)
  let iv = empty([rows])
  result = empty(x.shape)
  for r in 0..<rows:
    let base = r*l.d
    var mu, v: float64
    if l.kind == snLayer:
      for j in 0..<l.d: mu += float64(xc.basePtr[base+j])
      mu /= float64(l.d)
    for j in 0..<l.d:
      let a = float64(xc.basePtr[base+j]) - mu
      v += a*a
    let inv = 1.0 / sqrt(v/float64(l.d) + l.eps)
    iv.basePtr[r] = Scalar(inv)
    for j in 0..<l.d:
      let a = Scalar((float64(xc.basePtr[base+j])-mu)*inv)
      z.basePtr[base+j] = a
      result.basePtr[base+j] = a*l.params[0].basePtr[j]
      if l.kind == snLayer:
        result.basePtr[base+j] += l.params[1].basePtr[j]
  l.savedZ = if l.training: z else: nil
  l.savedInv = if l.training: iv else: nil

method backward*(l: SeqNormLayer, gy: Tensor): Tensor =
  trCheck(l.savedZ != nil and gy.shape == l.savedZ.shape, "norm cache")
  let gc = gy.contiguous
  let d = l.d
  result = empty(gy.shape)
  for r in 0..<(gy.numel div d):
    let base = r*d
    var sumH, sumHZ: float64
    for j in 0..<d:
      let g = gc.basePtr[base+j]
      let z = l.savedZ.basePtr[base+j]
      let h = float64(g)*float64(l.params[0].basePtr[j])
      sumH += h
      sumHZ += h*float64(z)
      l.grads[0].basePtr[j] += g*z
      if l.kind == snLayer: l.grads[1].basePtr[j] += g
    for j in 0..<d:
      let h = float64(gc.basePtr[base+j])*float64(l.params[0].basePtr[j])
      let z = float64(l.savedZ.basePtr[base+j])
      let meanH = if l.kind == snLayer: sumH/float64(d) else: 0.0
      result.basePtr[base+j] = Scalar(float64(l.savedInv.basePtr[r]) *
        (h - meanH - z*sumHZ/float64(d)))
  l.savedZ = nil
  l.savedInv = nil

