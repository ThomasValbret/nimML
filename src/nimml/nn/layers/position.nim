import std/math
import ../../core/[alloc,tensor]
import ../../ops/gemm
import ../../data/rng
import ../layer
import ./sequence_common

type PositionKind* = enum pkSinusoidal, pkLearned, pkNone
type PositionLayer* = ref object of Layer
  d*, maxLen*: int
  kind*: PositionKind
  offset: int
  savedShape: seq[int]

proc positionLayer*(d,maxLen: int, kind = pkSinusoidal): PositionLayer =
  trCheck(d > 0 and maxLen > 0, "position dimensions")
  result = PositionLayer(name: "position", training: true, d: d,
                         maxLen: maxLen, kind: kind)
  if kind == pkLearned:
    result.params = @[initWeight([maxLen,d],d,d)]
    result.grads = @[zeros([maxLen,d])]

proc forwardAt*(l: PositionLayer, x: Tensor, offset: int): Tensor =
  seqShape(x,l.d)
  let t = x.shape[1]
  trCheck(offset >= 0 and offset <= l.maxLen-t, "position outside range")
  result = trCopy(x)
  for b in 0..<x.shape[0]:
    for i in 0..<t:
      for j in 0..<l.d:
        let a = float64(offset+i)/pow(10000.0,2.0*float64(j div 2)/float64(l.d))
        let p = case l.kind
          of pkNone: 0.0'f32
          of pkLearned: l.params[0].basePtr[(offset+i)*l.d+j]
          of pkSinusoidal: Scalar(if j mod 2 == 0: sin(a) else: cos(a))
        result.basePtr[(b*t+i)*l.d+j] += p
  l.offset = offset
  l.savedShape = if l.training: x.shape else: @[]

proc forwardAtBatch*(l: PositionLayer; x: Tensor; offsets: openArray[int]): Tensor =
  ## Eval-only, one independent position offset per batch row.
  seqShape(x,l.d)
  let t = x.shape[1]
  trCheck(not l.training and offsets.len == x.shape[0], "batched position eval/shape")
  for off in offsets:
    trCheck(off >= 0 and off <= l.maxLen-t, "position outside range")
  result = trCopy(x)
  for b, off in offsets:
    for i in 0..<t:
      for j in 0..<l.d:
        let p = case l.kind
          of pkNone: 0.0'f32
          of pkLearned: l.params[0].basePtr[(off+i)*l.d+j]
          of pkSinusoidal:
            let a = float64(off+i)/pow(10000.0,2.0*float64(j div 2)/float64(l.d))
            Scalar(if j mod 2 == 0: sin(a) else: cos(a))
        result.basePtr[(b*t+i)*l.d+j] += p
  l.savedShape = @[]

method forward*(l: PositionLayer, x: Tensor): Tensor = l.forwardAt(x,0)

method backward*(l: PositionLayer, gy: Tensor): Tensor =
  trCheck(l.savedShape.len == 3 and gy.shape == l.savedShape, "position cache")
  result = trCopy(gy)
  if l.kind == pkLearned:
    for b in 0..<gy.shape[0]:
      for i in 0..<gy.shape[1]:
        for j in 0..<l.d:
          l.grads[0].basePtr[(l.offset+i)*l.d+j] += result.basePtr[(b*gy.shape[1]+i)*l.d+j]
  l.savedShape = @[]

