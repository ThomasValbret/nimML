import std/math
import ../../core/[alloc,tensor]
import ../../ops/gemm
import ../../data/rng
import ../layer
import ./sequence_common

proc meanPool*(x: Tensor, lengths: openArray[int]): Tensor =
  trCheck(x.shape.len == 3 and lengths.len == x.shape[0], "pool shape")
  let xc = x.contiguous
  let bsz = x.shape[0]; let t = x.shape[1]; let d = x.shape[2]
  result = zeros([bsz,d])
  for b in 0..<bsz:
    trCheck(lengths[b] > 0 and lengths[b] <= t, "pool length")
    for j in 0..<d:
      var s = 0.0
      for i in 0..<lengths[b]: s += float64(xc.basePtr[(b*t+i)*d+j])
      result.basePtr[b*d+j] = Scalar(s/float64(lengths[b]))

proc meanPoolBackward*(gy: Tensor, t: int, lengths: openArray[int]): Tensor =
  trCheck(gy.shape.len == 2 and lengths.len == gy.shape[0], "pool gradient")
  let gc = gy.contiguous
  let d = gy.shape[1]
  result = zeros([gy.shape[0],t,d])
  for b in 0..<gy.shape[0]:
    trCheck(lengths[b] > 0 and lengths[b] <= t, "pool length")
    for i in 0..<lengths[b]:
      for j in 0..<d:
        result.basePtr[(b*t+i)*d+j] = gc.basePtr[b*d+j]/Scalar(lengths[b])
