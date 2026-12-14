## Réductions parallèles (sum/dot/mean/max).
## Buffers de parts en allocShared : sûr avec --mm:orc + threads.
## Mode déterministe (`ExecutionContext.deterministic`) : chemin séquentiel
## (indépendant du nb de threads ; perte de perf possible sur grands tenseurs).
import std/math
import ../core/[alloc, tensor]
import ../parallel/pool
import ../runtime/execution_context
import ./simd

const ReduceMinSize* = 131072
const ReduceChunks* = 64

proc sum*(t: Tensor): Scalar =
  let n = t.numel
  if n == 0: return 0.0
  let tc = t.contiguous
  let p = tc.basePtr
  if n < ReduceMinSize or isDeterministicExecution():
    return sumRangePS(p, n)
  let nChunks = ReduceChunks
  let sz = (n + nChunks - 1) div nChunks
  let parts = cast[ptr UncheckedArray[Scalar]](
                allocShared0(nChunks * sizeof(Scalar)))
  try:
    parallelForChunks(nChunks, proc(t0, t1: int) {.gcsafe.} =
      for k in t0..<t1:
        let a = k * sz
        let b = min(a + sz, n)
        parts[k] = if a < b: sumRangePS(offsetPtr(p, a), b - a) else: 0.0)
    var s: Scalar = 0
    for k in 0..<nChunks: s += parts[k]
    result = s
  finally:
    deallocShared(parts)

proc dot*(a, b: Tensor): Scalar =
  doAssert a.numel == b.numel
  let n = a.numel
  if n == 0: return 0.0
  let ac = a.contiguous; let bc = b.contiguous
  let pa = ac.basePtr; let pb = bc.basePtr
  if n < ReduceMinSize or isDeterministicExecution():
    return dotRangePS(pa, pb, n)
  let nChunks = ReduceChunks
  let sz = (n + nChunks - 1) div nChunks
  let parts = cast[ptr UncheckedArray[Scalar]](
                allocShared0(nChunks * sizeof(Scalar)))
  try:
    parallelForChunks(nChunks, proc(t0, t1: int) {.gcsafe.} =
      for k in t0..<t1:
        let s = k * sz
        let e = min(s + sz, n)
        parts[k] = if s < e:
                     dotRangePS(offsetPtr(pa, s), offsetPtr(pb, s), e - s)
                   else: 0.0)
    var s: Scalar = 0
    for k in 0..<nChunks: s += parts[k]
    result = s
  finally:
    deallocShared(parts)

proc mean*(t: Tensor): Scalar =
  if t.numel == 0: 0.0 else: t.sum / Scalar(t.numel)

proc maxVal*(t: Tensor): Scalar =
  doAssert t.numel > 0
  let tc = t.contiguous
  let p = tc.basePtr
  let n = t.numel
  if n < ReduceMinSize or isDeterministicExecution():
    var m = p[0]
    for i in 1..<n:
      if p[i] > m: m = p[i]
    return m
  let nChunks = ReduceChunks
  let sz = (n + nChunks - 1) div nChunks
  let parts = cast[ptr UncheckedArray[Scalar]](
                allocShared0(nChunks * sizeof(Scalar)))
  try:
    parallelForChunks(nChunks, proc(t0, t1: int) {.gcsafe.} =
      for k in t0..<t1:
        let a = k * sz
        let b = min(a + sz, n)
        if a < b:
          var m = p[a]
          for i in a+1..<b:
            if p[i] > m: m = p[i]
          parts[k] = m
        else:
          parts[k] = -Inf)
    var m = parts[0]
    for k in 1..<nChunks:
      if parts[k] > m: m = parts[k]
    result = m
  finally:
    deallocShared(parts)

proc argmax*(t: Tensor): int =
  let n = t.numel
  doAssert n > 0
  let tc = t.contiguous
  let p = tc.basePtr
  var m = p[0]
  result = 0
  for i in 1..<n:
    if p[i] > m:
      m = p[i]
      result = i
