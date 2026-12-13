import std/math
import ../../core/[alloc,tensor]
import ../../ops/simd
import ../../data/rng
import ../layer

proc trCheck*(ok: bool, msg: string) =
  if not ok: raise newException(ValueError, msg)

proc seqShape*(x: Tensor, d: int) =
  trCheck(x != nil and x.shape.len == 3, "expected [B,T,D]")
  trCheck(x.shape[0] > 0 and x.shape[1] > 0 and x.shape[2] == d,
          "invalid sequence shape")

proc trCopy*(x: Tensor): Tensor =
  result = empty(x.shape)
  result.copyInto(x)

proc trAdd*(a, b: Tensor): Tensor =
  ## Residual add SIMD (P3) — alloue la sortie une fois.
  trCheck(a.shape == b.shape, "residual shape mismatch")
  let ac = a.contiguous
  let bc = b.contiguous
  result = empty(a.shape)
  let n = a.numel
  if n > 0:
    addPS(result.basePtr, ac.basePtr, bc.basePtr, n)

proc trAddInto*(dst, a, b: Tensor) =
  ## dst = a + b (formes identiques, dst contigu).
  trCheck(a.shape == b.shape and dst.shape == a.shape, "residual shape mismatch")
  let ac = a.contiguous
  let bc = b.contiguous
  trCheck(dst.isContiguous, "trAddInto: dst contigu requis")
  let n = a.numel
  if n > 0:
    addPS(dst.basePtr, ac.basePtr, bc.basePtr, n)

proc initWeight*(shape: openArray[int], fanIn, fanOut: int): Tensor =
  trCheck(fanIn > 0 and fanOut > 0, "invalid fan")
  result = empty(shape)
  let r = globalRng()
  let s = Scalar(sqrt(2.0 / (float64(fanIn) + float64(fanOut))))
  for i in 0..<result.numel:
    result.basePtr[i] = s * r.normal()

proc attach*(parent, child: Layer) =
  ## One owner per parameter; no implicit weight tying.
  for i, p in child.params:
    parent.params.add(p)
    parent.grads.add(child.grads[i])
