## Discrétisation ZOH pour S4D diagonal (réel).
##
## A continu = −exp(A_log) (toujours négatif → décroissance stable).
## Δ > 0 (souvent softplus(·) + clamp).
##
## Exact ZOH (diagonal) :
##   ABar = exp(Δ · A)
##   BBar = (ABar − 1) / A · B     (A ≠ 0)
##
## Forme Mamba (approx. courante, défaut) :
##   ABar = exp(Δ · A)
##   BBar = Δ · B
import std/math
import ../../../core/[alloc, tensor]
import ../../../ops/simd
import ../../../parallel/pool

type
  ZohKind* = enum
    zohMamba ## BBar = Δ · B
    zohExact ## BBar = (ABar − 1) / A · B

proc softplusScalar*(x: Scalar): Scalar {.inline.} =
  ## softplus(x) = log(1 + exp(x)), stable.
  if x > Scalar(20): x
  elif x < Scalar(-20): exp(x)
  else: ln(Scalar(1) + exp(x))

proc softplusPS*(d, a: ptr UncheckedArray[Scalar]; n: int) =
  ## softplus élément-wise (portable ; ISA dédié plus tard si besoin).
  for i in 0..<n:
    d[i] = softplusScalar(a[i])

proc clampDelta*(delta: var Scalar; dtMin, dtMax: Scalar) {.inline.} =
  if delta < dtMin: delta = dtMin
  elif delta > dtMax: delta = dtMax

proc aFromLog*(aLog: Scalar): Scalar {.inline.} =
  ## A = −exp(A_log).
  -exp(aLog)

proc discretizeZohDiag*(
    aLog, delta, b: Tensor;
    aBar, bBar: Tensor;
    kind = zohMamba) =
  ## Remplit ABar / BBar.
  ## aLog  : [D, N]
  ## delta : [B, T, D]
  ## b     : [B, T, N]
  ## aBar, bBar : [B, T, D, N] (préalloués, contigus)
  doAssert aLog.shape.len == 2
  let D = aLog.shape[0]
  let N = aLog.shape[1]
  doAssert delta.shape.len == 3 and delta.shape[2] == D
  let B = delta.shape[0]
  let T = delta.shape[1]
  doAssert b.shape == @[B, T, N]
  doAssert aBar.shape == @[B, T, D, N] and bBar.shape == @[B, T, D, N]
  doAssert aLog.isContiguous and delta.isContiguous and b.isContiguous
  doAssert aBar.isContiguous and bBar.isContiguous

  let pA = aLog.basePtr
  let pDt = delta.basePtr
  let pB = b.basePtr
  let pABar = aBar.basePtr
  let pBBar = bBar.basePtr

  var independent=not sameBuffer(aBar,bBar)
  for input in [aLog,delta,b]:
    if sameBuffer(aBar,input) or sameBuffer(bBar,input): independent=false
  let work=if independent: float64(B)*float64(T)*float64(D)*float64(N) else: 0.0
  parallelForWork(B*T*D,work,proc(lo,hi:int) {.gcsafe.} =
    for task in lo..<hi:
      let d=task mod D
      let t=(task div D) mod T
      let bi=task div D div T
      let dt = pDt[(bi * T + t) * D + d]
      for n in 0..<N:
        let a = aFromLog(pA[d * N + n])
        let ab = exp(dt * a)
        let idx = ((bi * T + t) * D + d) * N + n
        pABar[idx] = ab
        let bv = pB[(bi * T + t) * N + n]
        case kind
        of zohMamba:
          pBBar[idx] = dt * bv
        of zohExact:
          # (ABar - 1) / A * B ; A < 0 donc pas de division par 0
          pBBar[idx] = ((ab - Scalar(1)) / a) * bv
  )

proc packBuX*(bBar, x, buX: Tensor) =
  ## buX[b,t,d,n] = bBar[b,t,d,n] * x[b,t,d]  (broadcast sur N).
  ## bBar, buX : [B,T,D,N] ; x : [B,T,D]
  doAssert bBar.shape.len == 4 and x.shape.len == 3
  let B = bBar.shape[0]
  let T = bBar.shape[1]
  let D = bBar.shape[2]
  let N = bBar.shape[3]
  doAssert x.shape == @[B, T, D]
  doAssert buX.shape == bBar.shape
  doAssert bBar.isContiguous and x.isContiguous and buX.isContiguous
  let pBb = bBar.basePtr
  let pX = x.basePtr
  let pBu = buX.basePtr
  let work=if sameBuffer(buX,bBar) or sameBuffer(buX,x): 0.0
           else: float64(B)*float64(T)*float64(D)*float64(N)
  parallelForWork(B*T*D,work,proc(lo,hi:int) {.gcsafe.} =
    for task in lo..<hi:
      let d=task mod D
      let t=(task div D) mod T
      let bi=task div D div T
      let xv = pX[(bi * T + t) * D + d]
      let base = ((bi * T + t) * D + d) * N
      if N >= 8:
        scalePS(offsetPtr(pBu, base), offsetPtr(pBb, base), xv, N)
      else:
        for n in 0..<N:
          pBu[base + n] = pBb[base + n] * xv
  )
