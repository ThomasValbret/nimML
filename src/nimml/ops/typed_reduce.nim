## Portable, ordered precision-aware forward reductions. No full-size copies
## or pool submissions: contiguous pointer loop; O(rank) strided cursor.
## Subsequent lots may specialize kernels but must preserve these contracts.
import std/math
import ../core/[dtype, tensor]

type
  TypedMoments*[F] = object
    count*: int
    mean*, variance*: F # population variance (ddof=0)
  Compensated[F] = object
    total, correction: F

template requireArithmetic(F: typedesc) =
  when not (F is float32 or F is float64):
    {.error: "arithmetic and accumulator require float32 or float64".}

func finite[F](x: F): bool {.inline.} =
  classify(x) notin {fcNan,fcInf,fcNegInf}

proc addTerm[F](s: var Compensated[F]; x: F) {.inline.} =
  # Keep IEEE special values out of the compensation formula. The callers
  # may replay finite terms with scaling if accumulation alone overflowed.
  let t = s.total + x
  if not finite(t) or not finite(s.total) or not finite(x):
    s.total = t
    s.correction = F(0)
    return
  if abs(s.total) >= abs(x):
    s.correction += (s.total - t) + x
  else:
    s.correction += (x - t) + s.total
  s.total = t

func value[F](s: Compensated[F]): F {.inline.} = s.total + s.correction

template visitValues(t, v, body: untyped) =
  block:
    let count = t.numel
    if t.isContiguous:
      let data = t.basePtr
      for i in 0..<count:
        let v {.inject.} = data[i]
        body
    else:
      var cursor = newTensorReadCursor(t)
      for i in 0..<count:
        let v {.inject.} = nextTensorValue(cursor)
        body

template visitPairs(a,b,x,y,body: untyped) =
  block:
    let count = a.numel
    if a.isContiguous and b.isContiguous:
      let pa = a.basePtr
      let pb = b.basePtr
      for i in 0..<count:
        let x {.inject.} = pa[i]
        let y {.inject.} = pb[i]
        body
    else:
      var ca = newTensorReadCursor(a)
      var cb = newTensorReadCursor(b)
      for i in 0..<count:
        let x {.inject.} = nextTensorValue(ca)
        let y {.inject.} = nextTensorValue(cb)
        body

proc sumAs*[A,C,F](a: TensorOf[A]; compute: typedesc[C];
                  accumulate: typedesc[F]): F =
  ## Neumaier summation in F; input conversion to C is explicit.
  ## Empty => +0; NaN propagates; opposite infinities => NaN.
  requireArithmetic(C)
  requireArithmetic(F)
  checkTensor(a)
  if a.requiresGrad: raise newException(TensorError,"sumAs is raw forward only")
  var acc: Compensated[F]
  visitValues(a,x):
    acc.addTerm(F(floatingCast(x,C)))
  result = acc.value
  if finite(result): return
  # Rare path: if *all converted terms* are finite, an overflowed running
  # sum can sometimes be recovered without a larger temporary buffer.
  var scale = F(0)
  visitValues(a,x):
    let term = F(floatingCast(x,C))
    if not finite(term): return
    scale = max(scale,abs(term))
  if scale > F(0):
    var scaled: Compensated[F]
    visitValues(a,x):
      scaled.addTerm(F(floatingCast(x,C))/scale)
    result = scaled.value * scale

proc sumAs*[A,F](a: TensorOf[A]; accumulate: typedesc[F]): F =
  sumAs(a,F,F)

proc separateProduct[F](a,b: F): F {.inline.} =
  ## A volatile correctly typed temporary is the scalar rounding barrier.
  ## No FMA contraction even if the native compiler enables contraction.
  ## Optimized vector implementations belong in later ISA-specific lots.
  var rounded {.volatile.}: F = a*b
  rounded

proc dotAs*[A,B,C,F](a: TensorOf[A]; b: TensorOf[B]; compute: typedesc[C];
                     accumulate: typedesc[F]): F =
  requireArithmetic(C)
  requireArithmetic(F)
  checkTensor(a)
  checkTensor(b)
  if a.requiresGrad or b.requiresGrad or a.numel != b.numel:
    raise newException(TensorError,"incompatible raw dot operands")
  var acc: Compensated[F]
  visitPairs(a,b,x,y):
    let p = separateProduct(floatingCast(x,C),floatingCast(y,C))
    acc.addTerm(F(p))
  result = acc.value
  if finite(result): return
  # Product rounding/overflow is part of the specified compute contract:
  # only replay when every already-rounded accumulator term is finite.
  var scale = F(0)
  visitPairs(a,b,x,y):
    let term = F(separateProduct(floatingCast(x,C),floatingCast(y,C)))
    if not finite(term): return
    scale = max(scale,abs(term))
  if scale > F(0):
    var scaled: Compensated[F]
    visitPairs(a,b,x,y):
      let term = F(separateProduct(floatingCast(x,C),floatingCast(y,C)))
      scaled.addTerm(term/scale)
    result = scaled.value * scale

proc dotAs*[A,B,F](a: TensorOf[A]; b: TensorOf[B]; accumulate: typedesc[F]): F =
  dotAs(a,b,F,F)

proc momentsAs*[A,F](a: TensorOf[A]; arithmetic: typedesc[F]): TypedMoments[F] =
  ## Stable two-pass centered variance with scaled deviations to avoid
  ## premature square overflow. For finite inputs whose sum overflows,
  ## recompute mean using a max-magnitude scale. Empty is undefined.
  requireArithmetic(F)
  checkTensor(a)
  if a.requiresGrad: raise newException(TensorError,"momentsAs is raw forward only")
  let n = a.numel
  if n == 0: raise newException(TensorError,"momentsAs requires nonempty input")
  result.count = n
  var acc: Compensated[F]
  var scale = F(0)
  visitValues(a,x):
    let z = floatingCast(x,F)
    if not finite(z):
      result.mean = F(NaN)
      result.variance = F(NaN)
      return
    scale = max(scale,abs(z))
    acc.addTerm(z)
  if scale == F(0): return
  let total = acc.value
  if finite(total):
    result.mean = total / F(n)
  else:
    var scaled: Compensated[F]
    visitValues(a,x):
      scaled.addTerm(floatingCast(x,F) / scale)
    result.mean = (scaled.value / F(n)) * scale
  var spread = F(0)
  visitValues(a,x):
    spread = max(spread, abs(floatingCast(x,F)-result.mean))
  if spread == F(0): return
  if not finite(spread):
    result.variance = F(Inf)
    return
  var squares: Compensated[F]
  visitValues(a,x):
    let z = (floatingCast(x,F)-result.mean)/spread
    squares.addTerm(separateProduct(z,z))
  let sigma = spread * sqrt(max(F(0),squares.value / F(n)))
  result.variance = separateProduct(sigma,sigma)

proc logSumExpAs*[A,F](a: TensorOf[A]; arithmetic: typedesc[F]): F =
  ## Two-pass shift by maximum, with explicit NaN / Inf / empty semantics.
  requireArithmetic(F)
  checkTensor(a)
  if a.requiresGrad: raise newException(TensorError,"logSumExpAs is raw forward only")
  var peak = F(-Inf)
  visitValues(a,x):
    let z = floatingCast(x,F)
    if classify(z) == fcNan: return F(NaN)
    peak = max(peak,z)
  if not finite(peak): return peak
  var acc: Compensated[F]
  visitValues(a,x):
    acc.addTerm(F(exp(floatingCast(x,F)-peak)))
  peak + F(ln(acc.value))
