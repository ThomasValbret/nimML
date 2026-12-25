## Ordered precision-aware forward reductions/contractions. No full-size copies
## or pool submissions: contiguous pointer loop; O(rank) strided cursor.
## CPU contraction microkernels preserve the scalar ordered contract.
import std/math
import ../core/[dtype, tensor]
import ../backend/cpu_features
import ../backend/precision/[ordered_contract, compact_contract]

type
  TypedMoments*[F] = object
    count*: int
    mean*, variance*: F # population variance (ddof=0)
  TypedContractionStats* = object
    ## Thread-local observation of the last raw typed contraction, not a plan
    ## promise. Native cells = finite SIMD results; replayed cells = fallback.
    isa*: CpuIsa
    nativeCells*, scalarCells*, replayedCells*: int
    nativeF16Conversion*: bool
  Compensated[F] = object
    total, correction: F

var lastContraction {.threadvar.}: TypedContractionStats

proc lastTypedContractionStats*(): TypedContractionStats =
  lastContraction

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

# Matrix contractions share the exact same product barrier and compensated
# accumulator as dotAs. No per-cell tensor/view allocation or validation.
proc contractCell[A,B,C,F](ap: ptr UncheckedArray[A]; bp: ptr UncheckedArray[B];
    ai, bi, astep, bstep, k: int; initial: F; compute: typedesc[C]): F {.inline.} =
  var acc: Compensated[F]
  acc.addTerm(initial)
  template termAt(p: int): F =
    F(separateProduct(floatingCast(ap[ai+p*astep],C),
                      floatingCast(bp[bi+p*bstep],C)))
  for p in 0..<k:
    acc.addTerm(termAt(p))
  result = acc.value
  if finite(result) or not finite(initial): return
  var scale = abs(initial)
  for p in 0..<k:
    let term = termAt(p)
    if not finite(term): return
    scale = max(scale,abs(term))
  if scale > F(0):
    var scaled: Compensated[F]
    scaled.addTerm(initial/scale)
    for p in 0..<k:
      scaled.addTerm(termAt(p)/scale)
    result = scaled.value * scale

proc contractionShape[A,B](a: TensorOf[A]; b: TensorOf[B]; vector: static bool): seq[int] =
  checkTensor(a)
  checkTensor(b)
  if a.requiresGrad or b.requiresGrad:
    raise newException(TensorError,"matrix contraction is raw forward only")
  if a.shape.len != 2 or b.shape.len != (if vector: 1 else: 2) or
      a.shape[1] != b.shape[0]:
    raise newException(TensorError,"incompatible matrix contraction operands")
  when vector: @[a.shape[0]]
  else: @[a.shape[0],b.shape[1]]

proc validateDestination[A,B,R](dst: TensorOf[R]; a: TensorOf[A]; b: TensorOf[B];
    expected: openArray[int]) =
  checkTensor(dst)
  if dst.requiresGrad or dst.shape != expected or not dst.isContiguous:
    raise newException(TensorError,"contraction destination must be untracked, contiguous and correctly shaped")
  # Conservative storage-level alias rejection: disjoint views of a shared
  # allocation are also refused. No partial writes before validation.
  when R is A:
    if sameBuffer(dst,a): raise newException(TensorError,"destination aliases lhs")
  when R is B:
    if sameBuffer(dst,b): raise newException(TensorError,"destination aliases rhs")

proc contractInto[A,B,C,F,R](dst: TensorOf[R]; a: TensorOf[A]; b: TensorOf[B];
    compute: typedesc[C]; accumulate: typedesc[F]; add: bool; vector: static bool) =
  requireArithmetic(C)
  requireArithmetic(F)
  requireArithmetic(R)
  let m = a.shape[0]
  let k = a.shape[1]
  let n = (when vector: 1 else: b.shape[1])
  lastContraction = TypedContractionStats(isa:isaScalar)
  if m == 0 or n == 0: return
  if k == 0:
    if not add:
      for i in 0..<dst.numel: dst.basePtr[i] = R(0)
    return
  let ap = a.unsafeStorage.data
  let bp = b.unsafeStorage.data
  let cp = dst.basePtr
  let ar = a.strides[0]
  let ac = a.strides[1]
  let br = b.strides[0]
  let bc = (when vector: 0 else: b.strides[1])
  template scalarCell(i,j: int) =
    block:
      let ci = i*n+j
      let initial = if add: F(cp[ci]) else: F(0)
      cp[ci] = R(contractCell[A,B,C,F](ap,bp,a.offset+i*ar,b.offset+j*bc,ac,br,k,initial,C))

  # Compact (or F32) storage, FP32 products and compensated accumulation.
  when C is float32 and F is float32 and R is float32 and
      (A is Float16 or A is BFloat16 or A is float32) and
      (B is Float16 or B is BFloat16 or B is float32):
    var stats: CompactStats
    compactContraction(stats,dst,a,b,m,k,n,ar,ac,br,bc,add,true,scalarCell)
    lastContraction = TypedContractionStats(isa:stats.isa,nativeCells:stats.nativeCells,
      scalarCells:stats.scalarCells,replayedCells:stats.replayedCells,
      nativeF16Conversion:stats.nativeF16Conversion)
  else:
    template countedScalar(i,j: int) =
      scalarCell(i,j)
      inc lastContraction.scalarCells

    # FP64 accum/output, F64 storage or matching F32 storage. Other contracts
    # retain the scalar reference (including mixed storage and compact half).
    # Complete SIMD lanes compute independent cells, never horizontal K sums.
    when F is float64 and R is float64 and
         ((A is float64 and B is float64 and C is float64) or
          (A is float32 and B is float32)):
      if k >= 8 and (m >= 2 or n >= 2):
        let mode = (when A is float64: orderedF64
                    elif C is float32: orderedF32Product
                    else: orderedF64Product)
        let dispatch = orderedDispatch(mode)
        if dispatch.kernel != nil:
          let lanes = dispatch.lanes
          # Prefer contiguous rows of B, otherwise contiguous rows of A
          # (transposed inputs / GEMV), then strided independent lanes.
          let alongN = n >= lanes and (bc == 1 or ar != 1 or m < lanes)
          if alongN or m >= lanes:
            lastContraction.isa = dispatch.isa
            let addFlag = cint(ord(add))
            if alongN:
              # Small N/M tiles preserve nearby cache lines across adjacent
              # rows, keeping the complete ordered K state in vector registers.
              const rowTile = 8
              const colTile = 64
              var i0 = 0
              while i0 < m:
                let iEnd = i0+min(rowTile,m-i0)
                var j0 = 0
                while j0 < n:
                  let jEnd = j0+min(colTile,n-j0)
                  for i in i0..<iEnd:
                    var j = j0
                    while jEnd-j >= lanes:
                      let mask = dispatch.kernel(offsetPtr(cp,i*n+j),
                        offsetPtr(ap,a.offset+i*ar), offsetPtr(bp,b.offset+j*bc),
                        int64(k),int64(ac),int64(br),int64(bc),1'i64,addFlag)
                      if mask == (1'u32 shl lanes)-1:
                        lastContraction.nativeCells += lanes
                      else:
                        for l in 0..<lanes:
                          if (mask and (1'u32 shl l)) != 0:
                            inc lastContraction.nativeCells
                          else:
                            inc lastContraction.replayedCells
                            countedScalar(i,j+l)
                      j += lanes
                    while j < jEnd:
                      countedScalar(i,j)
                      inc j
                  j0 = jEnd
                i0 = iEnd
            else:
              var i = 0
              while m-i >= lanes:
                for j in 0..<n:
                  let mask = dispatch.kernel(offsetPtr(cp,i*n+j),
                    offsetPtr(bp,b.offset+j*bc),offsetPtr(ap,a.offset+i*ar),
                    int64(k),int64(br),int64(ac),int64(ar),int64(n),addFlag)
                  if mask == (1'u32 shl lanes)-1:
                    lastContraction.nativeCells += lanes
                  else:
                    for l in 0..<lanes:
                      if (mask and (1'u32 shl l)) != 0:
                        inc lastContraction.nativeCells
                      else:
                        inc lastContraction.replayedCells
                        countedScalar(i+l,j)
                i += lanes
              while i < m:
                for j in 0..<n: countedScalar(i,j)
                inc i
            return
    for i in 0..<m:
      for j in 0..<n: countedScalar(i,j)

proc matmulAs*[A,B,C,F,R](a: TensorOf[A]; b: TensorOf[B];
    compute: typedesc[C]; accumulate: typedesc[F]; output: typedesc[R]): TensorOf[R] =
  ## Ordered, separate rounded products and compensated accumulation.
  ## Output is allocated exactly once, with no scratch storage.
  let sh = contractionShape(a,b,false)
  result = emptyOf[R](sh)
  contractInto(result,a,b,C,F,false,false)

proc matvecAs*[A,B,C,F,R](a: TensorOf[A]; b: TensorOf[B];
    compute: typedesc[C]; accumulate: typedesc[F]; output: typedesc[R]): TensorOf[R] =
  let sh = contractionShape(a,b,true)
  result = emptyOf[R](sh)
  contractInto(result,a,b,C,F,false,true)

proc matmulIntoAs*[A,B,C,F,R](dst: TensorOf[R]; a: TensorOf[A]; b: TensorOf[B];
    compute: typedesc[C]; accumulate: typedesc[F]; add = false) =
  ## add=true includes the old destination, converted to accumulator type,
  ## as the first compensated term; K=0 is a no-op in add mode.
  let sh = contractionShape(a,b,false)
  validateDestination(dst,a,b,sh)
  contractInto(dst,a,b,C,F,add,false)

proc matvecIntoAs*[A,B,C,F,R](dst: TensorOf[R]; a: TensorOf[A]; b: TensorOf[B];
    compute: typedesc[C]; accumulate: typedesc[F]; add = false) =
  let sh = contractionShape(a,b,true)
  validateDestination(dst,a,b,sh)
  contractInto(dst,a,b,C,F,add,true)
