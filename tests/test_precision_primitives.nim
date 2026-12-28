## Direct F64 narrowing at every adjacent finite target boundary, independent
## dyadic reference; exact-rational / Decimal fixture for reductions.
import std/[math,json,options]
import nimml/core/[tensor,dtype,alloc]
import nimml/ops/precision_ops
import nimml/runtime/execution_context

template rejectTensor(body:untyped) =
  block:
    var failed = false
    try: body
    except TensorError: failed = true
    doAssert failed

template rejectPrecision(body:untyped) =
  block:
    var failed = false
    try: body
    except PrecisionError: failed = true
    doAssert failed

func targetValue(code, fractionBits, bias: int): float64 =
  # Independent mathematical decode of positive finite target bits.
  let unit = 1 shl fractionBits
  let e = code div unit
  let f = code mod unit
  if e == 0: float64(f) * pow(2.0,float64(1-bias-fractionBits))
  else: float64(unit+f) * pow(2.0,float64(e-bias-fractionBits))

proc boundaries(fractionBits,bias,infCode:int; bf:bool) =
  template narrowed(v:float64):uint16 =
    (if bf: uint16(toBFloat16(v)) else: uint16(toFloat16(v)))
  for code in 0..<infCode:
    let lo = targetValue(code,fractionBits,bias)
    let hi = targetValue(code+1,fractionBits,bias)
    let mid = (lo+hi)*0.5
    let bits = cast[uint64](mid)
    let below = cast[float64](bits-1)
    let above = cast[float64](bits+1)
    let tie = if (code and 1)==0: code else: code+1
    doAssert narrowed(lo) == uint16(code)
    doAssert narrowed(-lo) == (uint16(code) or 0x8000'u16)
    doAssert narrowed(below) == uint16(code)
    doAssert narrowed(mid) == uint16(tie)
    doAssert narrowed(above) == uint16(code+1)
    doAssert narrowed(-below) == (uint16(code) or 0x8000'u16)
    doAssert narrowed(-mid) == (uint16(tie) or 0x8000'u16)
    doAssert narrowed(-above) == (uint16(code+1) or 0x8000'u16)
    let positive = if bf: toFloat64(BFloat16(uint16(code))) else: toFloat64(Float16(uint16(code)))
    let negative = if bf: toFloat64(BFloat16(uint16(code) or 0x8000'u16))
                   else: toFloat64(Float16(uint16(code) or 0x8000'u16))
    doAssert cast[uint64](positive) == cast[uint64](lo)
    doAssert cast[uint64](negative) == cast[uint64](-lo)
  doAssert narrowed(Inf) == uint16(infCode)
  doAssert narrowed(-Inf) == uint16(infCode or 0x8000)
  doAssert narrowed(cast[float64](1'u64)) == 0
  doAssert narrowed(cast[float64](0x8000000000000001'u64)) == 0x8000'u16
  doAssert narrowed(cast[float64](0x7ff0000000000001'u64)) ==
    uint16(infCode or (1 shl (fractionBits-1)))
  doAssert narrowed(cast[float64](0xfff0000000000001'u64)) ==
    uint16(infCode or 0x8000 or (1 shl (fractionBits-1)))

boundaries(10,15,0x7c00,false)
boundaries(7,127,0x7f80,true)
# Just above a tie: binary32 transit loses the extra precision.
let midpoint = 1.0 + pow(2.0,-11.0)
let justAbove = cast[float64](cast[uint64](midpoint)+1'u64)
doAssert uint16(toFloat16(justAbove)) == 0x3c01'u16
doAssert uint16(toFloat16(float32(justAbove))) == 0x3c00'u16
let bfMid = 1.0 + pow(2.0,-8.0)
let bfAbove = cast[float64](cast[uint64](bfMid)+1'u64)
doAssert uint16(toBFloat16(bfAbove)) == 0x3f81'u16
doAssert uint16(toBFloat16(float32(bfAbove))) == 0x3f80'u16

proc fromValues[T](values:openArray[T]):TensorOf[T] =
  result = emptyOf[T]([values.len])
  for i,v in values: result.basePtr[i] = v

proc close(actual,reference:float64; scale=1e-12) =
  let tol = scale * max(1e-300,abs(reference))
  doAssert abs(actual-reference) <= tol,
    "actual=" & $actual & " reference=" & $reference & " tolerance=" & $tol

let fixture = parseFile("tests/fixtures/precision_primitives.json")
doAssert fixture["cases"].len == 22
proc qualifyOracle(threads:int) =
  let ctx = newExecutionContext(threads=threads,deterministic=true,memoryLimit=10_000_000)
  try:
    withContext(ctx):
      for c in fixture["cases"]:
        var xs,ys:seq[float64]
        for x in c["x"]: xs.add(x.getFloat)
        for y in c["y"]: ys.add(y.getFloat)
        let a = fromValues(xs)
        let b = fromValues(ys)
        let r = c["reference"]
        close(sumAs(a,float64),r["sum"].getFloat)
        close(dotAs(a,b,float64),r["dot"].getFloat)
        let m = momentsAs(a,float64)
        doAssert m.count == xs.len
        close(m.mean,r["mean"].getFloat)
        close(m.variance,r["variance"].getFloat,1e-10)
        close(logSumExpAs(a,float64),r["logsumexp"].getFloat)
    doAssert memoryUsed(ctx)==0
  finally: shutdown(ctx)
qualifyOracle(1)
qualifyOracle(4)

let fp64 = newPrecisionPolicy(uniformPrecision(dtFloat64))
let a64 = fromValues([1e16,1.0,-1e16])
doAssert sumPrecisionAs(a64,fp64,float64) == 1.0
doAssert sumPrecisionAs(a64,fp64,float64) == sumAs(a64,float64)
rejectPrecision: discard sumPrecision(a64,fp64)
rejectPrecision: discard matmulPrecision(a64,a64,fp64)
doAssert dotPrecisionAs(a64,fromValues([1.0,1.0,1.0]),fp64,float64)==1.0
close(momentsPrecisionAs(a64,fp64,float64).mean,1.0/3.0)
close(logSumExpPrecisionAs(a64,fp64,float64),1e16)
let a32 = fromValues([1e8'f32,1'f32,-1e8'f32])
let wideSum = newPrecisionPolicy(precisionSpec(dtFloat32,dtFloat32,dtFloat32,dtFloat32,dtFloat64))
doAssert sumPrecision(a32,wideSum)==1'f32
let h = fromValues([65504.0,1.0,-65504.0]).to(Float16)
let hp = newPrecisionPolicy(precisionSpec(dtFloat16,dtFloat16,dtFloat64,dtFloat32,dtFloat64))
doAssert sumPrecisionAs(h,hp,float64)==1.0

let x = fromValues([1.0'f32+pow(2'f32,-23'f32), -(1.0'f32+pow(2'f32,-22'f32))])
let y = fromValues([1.0'f32+pow(2'f32,-23'f32),1.0'f32])
let round32 = newPrecisionPolicy(precisionSpec(dtFloat32,dtFloat32,dtFloat64,dtFloat32,dtFloat64,separateProduct=true))
let round64 = newPrecisionPolicy(precisionSpec(dtFloat32,dtFloat32,dtFloat64,dtFloat64,dtFloat64,separateProduct=true))
doAssert dotPrecisionAs(x,y,round32,float64) == 0.0
doAssert dotPrecisionAs(x,y,round64,float64) == pow(2.0,-46.0)

let mat = emptyOf[float64]([3,4])
for i in 0..<mat.numel: mat.basePtr[i] = float64(i+1)
let tr = mat.transpose
let compact = tr.to(Float16)
doAssert compact.shape == @[4,3]
for i in 0..<4:
  for j in 0..<3: doAssert toFloat64(compact[i,j]) == mat[j,i]
doAssert sumAs(tr,float64) == 78.0
doAssert dotAs(tr,compact,float64) == 650.0
let reverse = unsafeTensorOf(mat.unsafeStorage,[12],[-1],11)
let rev = reverse.to(BFloat16).to(float64)
for i in 0..<12: doAssert rev.basePtr[i] == float64(12-i)
doAssert sumAs(reverse,float64) == 78.0
let br = fromValues([2.0]).broadcastTo([3,4])
doAssert sumAs(br,float64) == 24.0
doAssert dotAs(br,mat,float64) == 156.0
let highRank = fromValues([1.0,2.0]).broadcastTo([2,1,1,1,1,1,1,1,1,2])
doAssert sumAs(highRank,float64)==6.0
doAssert highRank.to(Float16).numel==4
rejectTensor: discard unsafeTensorOf(mat.unsafeStorage,[3],[high(int)],0).to(Float16)
rejectTensor: discard unsafeTensorOf(mat.unsafeStorage,[3],[low(int)],0).to(Float16)
rejectTensor: discard sumAs(unsafeTensorOf(mat.unsafeStorage,[3],[high(int)],0),float64)

# Rank-0, empty, nonfinite and extreme finite moments.
doAssert sumAs(zerosOf[float64]([0,5]),float64)==0.0
doAssert logSumExpAs(zerosOf[float64]([0]),float64)== -Inf
rejectTensor: discard momentsAs(zerosOf[float64]([0]),float64)
let scalar = fullOf[float64]([],3.5)
doAssert sumAs(scalar,float64)==3.5 and scalar.to(BFloat16).numel==1
doAssert classify(sumAs(fromValues([Inf,-Inf]),float64)) == fcNan
doAssert sumAs(fromValues([Inf,1.0]),float64)==Inf
let overflowing = fromValues([1e308,1e308,-1e308])
doAssert sumAs(overflowing,float64)==1e308
doAssert dotAs(overflowing,fromValues([1.0,1.0,1.0]),float64)==1e308
doAssert sumAs(fromValues([1e308,1e308]),float64)==Inf
doAssert classify(dotAs(fromValues([1e308,-1e308]),fromValues([2.0,2.0]),float64)) == fcNan
# Already-rounded products overflow; a wider sum cannot undo that.
doAssert classify(dotAs(fromValues([0.0]),fromValues([Inf]),float64))==fcNan
doAssert logSumExpAs(fromValues([-Inf,-Inf]),float64)== -Inf
doAssert logSumExpAs(fromValues([Inf,0.0]),float64)==Inf
doAssert classify(logSumExpAs(fromValues([Inf,NaN]),float64))==fcNan
doAssert classify(momentsAs(fromValues([Inf,0.0]),float64).variance)==fcNan
let huge = momentsAs(fromValues([1e308,1e308]),float64)
doAssert huge.mean==1e308 and huge.variance==0.0
let spread = momentsAs(fromValues([1e154,-1e154,0.0]),float64)
close(spread.variance, (2.0/3.0)*1e308)
let tracked = fromValues([1'f32,2'f32]); tracked.requiresGrad = true
rejectTensor: discard sumAs(tracked,float64)
rejectPrecision: discard sumPrecisionAs(tracked,newPrecisionPolicy(),float32)

# The strided cast fits exactly the input+output reservation, with no dense
# source clone. Reductions do not reserve any tensor workspace.
let mem = newExecutionContext(threads=1, memoryLimit=
  precisionStorageBytes(dtFloat64,12)+precisionStorageBytes(dtFloat16,12))
try:
  withContext(mem):
    let v = onesOf[float64]([3,4]).transpose
    let before = memoryUsed(mem)
    doAssert sumAs(v,float64)==12.0 and memoryUsed(mem)==before
    let half = v.to(Float16)
    doAssert half.numel==12
    doAssert memoryPeakUsed(mem)==mem.memoryLimit
  doAssert memoryUsed(mem)==0
finally: shutdown(mem)
echo "PASS 64384 adjacent boundaries, signed midpoint neighbors, 22 oracle cases x 2 contexts, raw storage/stride/precision semantics"

# Lot 46: independent integer/dyadic oracle. Accumulating integer products
# then dividing by 64 gives an exact reference without floating GEMM.
proc oracleMatrix(m,k,n:int; threads:int) =
  let ctx = newExecutionContext(threads=threads,deterministic=true,memoryLimit=1_000_000)
  try:
    withContext(ctx):
      let left = emptyOf[float64]([k,m])
      let right = emptyOf[float64]([n,k])
      func lhs(i,p:int):int = (i*37+p*13+3) mod 31-15
      func rhs(p,j:int):int = (p*17+j*7+5) mod 29-14
      for i in 0..<m:
        for p in 0..<k: left.basePtr[p*m+i] = float64(lhs(i,p))/8.0
      for p in 0..<k:
        for j in 0..<n: right.basePtr[j*k+p] = float64(rhs(p,j))/8.0
      let a = left.transpose
      let b = right.transpose
      let before = memoryUsed(ctx)
      let result = matmulPrecisionAs(a,b,fp64,float64)
      doAssert memoryUsed(ctx)==before+precisionStorageBytes(dtFloat64,m*n)
      doAssert memoryPeakUsed(ctx)==memoryUsed(ctx)
      doAssert result.shape == @[m,n]
      for i in 0..<m:
        for j in 0..<n:
          var total = 0'i64
          for p in 0..<k: total += int64(lhs(i,p)*rhs(p,j))
          doAssert result[i,j] == float64(total)/64.0
      let c = emptyOf[float64]([m,n])
      let initial = memoryUsed(ctx)
      matmulPrecisionInto(c,a,b,fp64)
      matmulPrecisionInto(c,a,b,fp64,add=true)
      doAssert memoryUsed(ctx)==initial and memoryPeakUsed(ctx)==initial
      for i in 0..<m:
        for j in 0..<n: doAssert c[i,j]==2.0*result[i,j]
      if n>0:
        let v = unsafeTensorOf(right.unsafeStorage,[k],[1],0)
        let y = matvecPrecisionAs(a,v,fp64,float64)
        let z = zerosOf[float64]([m])
        matvecPrecisionInto(z,a,v,fp64)
        matvecPrecisionInto(z,a,v,fp64,add=true)
        for i in 0..<m:
          doAssert y[i]==result[i,0]
          doAssert z[i]==2.0*y[i]
    doAssert memoryUsed(ctx)==0
  finally: shutdown(ctx)

for threads in [1,4]:
  for shape in [[1,1,1],[1,17,7],[3,7,5],[5,65,3],[7,33,11],
                [0,5,3],[3,0,5],[3,5,0]]:
    oracleMatrix(shape[0],shape[1],shape[2],threads)

# Negative strides, nonzero offsets and broadcast inputs.
let base = fromValues([1.0,2.0,3.0,4.0,5.0,6.0,7.0,8.0])
let revA = unsafeTensorOf(base.unsafeStorage,[2,3],[-4,-1],7)
let revB = unsafeTensorOf(base.unsafeStorage,[3,2],[-2,1],4)
let revC = matmulPrecisionAs(revA,revB,fp64,float64)
doAssert revC[0,0]==8*5+7*3+6*1 and revC[0,1]==8*6+7*4+6*2
doAssert revC[1,0]==4*5+3*3+2*1 and revC[1,1]==4*6+3*4+2*2
let broadcast = fromValues([2.0]).broadcastTo([3,5])
let broadY = matmulAs(revA,broadcast,float64,float64,float64)
for j in 0..<5:
  doAssert broadY[0,j]==42.0 and broadY[1,j]==18.0
let revV = unsafeTensorOf(base.unsafeStorage,[3],[-2],5)
let revY = matvecAs(revA,revV,float64,float64,float64)
doAssert revY[0]==8*6+7*4+6*2 and revY[1]==4*6+3*4+2*2

# Product width, not merely output/accumulator width, changes the residual.
let mx = x.reshape([1,2])
let my = y.reshape([2,1])
doAssert matmulPrecisionAs(mx,my,round32,float64)[0,0]==0.0
doAssert matmulPrecisionAs(mx,my,round64,float64)[0,0]==pow(2.0,-46.0)
doAssert matvecPrecisionAs(mx,y,round64,float64)[0]==pow(2.0,-46.0)
let f32wide = newPrecisionPolicy(precisionSpec(dtFloat32,dtFloat32,dtFloat32,dtFloat64,dtFloat64))
doAssert matmulPrecision(mx,my,f32wide)[0,0]==pow(2'f32,-46'f32)
let c64 = a64.reshape([1,3])
let ones64 = onesOf[float64]([3,1])
doAssert matmulPrecisionAs(c64,ones64,fp64,float64)[0,0]==1.0
let hugeA = overflowing.reshape([1,3])
doAssert matmulAs(hugeA,ones64,float64,float64,float64)[0,0]==1e308
let cancellation = fromValues([1e16,1.0]).reshape([1,2])
let dest = fullOf[float64]([1,1],-1e16)
matmulIntoAs(dest,cancellation,onesOf[float64]([2,1]),float64,float64,add=true)
doAssert dest[0,0]==1.0
let zeroK = zerosOf[float64]([1,0])
let zeroB = zerosOf[float64]([0,1])
dest.basePtr[0] = -0.0
matmulIntoAs(dest,zeroK,zeroB,float64,float64,add=true)
doAssert cast[uint64](dest[0,0])==0x8000000000000000'u64
matmulIntoAs(dest,zeroK,zeroB,float64,float64)
doAssert cast[uint64](dest[0,0])==0'u64
doAssert classify(matmulAs(fromValues([0.0]).reshape([1,1]),
  fromValues([Inf]).reshape([1,1]),float64,float64,float64)[0,0])==fcNan
doAssert classify(matmulAs(fromValues([1e308,-1e308]).reshape([1,2]),
  fullOf[float64]([2,1],2.0),float64,float64,float64)[0,0])==fcNan

# All four physical floating formats can feed the typed route; output and
# compute width remain independent. Old compact route is tested separately.
let compactPolicy = newPrecisionPolicy(precisionSpec(dtFloat16,dtBFloat16,dtFloat64,dtFloat32,dtFloat64))
let compactA = revA.to(Float16)
let compactB = revB.to(BFloat16)
let compactC = matmulPrecisionAs(compactA,compactB,compactPolicy,float64)
for i in 0..<2:
  for j in 0..<2: doAssert compactC[i,j]==revC[i,j]

# Rejections occur before writes or allocation; alias is conservative.
let guard = fullOf[float64]([2,2],-9.0)
let aSquare = onesOf[float64]([2,2])
rejectTensor: matmulIntoAs(aSquare,aSquare,aSquare,float64,float64)
rejectTensor: matmulIntoAs(guard.transpose,aSquare,aSquare,float64,float64)
rejectTensor: matmulIntoAs(guard,revA,aSquare,float64,float64)
let overlap = unsafeTensorOf(guard.unsafeStorage,[2,2],[0,1],0)
rejectTensor: matmulIntoAs(overlap,aSquare,aSquare,float64,float64)
let invalid = unsafeTensorOf(base.unsafeStorage,[2,3],[high(int),1],0)
rejectTensor: matmulIntoAs(guard,invalid,revB,float64,float64)
for i in 0..<4: doAssert guard.basePtr[i]== -9.0 and aSquare.basePtr[i]==1.0
rejectPrecision: discard matmulPrecisionAs(revA,revB,fp64,float32)
rejectPrecision: discard matvecPrecisionAs(revA,y,fp64,float64)
rejectPrecision: discard matmulPrecisionAs(aSquare,aSquare,newPrecisionPolicy(),float64)
let trackedMatrix = ones([2,2])
trackedMatrix.requiresGrad = true
rejectPrecision: discard matmulPrecisionAs(trackedMatrix,trackedMatrix,newPrecisionPolicy(),float32)
rejectTensor: matmulIntoAs(trackedMatrix,ones([2,2]),ones([2,2]),float32,float32)
rejectPrecision: matmulPrecisionInto(zeros([2,2]),ones([2,2]),ones([2,2]),newPrecisionPolicy())

# Exact allocator budget: no scratch or hidden dense copies.
let budget = precisionStorageTotal([precisionStorageBytes(dtFloat64,15),
  precisionStorageBytes(dtFloat64,21),precisionStorageBytes(dtFloat64,35)])
let matrixMemory = newExecutionContext(threads=1,memoryLimit=budget)
try:
  withContext(matrixMemory):
    let a = onesOf[float64]([3,5]).transpose
    let b = onesOf[float64]([7,3]).transpose
    let before = memoryUsed(matrixMemory)
    let outp = matmulPrecisionAs(a,b,fp64,float64)
    doAssert memoryUsed(matrixMemory)-before==precisionStorageBytes(dtFloat64,35)
    doAssert memoryPeakUsed(matrixMemory)==budget
    matmulPrecisionInto(outp,a,b,fp64,add=true)
    doAssert outp[4,6]==6.0
  doAssert memoryUsed(matrixMemory)==0
finally: shutdown(matrixMemory)

# Analytic derivative of sum(A B): dA = ones B^T, dB = A^T ones.
# This is a raw mathematical oracle, not a claim of typed autograd support.
let ga = fromValues([1.0,2.0,3.0,4.0,5.0,6.0]).reshape([2,3])
let gb = fromValues([2.0,-1.0,4.0,3.0,1.0,5.0]).reshape([3,2])
let gy = onesOf[float64]([2,2])
let da = matmulAs(gy,gb.transpose,float64,float64,float64)
let db = matmulAs(ga.transpose,gy,float64,float64,float64)
for i in 0..<2:
  for p in 0..<3: doAssert da[i,p]==gb[p,0]+gb[p,1]
for p in 0..<3:
  for j in 0..<2: doAssert db[p,j]==ga[0,p]+ga[1,p]
let delta = 0.125
for idx in 0..<ga.numel:
  let old = ga.basePtr[idx]
  ga.basePtr[idx] = old+delta
  let hi = sumAs(matmulAs(ga,gb,float64,float64,float64),float64)
  ga.basePtr[idx] = old-delta
  let lo = sumAs(matmulAs(ga,gb,float64,float64,float64),float64)
  ga.basePtr[idx] = old
  doAssert (hi-lo)/(2*delta)==da.basePtr[idx]
echo "PASS typed GEMM/GEMV: 16 exact integer oracle shape/context pairs, products, strides, destination/alias, budget, analytic derivatives"

# Lot 47: compare the identical product/Neumaier contract bit-for-bit across
# every safe backend. Independent integer oracle above remains unchanged.
# Shapes cross full vector groups, tile boundaries, and scalar tails.
import nimml/backend/cpu_features

proc identical(a,b: float64) =
  if classify(a) == fcNan: doAssert classify(b) == fcNan
  else: doAssert cast[uint64](a) == cast[uint64](b), $a & " != " & $b

proc compareBackend[T,C](backend: BackendKind; compute: typedesc[C]) =
  const m=9
  const k=19
  const n=67
  let scalarCtx = newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
  let nativeCtx = newExecutionContext(threads=1,backend=backend,deterministic=true)
  let a = emptyOf[T]([m,k])
  let b = emptyOf[T]([k,n])
  for i in 0..<a.numel:
    a.basePtr[i] = T(float64((i*41+5) mod 73-36)/7.0 * pow(2.0,float64(i mod 21-10)))
  for i in 0..<b.numel:
    b.basePtr[i] = T(float64((i*29+11) mod 97-48)/9.0 * pow(2.0,float64(i mod 17-8)))
  # One contaminated output column and nearby finite lanes exercise replay.
  b.basePtr[3*n+1] = T(Inf)
  b.basePtr[7*n+2] = T(NaN)
  when T is float64:
    # Accumulator overflow recoverable by scaling in scalar replay.
    for p in 0..<k: b.basePtr[p*n+3] = 0.0
    a.basePtr[0]=1.0; a.basePtr[1]=1.0; a.basePtr[2]=1.0
    b.basePtr[3]=1e308; b.basePtr[n+3]=1e308; b.basePtr[2*n+3]= -1e308
    b.basePtr[4]=cast[float64](1'u64)
  else:
    # Distinct FP32 and FP64 rounded products, including range overflow.
    a.basePtr[0]=T(1.0+pow(2.0,-23.0)); a.basePtr[1]=T(-(1.0+pow(2.0,-22.0)))
    b.basePtr[0]=T(1.0+pow(2.0,-23.0)); b.basePtr[n]=T(1)
    b.basePtr[4]=cast[float32](1'u32)
  let leftT = emptyOf[T]([k,m])
  let rightT = emptyOf[T]([n,k])
  for i in 0..<m:
    for p in 0..<k: leftT.basePtr[p*m+i]=a[i,p]
  for p in 0..<k:
    for j in 0..<n: rightT.basePtr[j*k+p]=b[p,j]
  let negative = unsafeTensorOf(b.unsafeStorage,[k,n],[n,-1],n-1)
  let broadcast = unsafeTensorOf(b.unsafeStorage,[k,n],[n,0],0)
  var nativeCount = 0
  var replayCount = 0
  try:
    for pair in [(a,b),(leftT.transpose,rightT.transpose),(a,negative),(a,broadcast)]:
      let reference = emptyOf[float64]([m,n])
      let actual = emptyOf[float64]([m,n])
      for add in [false,true]:
        for i in 0..<reference.numel:
          reference.basePtr[i] = if i mod 11 == 0: -0.0 else: float64(i mod 17-8)/3.0
          actual.basePtr[i]=reference.basePtr[i]
        withContext(scalarCtx):
          matmulIntoAs(reference,pair[0],pair[1],C,float64,add)
          doAssert lastTypedContractionStats().nativeCells==0
        withContext(nativeCtx):
          matmulIntoAs(actual,pair[0],pair[1],C,float64,add)
          let stats=lastTypedContractionStats()
          doAssert stats.nativeCells+stats.scalarCells==m*n
          nativeCount+=stats.nativeCells
          replayCount+=stats.replayedCells
        for i in 0..<actual.numel: identical(reference.basePtr[i],actual.basePtr[i])
    let v=emptyOf[T]([k])
    for p in 0..<k: v.basePtr[p]=T(float64(p mod 5-2)/3.0)
    for left in [a,leftT.transpose]:
      let refv=emptyOf[float64]([m])
      let got=emptyOf[float64]([m])
      withContext(scalarCtx): matvecIntoAs(refv,left,v,C,float64)
      withContext(nativeCtx):
        matvecIntoAs(got,left,v,C,float64)
        let stats=lastTypedContractionStats()
        doAssert stats.nativeCells+stats.scalarCells==m
        nativeCount+=stats.nativeCells
      for i in 0..<m: identical(refv[i],got[i])
    when defined(nimmlForceScalar) or not (defined(gcc) or defined(clang)):
      doAssert nativeCount==0
    else:
      if nativeCtx.isa != isaScalar:
        doAssert nativeCount>0 and replayCount>0
      else: doAssert nativeCount==0 and replayCount==0
    echo "PASS ordered SIMD backend=",nativeCtx.isa," storage=",dtypeName(dtypeOf(T)),
      " product=",dtypeName(dtypeOf(C))," finite SIMD cells=",nativeCount," replay=",replayCount
  finally:
    shutdown(scalarCtx)
    shutdown(nativeCtx)

for backend in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
  compareBackend[float64,float64](backend,float64)
  compareBackend[float32,float32](backend,float32)
  compareBackend[float32,float64](backend,float64)

# Lot 48: exhaust all compact input encodings on each supported decoder,
# including portable F16 on x86 hosts with F16C. NaN payload may be quieted.
import nimml/backend/precision/compact_contract
import nimml/ops/mixed_matmul

proc identical32(a,b: float32) =
  if classify(a) == fcNan: doAssert classify(b) == fcNan
  else: doAssert cast[uint32](a) == cast[uint32](b), $a & " != " & $b

proc decodeAll(backend: BackendKind) =
  let ctx = newExecutionContext(threads=1,backend=backend)
  try:
    withContext(ctx):
      for hardwareHalf in [false,true]:
        let d = compactDispatch(true,hardwareHalf)
        if d.decode == nil: continue
        var bits: array[16,uint16]
        var decoded: array[16,float32]
        for kind in [1.cint,2.cint]:
          var i = 0
          while i < 65536:
            for l in 0..<d.lanes: bits[l]=uint16(i+l)
            d.decode(addr decoded[0],addr bits[0],kind)
            for l in 0..<d.lanes:
              let expected = if kind == 1: toFloat32(Float16(bits[l]))
                             else: toFloat32(BFloat16(bits[l]))
              identical32(expected,decoded[l])
            i += d.lanes
        echo "PASS exhaustive compact decode ",d.isa," F16C=",d.nativeF16Conversion
  finally: shutdown(ctx)

func compactValue[T](x: float32): T =
  when T is Float16: toFloat16(x)
  elif T is BFloat16: toBFloat16(x)
  else: x

proc compareCompact[A,B](backend: BackendKind) =
  const m=17
  const k=67
  const n=19
  let scalarCtx=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
  let nativeCtx=newExecutionContext(threads=1,backend=backend,deterministic=true)
  let a=emptyOf[A]([m,k])
  let b=emptyOf[B]([k,n])
  for i in 0..<a.numel:
    a.basePtr[i]=compactValue[A](float32((i*41+5) mod 73-36)/7'f32*pow(2'f32,float32(i mod 21-10)))
  for i in 0..<b.numel:
    b.basePtr[i]=compactValue[B](float32((i*29+11) mod 97-48)/9'f32*pow(2'f32,float32(i mod 17-8)))
  b.basePtr[3*n+1]=compactValue[B](float32(Inf))
  b.basePtr[7*n+2]=compactValue[B](float32(NaN))
  when B is Float16: b.basePtr[4]=Float16(1'u16)
  elif B is BFloat16: b.basePtr[4]=BFloat16(1'u16)
  else: b.basePtr[4]=cast[float32](1'u32)
  # Accumulator overflow recoverable by scaling, for storage with wide range.
  when B isnot Float16:
    for p in 0..<k: b.basePtr[p*n+3]=compactValue[B](0)
    for p in 0..<3: a.basePtr[p]=compactValue[A](1)
    b.basePtr[3]=compactValue[B](2e38'f32)
    b.basePtr[n+3]=compactValue[B](2e38'f32)
    b.basePtr[2*n+3]=compactValue[B](-2e38'f32)
  let at=emptyOf[A]([k,m])
  let bt=emptyOf[B]([n,k])
  for i in 0..<m:
    for p in 0..<k: at.basePtr[p*m+i]=a[i,p]
  for p in 0..<k:
    for j in 0..<n: bt.basePtr[j*k+p]=b[p,j]
  let negative=unsafeTensorOf(b.unsafeStorage,[k,n],[-n,-1],k*n-1)
  let broadcast=unsafeTensorOf(b.unsafeStorage,[k,n],[n,0],0)
  let leftNeg=unsafeTensorOf(a.unsafeStorage,[m,k],[k,-1],k-1)
  var nativeCount,replays: int
  try:
    for pair in [(a,b),(at.transpose,bt.transpose),(a,negative),(a,broadcast),(leftNeg,b)]:
      let reference=emptyOf[float32]([m,n])
      let actual=emptyOf[float32]([m,n])
      for add in [false,true]:
        for i in 0..<reference.numel:
          reference.basePtr[i]=if i mod 11 == 0: -0'f32 else: float32(i mod 17-8)/3
          actual.basePtr[i]=reference.basePtr[i]
        withContext(scalarCtx):
          matmulIntoAs(reference,pair[0],pair[1],float32,float32,add)
          doAssert lastTypedContractionStats().nativeCells==0
        withContext(nativeCtx):
          let live=memoryUsed(nativeCtx)
          matmulIntoAs(actual,pair[0],pair[1],float32,float32,add)
          doAssert memoryUsed(nativeCtx)==live
          let stats=lastTypedContractionStats()
          doAssert stats.nativeCells+stats.scalarCells==m*n
          nativeCount+=stats.nativeCells
          replays+=stats.replayedCells
        for i in 0..<actual.numel: identical32(reference.basePtr[i],actual.basePtr[i])
      when A isnot float32 or B isnot float32:
        var refReduced, gotReduced: Tensor
        withContext(scalarCtx):
          refReduced=matmulReduced(pair[0],pair[1])
          doAssert lastReducedContractionStats().nativeCells==0
        withContext(nativeCtx):
          gotReduced=matmulReduced(pair[0],pair[1])
          let stats=lastReducedContractionStats()
          doAssert stats.nativeCells+stats.scalarCells==m*n
          nativeCount+=stats.nativeCells
          replays+=stats.replayedCells
        for i in 0..<actual.numel: identical32(refReduced.basePtr[i],gotReduced.basePtr[i])
    let v=emptyOf[B]([k])
    for p in 0..<k: v.basePtr[p]=compactValue[B](float32(p mod 5-2)/3)
    for left in [a,at.transpose,leftNeg]:
      let refv=emptyOf[float32]([m])
      let got=emptyOf[float32]([m])
      withContext(scalarCtx): matvecIntoAs(refv,left,v,float32,float32)
      withContext(nativeCtx):
        matvecIntoAs(got,left,v,float32,float32)
        let stats=lastTypedContractionStats()
        doAssert stats.nativeCells+stats.scalarCells==m
        nativeCount+=stats.nativeCells
      for i in 0..<m: identical32(refv[i],got[i])
    withContext(nativeCtx):
      let d=compactDispatch(A is Float16 or B is Float16)
      if d.kernel != nil: doAssert nativeCount>0 and replays>0
      else: doAssert nativeCount==0 and replays==0
    echo "PASS compact ",nativeCtx.isa," ",dtypeName(dtypeOf(A)),"/",dtypeName(dtypeOf(B)),
      " finite SIMD cells=",nativeCount," replay=",replays
  finally:
    shutdown(scalarCtx)
    shutdown(nativeCtx)

for backend in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
  decodeAll(backend)
  compareCompact[Float16,Float16](backend)
  compareCompact[Float16,BFloat16](backend)
  compareCompact[Float16,float32](backend)
  compareCompact[BFloat16,Float16](backend)
  compareCompact[BFloat16,BFloat16](backend)
  compareCompact[BFloat16,float32](backend)
  compareCompact[float32,Float16](backend)
  compareCompact[float32,BFloat16](backend)
  compareCompact[float32,float32](backend)

# Large complete-K tiles exercise parallel output ownership, including
# non-contiguous layouts, add mode and nonfinite replay in more than one task.
proc strictTileQualification[F: SomeFloat](backend: BackendKind; _:typedesc[F]) =
  const m=65
  const k=257
  const n=67
  let a=emptyOf[F]([m,k])
  let b=emptyOf[F]([k,n])
  let at=emptyOf[F]([k,m])
  let bt=emptyOf[F]([n,k])
  for i in 0..<m:
    for p in 0..<k:
      let x=F(float64((i*41+p*7) mod 73-36)/7.0 * pow(2.0,float64(p mod 15-7)))
      a.basePtr[i*k+p]=x
      at.basePtr[p*m+i]=x
  for p in 0..<k:
    for j in 0..<n:
      let x=if j==5 and p==3: F(Inf)
            elif j==n-2 and p==7: F(NaN)
            else: F(float64((p*29+j*17) mod 97-48)/9.0 * pow(2.0,float64(p mod 19-9)))
      b.basePtr[p*n+j]=x
      bt.basePtr[j*k+p]=x
  let reversed=unsafeTensorOf(b.unsafeStorage,[k,n],[n,-1],n-1)
  let scalar=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
  let single=newExecutionContext(threads=1,backend=backend,deterministic=true)
  let parallel=newExecutionContext(threads=4,backend=backend,deterministic=true)
  var totalTasks=0
  try:
    for pair in [(a,b),(at.transpose,bt.transpose),(a,reversed)]:
      for add in [false,true]:
        let reference=emptyOf[F]([m,n])
        let actual=emptyOf[F]([m,n])
        for i in 0..<reference.numel:
          reference.basePtr[i]=if i mod 11==0:F(-0.0) else:F(float64(i mod 23-11)/13)
        withContext(scalar):
          matmulIntoAs(reference,pair[0],pair[1],F,F,add)
        for ctx in [single,parallel]:
          for i in 0..<actual.numel:
            actual.basePtr[i]=if i mod 11==0:F(-0.0) else:F(float64(i mod 23-11)/13)
          withContext(ctx):
            resetTensorAllocationCount()
            matmulIntoAs(actual,pair[0],pair[1],F,F,add)
            doAssert tensorAllocationCount()==0
            let stats=lastTypedContractionStats()
            doAssert stats.nativeCells+stats.scalarCells==m*n
            when not defined(nimmlForceScalar) and (defined(gcc) or defined(clang)):
              if ctx.isa!=isaScalar:
                doAssert stats.nativeCells>0 and stats.replayedCells>0
                doAssert stats.tileTasks==(if ctx.threads==1:1 else:4)
              else: doAssert stats.nativeCells==0
            else: doAssert stats.nativeCells==0
            totalTasks+=stats.tileTasks
          for i in 0..<actual.numel:
            when F is float64: identical(reference.basePtr[i],actual.basePtr[i])
            else: identical32(reference.basePtr[i],actual.basePtr[i])
    echo "PASS strict complete-K tiles ",dtypeName(dtypeOf(F))," ",parallel.isa," tasks=", totalTasks
  finally:
    shutdown(scalar); shutdown(single); shutdown(parallel)

for backend in [backendAuto,backendAvx2,backendAvx512,backendNeon]:
  strictTileQualification(backend,float32)
  strictTileQualification(backend,float64)

# Explicit inner-axis partitioning (one broadcast row), plus partial
# register tiles of two/three rows. All output cells remain independent.
proc strictInnerAndPartial[F:SomeFloat](_:typedesc[F]) =
  let scalar=newExecutionContext(threads=1,backend=backendScalar,deterministic=true)
  let native=newExecutionContext(threads=4,backend=backendAuto,deterministic=true)
  try:
    for (m,k,n) in [(6,257,19),(7,257,19),(1,513,2049)]:
      let a=emptyOf[F]([m,k])
      let row=emptyOf[F]([1,n])
      for i in 0..<a.numel: a.basePtr[i]=F(float64(i mod 19-9)/7.0)
      for j in 0..<n: row.basePtr[j]=F(float64(j mod 23-11)/13.0)
      let b=row.broadcastTo([k,n])
      let x=emptyOf[F]([m,n])
      let y=emptyOf[F]([m,n])
      withContext(scalar): matmulIntoAs(x,a,b,F,F)
      withContext(native):
        matmulIntoAs(y,a,b,F,F)
        let stat=lastTypedContractionStats()
        when not defined(nimmlForceScalar) and (defined(gcc) or defined(clang)):
          if native.isa!=isaScalar:
            doAssert stat.tileTasks==(if m==1:4 else:1)
            doAssert stat.nativeCells>0
        doAssert stat.nativeCells+stat.scalarCells==m*n
      for i in 0..<x.numel:
        when F is float64: identical(x.basePtr[i],y.basePtr[i])
        else: identical32(x.basePtr[i],y.basePtr[i])
  finally:
    shutdown(scalar); shutdown(native)
strictInnerAndPartial(float32)
strictInnerAndPartial(float64)
echo "PASS strict tile inner-axis partition and partial register tiles"

# One row with offsets, a negative lhs feature stride, a group boundary,
# exceptional lanes in distant tasks (including mask bit 63), a full single
# vector and a scalar tail. Compare the actual result, not a checksum.
import nimml/parallel/pool
import nimml/backend/precision/ordered_contract

proc qualifyGemv[F:SomeFloat](_:typedesc[F]) =
  const k=257
  const n=575
  let buf=emptyOf[F]([1,2*k+1])
  let x=unsafeTensorOf(buf.unsafeStorage,[1,k],[2*k+1,-2],2*k)
  let storage=emptyOf[F]([k,n+1])
  let w=unsafeSlice(storage,1,1,n+1)
  let trans=emptyOf[F]([n,k])
  let peak=when F is float32: F(3.0e38) else: F(1.0e308)
  let eps=F(pow(2.0,(when F is float32: -13.0 else: -27.0)))
  for p in 0..<k:
    buf.basePtr[2*k-2*p]=case p
      of 0: F(1)+eps
      of 1: F(-1)
      of 2..4: F(1)
      else: F((p*17) mod 53-26)/F(23)
    for j in 0..<n:
      var v=F((p*41+j*13) mod 97-48)/F(19)
      if j==0:v=if p==0: F(1)-eps elif p==1: F(1) else: F(0)
      if j==2:v=if p in 2..3: peak elif p==4: -peak else: F(0)
      if j==63 and p==k-1:v=F(Inf)
      if j==511 and p==5:v=F(NaN)
      if j==n-1 and p==k-1:v=F(-Inf)
      w.basePtr[p*(n+1)+j]=v
      trans.basePtr[j*k+p]=v
  let reverseW=unsafeTensorOf(storage.unsafeStorage,[k,n],[n+1,-1],n)
  let reverseK=unsafeTensorOf(storage.unsafeStorage,[k,n],[-(n+1),1],(k-1)*(n+1)+1)
  let refCtx=newExecutionContext(threads=1,backend=backendScalar)
  var checked=0
  template same(a,b:untyped) =
    when F is float32: identical32(a,b)
    else: identical(a,b)
  for weights in [w,trans.transpose,reverseW,reverseK]:
    let contiguous=weights.strides[1]==1
    for mode in 0..2:
      let add=mode==1
      let accurate=mode==2
      let initial=emptyOf[F]([1,n])
      for j in 0..<n:initial.basePtr[j]=F(j mod 13-6)/F(11)
      var reference=initial.to(F)
      withContext(refCtx):
        if accurate: reference=matmulProductAccurate(x,weights)
        else: matmulIntoAs(reference,x,weights,F,F,add)
      if weights.strides==w.strides and not add:
        same(reference.basePtr[0],(if accurate: -eps*eps else: F(0)))
        same(reference.basePtr[2],peak) # finite sum after overflow replay
      for be in [backendAuto,backendAvx2,backendAvx512,backendNeon]:
        if be!=backendAuto and resolveBackend(be)==isaScalar:continue
        let ctx=newExecutionContext(threads=4,backend=be)
        withContext(ctx):
          for policy in TypedGemvPolicy:
            let guarded=emptyOf[F]([1,n+2])
            guarded.basePtr[0]=F(-17);guarded.basePtr[n+1]=F(29)
            var y=unsafeTensorOf(guarded.unsafeStorage,[1,n],[n,1],1)
            for j in 0..<n:y.basePtr[j]=initial.basePtr[j]
            resetTensorAllocationCount()
            if accurate: y=matmulProductAccurate(x,weights,gemv=policy)
            else: matmulIntoAs(y,x,weights,F,F,add,gemv=policy)
            let stats=lastTypedContractionStats()
            doAssert tensorAllocationCount()==ord(accurate)
            doAssert guarded.basePtr[0]==F(-17) and guarded.basePtr[n+1]==F(29)
            doAssert stats.nativeCells+stats.scalarCells==n
            let dispatch=strictTileDispatch(F is float64,accurate,ctx.isa)
            if dispatch.kernel!=nil:
              let lanes=strictTileDispatch(F is float64,accurate,stats.isa).lanes
              let width=lanes*strictGemvDispatch(F is float64,accurate,stats.isa).vectors
              let blocked=contiguous and policy in {tgvBlocked,tgvAdaptive}
              doAssert stats.blockedCells==(if blocked:n-n mod width else:0)
              doAssert stats.nativeCells>0 and stats.replayedCells>=2
              doAssert stats.scalarCells==n mod lanes+stats.replayedCells
              doAssert stats.tileTasks in 1..4
              doAssert stats.tileTasks==1 # below two minimum grains
            else:
              doAssert stats.nativeCells==0 and stats.blockedCells==0
            for j in 0..<n:same(reference.basePtr[j],y.basePtr[j])
            inc checked
        ctx.shutdown()
  refCtx.shutdown()
  # Output alias validation still precedes every fast path.
  rejectTensor:matmulIntoAs(unsafeTensorOf(storage.unsafeStorage,[1,n],[n,1],1),x,w,F,F,gemv=tgvAdaptive)
  echo "PASS GEMV bits, tails, add, scaled replay, strides ",dtypeName(dtypeOf(F))," cases=",checked

proc gemvBudget[F:SomeFloat](_:typedesc[F]) =
  let ctx=newExecutionContext(threads=4)
  withContext(ctx):
    let a=onesOf[F]([1,512])
    let b=onesOf[F]([512,512])
    for budget in [1,2,4]:
      withThreadBudget(budget):
        let y=matmulAs(a,b,F,F,F,gemv=tgvAdaptive)
        let st=lastTypedContractionStats()
        if st.nativeCells>0:
          doAssert st.tileTasks in 1..min(budget,2) and st.blockedCells==512
        for j in 0..<512:doAssert y.basePtr[j]==F(512)
    # A worker's nested contraction must remain serial even on a large tile.
    parallelForChunks(2,proc(lo,hi:int) {.gcsafe.} =
      for task in lo..<hi:
        let y=matmulProductAccurate(a,b,gemv=tgvAdaptive)
        doAssert lastTypedContractionStats().tileTasks<=1
        doAssert y.basePtr[task]==F(512))
    for (m,k,n) in [(1,127,129),(1,128,128),(2,512,256),(1,0,256),(1,256,0)]:
      let x=onesOf[F]([m,k]);let weights=onesOf[F]([k,n])
      let y=matmulAs(x,weights,F,F,F,gemv=tgvAdaptive)
      let st=lastTypedContractionStats()
      if m!=1 or k*n<8192:doAssert st.blockedCells==0
      doAssert st.tileTasks<=1
      for i in 0..<y.numel:doAssert y.basePtr[i]==F(k)
  ctx.shutdown()
  echo "PASS GEMV budget, nested submission, admission controls ",dtypeName(dtypeOf(F))

qualifyGemv(float32)
qualifyGemv(float64)
gemvBudget(float32)
gemvBudget(float64)

proc checkOrderedLanes[F:SomeFloat](_:typedesc[F]) =
  # Direct kernel calls expose failed stores that a scalar replay could hide.
  # Both orders of cancellation, signed zeros and the smallest subnormal
  # must survive the magnitude selection, even with neighbouring bad lanes.
  let tiny=when F is float32:cast[float32](1'u32) else:cast[float64](1'u64)
  let huge=when F is float32:F(3e38) else:F(1e308)
  let x=[F(1),F(1),F(1)]
  for be in [backendAvx512,backendAvx2,backendNeon]:
    let isa=resolveBackend(be)
    for accurate in [false,true]:
      let gemv=strictGemvDispatch(F is float64,accurate,isa)
      if gemv.kernel==nil:continue
      let width=gemv.vectors*strictTileDispatch(F is float64,accurate,isa).lanes
      doAssert width in 8..64
      for shift in -1..<8:
        var w:array[3*65,F]
        var y:array[66,F]
        for i in 0..y.high:y[i]=F(-17)
        var expected:uint64
        for j in 0..<width:
          let s=if j mod 2==0:F(1) else:F(-1)
          let kind=if shift<0:j mod 5 else:(shift+j) mod 8
          let terms=case kind
            of 0:[s,-s,tiny]
            of 1:[tiny,s,-s]
            of 2:[s,-tiny,-s]
            of 3:[-tiny,s,-s]
            of 4:[F(-0.0),F(0),F(-0.0)]
            of 5:[s,F(NaN),-s]
            of 6:[s,-s,s*F(Inf)]
            else:[huge,huge,F(0)] # includes overflow after FP64 -> FP32
          for p in 0..2:w[65*p+j]=terms[p]
          if kind<5:expected=expected or (1'u64 shl j)
        let mask=gemv.kernel(addr y[1],unsafeAddr x[0],addr w[0],3,1,65,0)
        doAssert mask==expected and y[0]==F(-17) and y[width+1]==F(-17)
        for j in 0..<width:
          let kind=if shift<0:j mod 5 else:(shift+j) mod 8
          let value=case kind
            of 0,1:tiny
            of 2,3: -tiny
            of 4:F(0)
            else:F(-17)
          when F is float32:identical32(y[1+j],value)
          else:identical(y[1+j],value)
      echo "PASS compensation, signed ties, subnormals and failed stores ",F," ",isa," accurate=",accurate

checkOrderedLanes(float32)
checkOrderedLanes(float64)

proc smallGemvParity[F:SomeFloat](_:typedesc[F]) =
  let scalar=newExecutionContext(threads=1,backend=backendScalar)
  let huge=when F is float32:F(3e38) else:F(1e308)
  let eps=F(pow(2.0,(when F is float32: -13.0 else: -27.0)))
  for be in [backendAuto,backendAvx2,backendAvx512,backendNeon]:
    if be!=backendAuto and resolveBackend(be)==isaScalar:continue
    let ctx=newExecutionContext(threads=8,backend=be)
    for (k,n) in [(7,64),(8,7),(8,8),(9,9),(16,15),(31,17),(63,31),(64,32),
                  (112,56),(120,60),(136,68),(47,48),(47,49),(47,54),(47,55),
                  (127,64),(128,63),(128,64),(128,65),(129,64),(64,128),(89,93),
                  (63,129),(15,131),(15,257),(8,2047)]:
      let xb=emptyOf[F]([k+1])
      let x=unsafeTensorOf(xb.unsafeStorage,[1,k],[k,1],1)
      let wb=emptyOf[F]([k*n+1])
      let w=unsafeTensorOf(wb.unsafeStorage,[k,n],[n,1],1)
      for p in 0..<k:
        x.basePtr[p]=case p
          of 0:F(1)+eps
          of 1:F(-1)
          of 2..4:F(1)
          else:F(p mod 13-6)/F(7)
        for j in 0..<n:
          w.basePtr[p*n+j]=case j
            of 0:(if p==0:F(1)-eps elif p==1:F(1) else:F(0))
            of 2:(if p in 2..3:huge elif p==4: -huge else:F(0))
            else:F((p*43+j*13) mod 73-36)/F(11)
      for special in [false,true]:
        if special:
          w.basePtr[(k-1)*n+1]=F(NaN)
          w.basePtr[(k-1)*n+n-1]=F(Inf)
          # A finite FP64 sum can overflow during the final FP32 cast.
          w.basePtr[2*n+3]=huge
          w.basePtr[3*n+3]=huge
        for accurate in [false,true]:
          var reference:TensorOf[F]
          withContext(scalar):
            reference=if accurate:matmulProductAccurate(x,w) else:matmulAs(x,w,F,F,F)
          withContext(ctx):
            for policy in [tgvLegacy,tgvBlocked,tgvParallel,tgvAdaptive]:
              resetTensorAllocationCount()
              let y=if accurate:matmulProductAccurate(x,w,policy)
                    else:matmulAs(x,w,F,F,F,policy)
              let st=lastTypedContractionStats()
              doAssert tensorAllocationCount()==1 and st.nativeCells+st.scalarCells==n
              doAssert st.tileTasks<=1 and st.scheduling.phase==otpBypass
              let dense=accurate and k>=8 and n>=8
              let admitted=policy in {tgvBlocked,tgvAdaptive} and
                (dense or (k*n>=8192 and n>=32)) and
                strictTileDispatch(F is float64,accurate,ctx.isa).kernel!=nil
              doAssert (st.kv64Cells==64)==(admitted and accurate and k==128 and n==64)
              if admitted and dense and (k!=128 or n!=64):
                doAssert st.smallCells==n and st.blockedCells==n
                doAssert st.scalarCells==st.replayedCells
                if special:doAssert st.replayedCells>=3
              else:doAssert st.smallCells==0
              if admitted:
                doAssert st.nativeCells>0 and st.tileTasks==1
                if k==128 and n==64:
                  doAssert st.blockedCells==64
                  if special:doAssert st.replayedCells>=3
              else:doAssert st.blockedCells==0
              for j in 0..<n:
                when F is float32:identical32(reference.basePtr[j],y.basePtr[j])
                else:identical(reference.basePtr[j],y.basePtr[j])
    ctx.shutdown()
  scalar.shutdown()
  echo "PASS small GEMV admission, dense KV64, offsets, narrowing, bit 63 ",dtypeName(dtypeOf(F))

proc adaptiveTasks[F:SomeFloat](_:typedesc[F]) =
  for be in [backendAuto,backendAvx2,backendAvx512,backendNeon]:
    if be!=backendAuto and resolveBackend(be)==isaScalar:continue
    let ctx=newExecutionContext(threads=8,backend=be)
    withContext(ctx):
      let x=onesOf[F]([1,512])
      # Automatic and forced backends resolving to the same ISA share
      # schedules. Give each trial a distinct (odd) output width.
      for width in [255,256,257,513,769]:
        let n=if width<=257:width else:width+2*ord(be)
        let w=onesOf[F]([512,n])
        let parallel=n>257 and strictTileDispatch(F is float64,true,ctx.isa).kernel!=nil
        for budget in [1,2,3,8]:
          withThreadBudget(budget):
            var settled=0
            var seen:set[1..8]
            for i in 0..(if parallel and budget>1:40 else:0):
              let y=matmulProductAccurate(x,w,tgvAdaptive)
              let st=lastTypedContractionStats()
              doAssert st.tileTasks<=budget
              if not parallel or budget==1:doAssert st.tileTasks<=1
              if st.tuning.phase in {otpWarmup,otpSample}:
                doAssert st.scheduling.phase==otpBypass
              if st.scheduling.phase in {otpWarmup,otpSample}:
                doAssert settled==0
                seen.incl(st.tileTasks)
              if st.scheduling.phase==otpSettled:
                doAssert st.tileTasks==st.scheduling.chosen
                let cap=st.scheduling.limit
                doAssert st.scheduling.completed==7*(if cap==2:2 elif cap<=4:3 else:4)
                if settled!=0:doAssert settled==st.tileTasks
                settled=st.tileTasks
              for j in 0..<n:doAssert y.basePtr[j]==F(512)
            if parallel and budget>1:
              doAssert settled>0 and 1 in seen and 2 in seen, $be & " n=" & $n & " budget=" & $budget & " " & $seen
              if budget==3 and width==769:doAssert 3 in seen
      # Two rejected samples abandon only this layout; they cannot teach
      # the selector to prefer time spent replaying a nonfinite result.
      if be!=backendAuto and strictTileDispatch(F is float64,true,ctx.isa).kernel!=nil:
        let bad=onesOf[F]([512,535])
        bad.basePtr[0]=F(Inf)
        for i in 0..2:
          let y=matmulProductAccurate(x,bad,tgvAdaptive)
          let st=lastTypedContractionStats()
          doAssert y.basePtr[0]==F(Inf) and st.replayedCells==1
          doAssert st.scheduling.completed==0
          if i==2:doAssert st.scheduling.phase==otpAbandoned
    ctx.shutdown()
  echo "PASS GEMV solo guards, ISA isolation, scoped budgets, bounded tuning ",dtypeName(dtypeOf(F))

smallGemvParity(float32)
smallGemvParity(float64)
adaptiveTasks(float32)
adaptiveTasks(float64)


block stableDecodeIsaVote:
  let base=[100'i64,100,100]
  for i in 0..2:
    var burst=[80'i64,80,80]
    burst[i]=101
    doAssert preferNarrowIsa(burst,base,false)
    doAssert not preferNarrowIsa(burst,base,true)
    burst[i]=0
    doAssert not preferNarrowIsa(burst,base,true)
  doAssert preferNarrowIsa([81'i64,90,95],base,true)
  doAssert not preferNarrowIsa([100'i64,100,100],[105'i64,105,105],true)
  doAssert not preferNarrowIsa([95'i64,95,101],[98'i64,110,110],true)
  echo "PASS decode ISA consensus, paired gains, strict boundary and invalid samples"

block stableTaskVote:
  const base=[100'i64,100,100,100,100,100]
  doAssert sustainedTaskGain([80'i64,80,900,80,80,80],base)
  doAssert sustainedTaskGain([93'i64,93,93,93,93,93],base,true)
  for i in 0..5:
    var challenger=[80'i64,80,80,80,80,80]
    challenger[i]=94
    doAssert sustainedTaskGain(challenger,base)
    doAssert not sustainedTaskGain(challenger,base,true)
    challenger[i]=0
    doAssert not sustainedTaskGain(challenger,base,true)
  doAssert not sustainedTaskGain([100'i64,100,100,100,100,100],
                                [107'i64,107,107,107,107,107],true)
  doAssert not sustainedTaskGain([80'i64,80,80,99,99,99],base)
  doAssert not sustainedTaskGain([80'i64,80,99,80,80,99],base)
  doAssert not sustainedTaskGain([94'i64,94,94,94,94,94],base)
  doAssert not sustainedTaskGain([0'i64,80,80,80,80,80],base)
  # A single sample can pass in five pairs while the window median
  # fails (the high baseline sample is on a different call).
  doAssert not sustainedTaskGain([120'i64,110,70,70,70,70],
    [100'i64,200,100,100,100,100])
  echo "PASS GEMV vote rejects bursts, ties, invalid durations and conflicting windows"

block phaseIsolation:
  let be=if resolveBackend(backendAvx2)!=isaScalar:backendAvx2 else:backendNeon
  if strictTileDispatch(true,true,resolveBackend(be)).kernel!=nil:
    let ctx=newExecutionContext(threads=2,backend=be)
    withContext(ctx):
      let a=onesOf[float64]([1,513])
      let w=onesOf[float64]([513,533])
      template step(expected:int) =
        doAssert matmulProductAccurate(a,w,tgvAdaptive).basePtr[0]==513.0
        doAssert lastTypedContractionStats().scheduling.completed==expected
      step(1)
      try:
        withGemvDecode(true):
          step(1)
          withGemvDecode(false):step(2)
          step(2)
          step(3)
          raise newException(ValueError,"test rollback")
      except ValueError:discard
      step(3)
      let kv=onesOf[float64]([512,256])
      let x=onesOf[float64]([1,512])
      template project():untyped =
        doAssert matmulAs(x,kv,float64,float64,float64,tgvAdaptive).basePtr[255]==512.0
      project()
      doAssert lastTypedContractionStats().tileTasks==1
      withGemvDecode(true):
        withThreadBudget(1):
          project()
          doAssert lastTypedContractionStats().scheduling.phase==otpBypass
        var tasks:set[1..2]
        for i in 0..15:
          project()
          let st=lastTypedContractionStats()
          if i<14:tasks.incl(st.tileTasks)
          else:doAssert st.scheduling.phase==otpSettled and st.scheduling.completed==14
        doAssert tasks=={1,2}
      project()
      doAssert lastTypedContractionStats().scheduling.phase==otpBypass
    ctx.shutdown()
    echo "PASS GEMV decode and isolated caches, nested scopes and rollback"

proc checkDecodePrior[F:SomeFloat](be:BackendKind; width,budget:int;
    accurate:bool; expected:int; _:typedesc[F]; depth=512) =
  # Fixed backends let us inspect the task trial independently of ISA voting.
  let ctx=newExecutionContext(threads=budget,backend=be)
  let x=onesOf[F]([1,depth])
  let w=onesOf[F]([depth,width])
  withContext(ctx):
    withGemvDecode(true):
      for i in 0..15:
        let y=if accurate:matmulProductAccurate(x,w,tgvAdaptive)
              else:matmulAs(x,w,F,F,F,tgvAdaptive)
        let st=lastTypedContractionStats()
        for j in 0..<width:doAssert y.basePtr[j]==F(depth)
        if expected==0 or strictTileDispatch(F is float64,accurate,ctx.isa).kernel==nil:
          doAssert st.scheduling.phase==otpBypass and st.scheduling.initial==0
          doAssert st.tileTasks<=1
        else:
          doAssert st.scheduling.initial==expected and st.scheduling.limit==2
          let unanimous=ctx.isa==isaAvx512Fma and F is float32 and budget==2 and
            ((depth,width)==(512,512) or (not accurate and
              (depth,width) in [(768,512),(512,768)]))
          doAssert st.scheduling.unanimous==unanimous
          doAssert st.tileTasks in 1..2
          if i>=14:doAssert st.scheduling.phase==otpSettled
  ctx.shutdown()

block nativeDecodePrior:
  for be in [backendAvx512,backendAvx2,backendNeon]:
    let isa=resolveBackend(be)
    if isa==isaScalar:continue
    checkDecodePrior(be,512,2,false,(if isa==isaAvx512Fma:1 else:2),float32)
    checkDecodePrior(be,512,2,true,2,float32)
    checkDecodePrior(be,512,2,false,2,float64)
    checkDecodePrior(be,512,4,false,2,float32)
    checkDecodePrior(be,513,2,false,2,float32)
    checkDecodePrior(be,256,2,false,0,float32)
  checkDecodePrior(backendScalar,512,2,false,0,float32)
  echo "PASS native decode prior, Q/output only, ISA and ceiling controls"

block preciseKvPrior:
  for be in [backendAvx512,backendAvx2,backendNeon]:
    let isa=resolveBackend(be)
    if isa==isaScalar:continue
    checkDecodePrior(be,256,2,true,(if isa==isaAvx512Fma:1 else:2),float32)
    checkDecodePrior(be,256,2,true,2,float64)
    checkDecodePrior(be,256,2,false,2,float64)
    checkDecodePrior(be,256,4,true,0,float32)
    checkDecodePrior(be,257,2,true,2,float32)
  checkDecodePrior(backendScalar,256,2,true,0,float32)
  echo "PASS precise K/V decode prior, FP64 and adjacent shapes"

block feedForwardDecodePrior:
  for be in [backendAvx512,backendAvx2,backendNeon]:
    let isa=resolveBackend(be)
    if isa==isaScalar:continue
    for (k,n) in [(512,768),(768,512)]:
      checkDecodePrior(be,n,2,false,(if isa==isaAvx512Fma:1 else:2),float32,k)
      checkDecodePrior(be,n,2,true,2,float32,k)
      checkDecodePrior(be,n,2,false,2,float64,k)
      checkDecodePrior(be,n+1,2,false,2,float32,k)
      checkDecodePrior(be,n,1,false,0,float32,k)
  echo "PASS FFN decode incumbents, both directions, neighbouring widths and product modes"
