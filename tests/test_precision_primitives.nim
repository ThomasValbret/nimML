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
