## Contracts, actual existing forward routes, and allocator reservation parity.
import std/[options, atomics]
import nimml/core/[alloc, dtype, tensor]
import nimml/backend/dispatch
import nimml/runtime/execution_context
import nimml/ops/[precision_ops, gemm, reduce, mixed_matmul]

template rejects(body: untyped) =
  block:
    var caught = false
    try: body
    except PrecisionError: caught = true
    doAssert caught

let fp32 = uniformPrecision(dtFloat32)
let fp64 = uniformPrecision(dtFloat64)
let mixed = precisionSpec(dtFloat16, dtBFloat16, dtFloat32, dtFloat32, dtFloat32)
let acc64 = precisionSpec(dtFloat32, dtFloat32, dtFloat32, dtFloat32, dtFloat64)
let wideProduct = precisionSpec(dtFloat32, dtFloat32, dtFloat32, dtFloat64, dtFloat64)
let legacy = newPrecisionPolicy()
doAssert acc64 != wideProduct
doAssert inputType(acc64) == dtFloat32 and accumulationType(acc64) == dtFloat64
doAssert arithmeticType(wideProduct) == dtFloat64
doAssert resolvePrecision(legacy, precisionMatmul, dtFloat32, dtFloat32).route ==
  precisionLegacyDispatch
doAssert precisionCapability(precisionMatmul, mixed) == precisionCompactScalar
for op in PrecisionOperation:
  if op in {precisionMatmul,precisionMatvec}:
    doAssert precisionCapability(op, fp64) == precisionTypedCpu
  elif op in {precisionSum,precisionDot,precisionMoments,precisionLogSumExp}:
    doAssert precisionCapability(op, fp64) == precisionTypedScalar
  else:
    doAssert precisionCapability(op, fp64) == precisionUnavailable
  doAssert precisionCapability(op, fp32, precisionBackward) == precisionUnavailable
doAssert precisionCapability(precisionSum, acc64) == precisionTypedScalar
doAssert precisionCapability(precisionDot, wideProduct) == precisionTypedScalar
doAssert precisionCapability(precisionMatmul,
  precisionSpec(dtFloat32,dtFloat32,dtFloat32,dtFloat32,dtFloat32,
                separateProduct=true)) == precisionTypedScalar
rejects: discard uniformPrecision(dtBool)
rejects: discard uniformPrecision(dtInt64)
rejects: discard newPrecisionPolicy(allowed={dtFloat32, dtInt32})
rejects: discard newPrecisionPolicy(allowed={dtFloat64})
rejects: discard newPrecisionPolicy(default(PrecisionSpec))
rejects: discard resolvePrecision(default(PrecisionPolicy), precisionDot, dtFloat32, dtFloat32)

let perOp = withPrecisionOverride(legacy, precisionMatmul, mixed)
let plan = resolvePrecision(perOp, precisionMatmul, dtFloat16, dtBFloat16,
                            layerSpec=some(fp64))
doAssert plan.source == precisionOperationOverride and plan.spec == mixed
let layerPlan = resolvePrecision(legacy, precisionMatmul, dtFloat16, dtBFloat16,
                                 layerSpec=some(mixed))
doAssert layerPlan.source == precisionLayerOverride and layerPlan.route == precisionCompactScalar
doAssert resolvePrecision(legacy, precisionMatmul, dtFloat32, dtFloat32).source == precisionDefault
rejects: discard resolvePrecision(perOp, precisionMatmul, dtFloat32, dtFloat32)
rejects: discard resolvePrecision(legacy, precisionMatmul, dtFloat64, dtFloat64)
doAssert resolvePrecision(newPrecisionPolicy(fp64), precisionMatmul, dtFloat64, dtFloat64).route == precisionTypedCpu
rejects: discard resolvePrecision(legacy, precisionDot,dtFloat32,dtFloat32,
                                  phase=precisionBackward)
rejects: discard resolvePrecision(newPrecisionPolicy(allowed={dtFloat32}),precisionMatmul,
                                  dtFloat16,dtBFloat16,layerSpec=some(mixed))
rejects: discard withPrecisionOverride(newPrecisionPolicy(allowed={dtFloat32}),precisionMatmul,mixed)

template checkReservation(T: typedesc; count: int; align: int) =
  block:
    let owner = MemoryAccount()
    setThreadMemoryAccount(owner, 1000000)
    try:
      block:
        let b = newStorage[T](count, align)
        doAssert b.len == count
        doAssert owner.used.load() == precisionStorageBytes(dtypeOf(T), count, align)
        if count > 0:
          doAssert cast[uint](b.data) mod uint(align) == 0
      doAssert owner.used.load() == 0
    finally:
      clearThreadMemoryAccount()

checkReservation(float32, 13, 64)
checkReservation(float64, 13, 128)
checkReservation(Float16, 13, 32)
checkReservation(BFloat16, 13, 64)
checkReservation(float64, 0, 64)
checkReservation(bool, 11, 64)
doAssert precisionStorageBytes(dtFloat64, 0) == 0
doAssert precisionStorageTotal([5, 6], 11) == 11
rejects: discard precisionStorageBytes(dtFloat64, high(int))
rejects: discard precisionStorageBytes(dtFloat32, -1)
rejects: discard precisionStorageBytes(dtFloat32, 1, 3)
rejects: discard precisionStorageTotal([high(int), 1])
rejects: discard precisionStorageTotal([-1])
rejects: discard precisionStorageTotal([1], -1)
rejects: discard precisionStorageTotal([5, 6], 10)

proc checkForward(backend: BackendKind) =
  let ctx = newExecutionContext(threads=1, backend=backend, memoryLimit=1000000)
  try:
    withContext(ctx):
      let a = empty([3,5])
      let b = empty([5,7])
      for i in 0..<a.numel: a.basePtr[i] = float32(i mod 7 - 3) / 4'f32
      for i in 0..<b.numel: b.basePtr[i] = float32(i mod 9 - 4) / 8'f32
      let y = matmulPrecision(a,b,legacy)
      let refY = zeros([3,7])
      matmul(refY,a,b)
      doAssert y.shape == refY.shape
      for i in 0..<y.numel: doAssert y.basePtr[i] == refY.basePtr[i]
      doAssert sumPrecision(a,legacy) == sum(a)
      doAssert dotPrecision(a,a,legacy) == dot(a,a)
      let ah = a.to(Float16)
      let bb = b.to(BFloat16)
      let mixedY = matmulPrecision(ah,bb,perOp)
      let refMixed = matmulReduced(ah,bb)
      for i in 0..<mixedY.numel:
        doAssert mixedY.basePtr[i] == refMixed.basePtr[i]
        doAssert abs(mixedY.basePtr[i]-refY.basePtr[i]) <= 1e-6'f32
      # Real strided compact kernel, tail and zero shapes.
      let hT = ah.transpose
      let bT = bb.transpose
      let reversed = precisionSpec(dtBFloat16,dtFloat16,dtFloat32,dtFloat32,dtFloat32)
      let transposed = matmulPrecision(bT,hT,newPrecisionPolicy(reversed))
      for i in 0..<7:
        for j in 0..<3:
          doAssert transposed[i,j] == mixedY[j,i]
      let zeroK = matmulPrecision(zeros([2,0]),zeros([0,3]),legacy)
      doAssert zeroK.shape == @[2,3]
      for i in 0..<zeroK.numel: doAssert zeroK.basePtr[i] == 0'f32
      # Qualify every supported stored-operand combination without casting
      # inside the dispatcher or allocating full decoded copies.
      template checkPair(x,y: untyped) =
        block:
          let requested = precisionSpec(dtypeOf(typeof(x.basePtr[0])),
            dtypeOf(typeof(y.basePtr[0])),dtFloat32,dtFloat32,dtFloat32)
          let actual = matmulPrecision(x,y,newPrecisionPolicy(requested))
          for i in 0..<actual.numel: doAssert actual.basePtr[i] == refY.basePtr[i]
      checkPair(ah,b); checkPair(a,bb)
      checkPair(a.to(BFloat16),b); checkPair(a,b.to(Float16))
      checkPair(ah,b.to(Float16)); checkPair(a.to(BFloat16),bb)
      checkPair(a.to(BFloat16),b.to(Float16))
      let z = matmulPrecision(zerosOf[Float16]([0,5]),bb,perOp)
      doAssert z.shape == @[0,7] and z.numel == 0
      rejects: discard matmulPrecision(a,b,perOp)
      rejects: discard matmulPrecision(a.to(float64),b.to(float64),newPrecisionPolicy(fp64))
      rejects: discard matmulPrecision(a,a,legacy)
      rejects: discard dotPrecision(a,b,legacy)
      a.requiresGrad = true
      rejects: discard matmulPrecision(a,b,legacy)
      rejects: discard sumPrecision(a,legacy)
      rejects: discard dotPrecision(a,a,legacy)
    doAssert memoryUsed(ctx) == 0
  finally: shutdown(ctx)

checkForward(backendScalar)
checkForward(backendAuto)
let features = detectCpuPrecisionFeatures()
doAssert features.detectedIsa == detectCpuIsa()
doAssert features.avx512Fp16 == hardwareAvx512Fp16()
doAssert features.avx512Bf16 == hardwareAvx512Bf16()
if features.avx512Fp16 or features.avx512Bf16:
  doAssert hardwareAvx512Fma()
when defined(amd64) or defined(i386):
  doAssert not features.neonFp16 and not features.neonBf16 and not features.neonDotProd
when defined(arm64) or defined(aarch64):
  doAssert not features.f16cConversion and not features.avx512Fp16 and not features.avx512Bf16
echo "PASS precision contracts, raw forward and storage reservation"
echo "cpu=",cpuIsaName(features.detectedIsa)," f16c=",features.f16cConversion,
  " avx512fp16=",features.avx512Fp16," avx512bf16=",features.avx512Bf16,
  " armfp16=",features.neonFp16," armbf16=",features.neonBf16,
  " dotprod=",features.neonDotProd," sve=",features.sve
