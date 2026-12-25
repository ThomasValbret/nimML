## Short CPU baseline. Measures real current kernels (no emulated FP64).
## First call and warm calls are separate; generation/conversion, validation,
## context creation and compilation are outside timed regions. 1 thread.
import std/[times, monotimes]
import nimml/core/[alloc, dtype, tensor]
import nimml/backend/dispatch
import nimml/runtime/execution_context
import nimml/ops/[precision_ops, mixed_matmul]

func sampleValue(index, salt: int): float32 =
  float32((index*3 + salt) mod 13 - 6) / 8'f32

proc initializedMatrix[T](rows, cols, salt: int): TensorOf[T] =
  result = emptyOf[T]([rows, cols])
  for i in 0..<result.numel:
    let v = sampleValue(i,salt)
    when T is Float16: result.basePtr[i] = toFloat16(v)
    elif T is BFloat16: result.basePtr[i] = toBFloat16(v)
    else: result.basePtr[i] = T(v)

proc benchmark[A,B](backend: BackendKind; m,k,n: int; compensated = false) =
  let policy = newPrecisionPolicy(precisionSpec(dtypeOf(A),dtypeOf(B),
    dtFloat32,dtFloat32,dtFloat32,separateProduct=compensated))
  let plan = resolvePrecision(policy,precisionMatmul,dtypeOf(A),dtypeOf(B))
  let ctx = newExecutionContext(threads=1,backend=backend,
    deterministic=true,memoryLimit=64*1024*1024)
  try:
    withContext(ctx):
      let a = initializedMatrix[A](m,k,1)
      let b = initializedMatrix[B](k,n,2)
      let live = memoryUsed(ctx)
      doAssert live == precisionStorageTotal([
        precisionStorageBytes(dtypeOf(A),m*k),
        precisionStorageBytes(dtypeOf(B),k*n)])
      var worst = 0.0
      for repeat in 0..7:
        let start = getMonoTime()
        let cpuStart = cpuTime()
        let c = matmulPrecision(a,b,policy)
        let cpuElapsed = cpuTime() - cpuStart
        let elapsed = (getMonoTime()-start).inNanoseconds
        # Exact dyadic inputs: independent binary64 scalar reference, no BLAS.
        # Full reference check outside the timed interval on first call.
        if repeat == 0:
          for i in 0..<m:
            for j in 0..<n:
              var reference = 0.0
              for p in 0..<k:
                reference += float64(sampleValue(i*k+p,1)) *
                             float64(sampleValue(p*n+j,2))
              worst = max(worst,abs(float64(c.basePtr[i*n+j])-reference))
          doAssert worst == 0.0
        # Samples 1 and 2 are warm-up; raw cold and warm are kept distinct.
        let stage = if repeat == 0: "first" elif repeat <= 2: "warmup" else: "warm"
        let effective = if plan.route == precisionTypedCpu: cpuIsaName(lastTypedContractionStats().isa)
                        elif plan.route in {precisionCompactScalar,precisionCompactCpu}: cpuIsaName(lastReducedContractionStats().isa)
                        else: cpuIsaName(activeIsa())
        let cells = if plan.route == precisionTypedCpu: lastTypedContractionStats().nativeCells
                    elif plan.route in {precisionCompactScalar,precisionCompactCpu}: lastReducedContractionStats().nativeCells
                    else: -1
        echo dtypeName(dtypeOf(A)),",",dtypeName(dtypeOf(B)),",",plan.route,",",
          backend,",",effective,",",m,",",k,",",n,",1,",stage,",",repeat,",",
          elapsed,",",cpuElapsed*1e9,",",live,",",memoryPeakUsed(ctx),",",worst,",",
          c.basePtr[0],",",compensated,",",cells
    doAssert memoryUsed(ctx) == 0
  finally: shutdown(ctx)

let f = detectCpuPrecisionFeatures()
stderr.writeLine("Nim ",NimVersion," ISA=",cpuIsaName(f.detectedIsa),
  " f16c=",f.f16cConversion," avx512fp16=",f.avx512Fp16,
  " avx512bf16=",f.avx512Bf16," armfp16=",f.neonFp16,
  " armbf16=",f.neonBf16," sve=",f.sve,
  " L1d=",f.cache.l1Data," L2=",f.cache.l2," L3=",f.cache.l3)
echo "lhs,rhs,route,backend,dispatch_isa,m,k,n,threads,stage,repeat,wall_ns,cpu_ns,input_reserved_bytes,context_peak_reserved_bytes,max_abs_first,first_output,compensated,native_cells"
for (m,k,n) in [(1,257,129),(33,65,97),(128,256,128)]:
  for backend in [backendScalar,backendAuto,backendAvx2,backendAvx512,backendNeon]:
    benchmark[float32,float32](backend,m,k,n)
    for compensated in [false,true]:
      benchmark[Float16,Float16](backend,m,k,n,compensated)
      benchmark[BFloat16,BFloat16](backend,m,k,n,compensated)
      if compensated: benchmark[float32,float32](backend,m,k,n,true)
