## Runtime baseline only. Inputs are exact dyadics, reference products
## accumulated as integers. No timings are used as correctness thresholds.
import std/[times,monotimes]
import nimml/core/[tensor,dtype]
import nimml/ops/precision_ops
import nimml/runtime/execution_context
import nimml/backend/cpu_features

func av(i,p:int): int = (i*37+p*13+3) mod 31-15
func bv(p,j:int): int = (p*17+j*7+5) mod 29-14

proc benchmark[T,C,F,R](m,k,n:int; transposed,legacy,into:bool; backend:BackendKind;
    compute:typedesc[C]; acc:typedesc[F]; output:typedesc[R]) =
  let ctx = newExecutionContext(threads=1,backend=backend,deterministic=true,memoryLimit=64*1024*1024)
  try:
    withContext(ctx):
      let aStorage = emptyOf[T](if transposed: [k,m] else: [m,k])
      let bStorage = emptyOf[T](if transposed: [n,k] else: [k,n])
      for i in 0..<m:
        for p in 0..<k:
          aStorage.basePtr[(if transposed: p*m+i else: i*k+p)] = T(av(i,p))/T(8)
      for p in 0..<k:
        for j in 0..<n:
          bStorage.basePtr[(if transposed: j*k+p else: p*n+j)] = T(bv(p,j))/T(8)
      let a = if transposed: aStorage.transpose else: aStorage
      let b = if transposed: bStorage.transpose else: bStorage
      let spec = precisionSpec(dtypeOf(T),dtypeOf(T),dtypeOf(R),dtypeOf(C),dtypeOf(F),
                               separateProduct=not legacy)
      let policy = newPrecisionPolicy(spec)
      let inputBytes = memoryUsed(ctx)
      let dst = if into: emptyOf[R]([m,n]) else: nil
      for rep in 0..6:
        let start = getMonoTime()
        let cpu = cpuTime()
        var y: TensorOf[R]
        if into:
          matmulPrecisionInto(dst,a,b,policy)
          y = dst
        else:
          y = matmulPrecisionAs(a,b,policy,R)
        let cpuNs = (cpuTime()-cpu)*1e9
        let wallNs = (getMonoTime()-start).inNanoseconds
        if rep==0:
          for i in 0..<m:
            for j in 0..<n:
              var reference = 0'i64
              for p in 0..<k: reference += int64(av(i,p)*bv(p,j))
              doAssert float64(y[i,j])==float64(reference)/64.0
        echo dtypeName(dtypeOf(T)),",",dtypeName(dtypeOf(C)),",",dtypeName(dtypeOf(F)),",",
          dtypeName(dtypeOf(R)),",",precisionCapability(precisionMatmul,spec),",",m,",",k,",",n,",",
          transposed,",",into,",",(if rep==0: "first" elif rep==1: "warmup" else: "warm"),",",rep,",",
          wallNs,",",cpuNs,",",inputBytes,",",memoryPeakUsed(ctx),",",backend,",",
          (if legacy: cpuIsaName(ctx.isa) else: cpuIsaName(lastTypedContractionStats().isa)),",",
          (if legacy: 0 else: lastTypedContractionStats().nativeCells),",",
          (if legacy: 0 else: lastTypedContractionStats().scalarCells),",",
          (if legacy: 0 else: lastTypedContractionStats().replayedCells)
    doAssert memoryUsed(ctx)==0
  finally: shutdown(ctx)

echo "storage,compute,accumulator,output,route,m,k,n,transposed,into,stage,repeat,wall_ns,cpu_ns,input_reserved_bytes,context_peak_reserved_bytes,requested_backend,actual_isa,native_cells,scalar_cells,replayed_cells"
var backends = @[backendScalar]
when defined(amd64):
  if hardwareAvx2Fma(): backends.add backendAvx2
  if hardwareAvx512Fma(): backends.add backendAvx512
when defined(arm64) or defined(aarch64):
  if hardwareNeon(): backends.add backendNeon
for shape in [[1,257,65],[32,129,33],[64,128,64],[65,257,1]]:
  for transposed in [false,true]:
    let m = shape[0]; let k = shape[1]; let n = shape[2]
    benchmark[float32,float32,float32,float32](m,k,n,transposed,true,false,backendAuto,float32,float32,float32)
    for backend in backends:
      benchmark[float32,float32,float64,float64](m,k,n,transposed,false,false,backend,float32,float64,float64)
      benchmark[float32,float64,float64,float64](m,k,n,transposed,false,false,backend,float64,float64,float64)
      benchmark[float64,float64,float64,float64](m,k,n,transposed,false,false,backend,float64,float64,float64)
      benchmark[float64,float64,float64,float64](m,k,n,transposed,false,true,backend,float64,float64,float64)
