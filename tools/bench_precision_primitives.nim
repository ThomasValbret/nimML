## Direct F64->half vs explicit F32 transit on exactly representable inputs.
## Separate raw samples, no timed assertions or speedup threshold.
import std/[times,monotimes]
import nimml/core/[tensor,dtype,alloc]
import nimml/runtime/execution_context

func datum(i:int):float64 = float64(i mod 31-15)/8.0

proc benchmark[H](strided,via32:bool) =
  let ctx = newExecutionContext(threads=1,deterministic=true,memoryLimit=32*1024*1024)
  try:
    withContext(ctx):
      let source = emptyOf[float64]([512,512])
      for i in 0..<source.numel: source.basePtr[i] = datum(i)
      let view = if strided: source.transpose else: source
      let inputBytes = memoryUsed(ctx)
      for rep in 0..7:
        let start = getMonoTime()
        let cpu = cpuTime()
        let outp = if via32: view.to(float32).to(H) else: view.to(H)
        let cpuNs = (cpuTime()-cpu)*1e9
        let wallNs = (getMonoTime()-start).inNanoseconds
        if rep==0:
          for i in 0..<outp.numel:
            let index = if strided: (i mod 512)*512+i div 512 else: i
            doAssert toFloat64(outp.basePtr[i]) == datum(index)
        echo dtypeName(dtypeOf(H)),",",strided,",",via32,",",source.numel,",",
          (if rep==0: "first" elif rep<=2: "warmup" else: "warm"),",",rep,",",
          wallNs,",",cpuNs,",",inputBytes,",",memoryPeakUsed(ctx)
    doAssert memoryUsed(ctx)==0
  finally: shutdown(ctx)

echo "target,strided,via_f32,elements,stage,repeat,wall_ns,cpu_ns,input_reserved_bytes,context_peak_reserved_bytes"
for strided in [false,true]:
  for via32 in [false,true]:
    benchmark[Float16](strided,via32)
    benchmark[BFloat16](strided,via32)
