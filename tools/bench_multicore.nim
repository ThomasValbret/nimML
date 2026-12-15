## Wall-clock CPU scaling. Run on a quiet machine; no speedup is asserted.
import std/[times, algorithm]
import nimml

proc medianMs(fn: proc()) : float64 =
  for _ in 0..<3: fn()
  var timesMs: seq[float64]
  for _ in 0..<9:
    let start = epochTime()
    fn()
    timesMs.add((epochTime()-start)*1000.0)
  timesMs.sort()
  timesMs[timesMs.len div 2]

let a = ones([1,2048])
let b = full([2048,2048],0.001)
let c = zeros([1,2048])
let lin = seqLinear(2048,2048)
let q = quantizedLinear(lin,8)
echo "threads,gemm_decode_ms,int8_decode_ms"
for n in [1,2,4,8,16]:
  let ctx = newExecutionContext(threads=n)
  withContext(ctx):
    let gemm = medianMs(proc() = matmul(c,a,b))
    let quant = medianMs(proc() =
      let y = forward(q,a)
      doAssert y.numel == 2048)
    echo n,",",gemm,",",quant
  shutdown(ctx)
shutdownPool()
