## Banc reproductible CPU (GEMM + residual/linear) — audit v2 P2/P3.
## Usage:
##   nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release \
##     --passC:-O3 --passL:-lm -o:build/bench_cpu tools/bench_cpu.nim
##   nim c -r ... --passC:-mavx2 --passC:-mfma -o:build/bench_cpu_avx2 tools/bench_cpu.nim
import std/[times, strformat, algorithm, cpuinfo]
import nimml

proc median(xs: seq[float64]): float64 =
  var s = xs
  sort(s)
  let n = s.len
  if n == 0: return 0.0
  if (n and 1) == 1: s[n div 2]
  else: 0.5 * (s[n div 2 - 1] + s[n div 2])

proc gflops(m, k, n: int, seconds: float64): float64 =
  if seconds <= 0: return 0.0
  (2.0 * float64(m) * float64(k) * float64(n)) / (seconds * 1e9)

proc benchMatmul(m, k, n, warmup, reps: int): tuple[ms, gflops: float64] =
  var a = empty([m, k]); a.randomUniformInPlace(-0.5, 0.5)
  var b = empty([k, n]); b.randomUniformInPlace(-0.5, 0.5)
  var c = zeros([m, n])
  for _ in 0..<warmup:
    matmul(c, a, b)
  var samples = newSeq[float64](reps)
  for i in 0..<reps:
    let t0 = epochTime()
    matmul(c, a, b)
    samples[i] = epochTime() - t0
  let med = median(samples)
  (med * 1e3, gflops(m, k, n, med))

proc benchResidual(n, warmup, reps: int): float64 =
  var a = empty([n]); a.randomUniformInPlace(-1.0, 1.0)
  var b = empty([n]); b.randomUniformInPlace(-1.0, 1.0)
  for _ in 0..<warmup: discard trAdd(a, b)
  var samples = newSeq[float64](reps)
  for i in 0..<reps:
    let t0 = epochTime()
    discard trAdd(a, b)
    samples[i] = epochTime() - t0
  median(samples) * 1e3

proc benchSeqLinear(batch, seqLen, dIn, dOut, warmup, reps: int): float64 =
  let layer = seqLinear(dIn, dOut)
  layer.training = false
  var x = empty([batch, seqLen, dIn]); x.randomUniformInPlace(-0.5, 0.5)
  for _ in 0..<warmup: discard forward(layer, x)
  var samples = newSeq[float64](reps)
  for i in 0..<reps:
    let t0 = epochTime()
    discard forward(layer, x)
    samples[i] = epochTime() - t0
  median(samples) * 1e3

proc main() =
  let profile =
    when defined(avx2): "avx2-dispatch"
    else: "portable"
  echo &"nimML CPU bench profile={profile} isa={cpuIsaName(activeIsa())} nim={NimVersion} cpus={countProcessors()}"
  echo "shape,ms_median,gflops_median"
  for (m, k, n) in [(64, 64, 64), (256, 256, 256), (512, 512, 512), (128, 1024, 128)]:
    let (ms, gf) = benchMatmul(m, k, n, warmup = 3, reps = 9)
    echo &"gemm_{m}x{k}x{n},{ms:.4f},{gf:.3f}"
  let rMs = benchResidual(1 shl 20, warmup = 3, reps = 11)
  echo &"residual_1M,{rMs:.4f},0"
  let lMs = benchSeqLinear(8, 64, 256, 256, warmup = 3, reps = 9)
  echo &"seqLinear_8x64x256,{lMs:.4f},0"

when isMainModule:
  main()
