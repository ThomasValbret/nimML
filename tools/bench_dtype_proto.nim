## D0 — preuve coût nul : Tensor (= TensorOf[float32]) via matmul existant.
## Compare N runs de matmul ; écrit médiane ms (référence qualitative post-#47).
import std/[algorithm, monotimes, times, strformat]
import nimml

proc medianMs(samples: var seq[float]): float =
  samples.sort()
  let n = samples.len
  if n == 0: return 0.0
  if (n and 1) == 1: samples[n div 2]
  else: 0.5 * (samples[n div 2 - 1] + samples[n div 2])

proc benchMatmul(n, warmup, runs: int): float =
  let a = full([n, n], 1.0'f32)
  let b = full([n, n], 1.0'f32)
  let c = empty([n, n])
  for _ in 0..<warmup:
    matmul(c, a, b)
  var samples = newSeq[float](runs)
  for i in 0..<runs:
    let t0 = getMonoTime()
    matmul(c, a, b)
    let dt = getMonoTime() - t0
    samples[i] = float(inNanoseconds(dt)) / 1e6
  medianMs(samples)

proc main() =
  # Types alias : même instanciation monomorphe que l'ancien Tensor.
  doAssert Tensor is TensorOf[float32]
  let n = 256
  let med = benchMatmul(n, warmup = 3, runs = 9)
  echo &"bench_dtype_proto: matmul {n}x{n} median_ms={med:.4f}"
  echo "bench_dtype_proto: TensorOf[float32] alias OK (no dtype dispatch)"

main()
