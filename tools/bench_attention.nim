## Banc attention dense vs online + RSS (tokens/s, ms, mémoire).
## Usage:
##   nim c -r --hints:off --path:src --threads:on --mm:atomicArc -d:release \
##     --passC:-O3 --passL:-lm -o:build/bench_attention tools/bench_attention.nim
import std/[math, monotimes, times, strformat, strutils, algorithm, cpuinfo]
import nimml

proc median(xs: seq[float64]): float64 =
  var s = xs
  sort(s)
  let n = s.len
  if n == 0: return 0.0
  if (n and 1) == 1: s[n div 2]
  else: 0.5 * (s[n div 2 - 1] + s[n div 2])

proc rssKb(): int =
  for line in lines("/proc/self/status"):
    if line.startsWith("VmRSS:"):
      var digits = ""
      for ch in line:
        if ch in {'0'..'9'}: digits.add(ch)
        elif digits.len > 0: break
      if digits.len == 0: return -1
      return parseInt(digits)
  -1

proc fillSin(t: Tensor, scale = 0.1) =
  for i in 0..<t.numel:
    t.basePtr[i] = Scalar(scale * sin(float64(i + 1) * 0.37))

proc benchForward(kernel: AttentionKernel; d, heads, kv, t, tile, warmup, reps: int):
                  tuple[ms, tokS: float64; rss: int] =
  let a = attention(d, heads, kv, causal = true, ropeBase = 10000.0,
                    kernel = kernel, tileSize = tile)
  a.training = false
  var x = empty([1, t, d])
  fillSin(x)
  for _ in 0..<warmup: discard forward(a, x)
  var samples = newSeq[float64](reps)
  let rss0 = rssKb()
  for i in 0..<reps:
    let t0 = getMonoTime()
    discard forward(a, x)
    samples[i] = float64((getMonoTime() - t0).inNanoseconds) / 1e6
  let med = median(samples)
  (med, float64(t) / (med / 1e3), max(rss0, rssKb()))

proc main() =
  echo &"nimML attention bench nim={NimVersion} cpus={countProcessors()}"
  echo "kernel,T,tile,ms_median,tok_s,rss_kb"
  for t in [64, 256, 512]:
    let (msD, tokD, rssD) = benchForward(akDense, 64, 4, 2, t, 0, 3, 9)
    echo &"dense,{t},0,{msD:.4f},{tokD:.1f},{rssD}"
    let (msO, tokO, rssO) = benchForward(akOnline, 64, 4, 2, t, 64, 3, 9)
    echo &"online,{t},64,{msO:.4f},{tokO:.1f},{rssO}"

when isMainModule:
  main()
