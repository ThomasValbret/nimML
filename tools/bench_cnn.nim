## Banc CNN vision (forward / backward / pas complet).
## Mesure : ms médiane, images/s, RSS, allocations de buffers.
##
## Usage :
##   nimble benchCnn
##
## Colonnes :
##   config,kernel,phase,ms_median,imgs_per_s,rss_kb_peak,buffer_allocs
import std/[times, strformat, strutils, algorithm, cpuinfo, math]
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

proc makeCnn(kernel: ConvKernel): Model =
  ## Petite CNN type vision 32×32×3 → 10 classes.
  let c1 = conv2d(3, 16, 3, 3, 1, 1, 1, 1, "c1", kernel = kernel)
  let c2 = conv2d(16, 32, 3, 3, 1, 1, 1, 1, "c2", kernel = kernel)
  sequential(
    c1,
    activationLayer("relu", "r1"),
    maxPool2d(2, 2, 2, 2, "p1"),
    c2,
    activationLayer("relu", "r2"),
    maxPool2d(2, 2, 2, 2, "p2"),
    flatten("fl"),
    dense(32 * 8 * 8, 10, "fc")
  )

proc benchOne(label: string; kernel: ConvKernel; N, H, W: int;
              warmup, reps: int) =
  let m = makeCnn(kernel)
  train(m)
  var x = empty([N, 3, H, W])
  x.randomUniformInPlace(-0.5, 0.5)
  for _ in 0..<warmup:
    let pred = forward(m, x)
    zeroModelGrads(m)
    discard backward(m, ones(pred.shape))
    for l in m.layers: sgdStep(l, 1e-3)
  var fwd, bwd, step: seq[float64]
  var peak = rssKb()
  resetBufferAllocCount()
  for i in 0..<reps:
    let t0 = epochTime()
    let pred = forward(m, x)
    let t1 = epochTime()
    zeroModelGrads(m)
    discard backward(m, ones(pred.shape))
    let t2 = epochTime()
    for l in m.layers: sgdStep(l, 1e-3)
    let t3 = epochTime()
    fwd.add((t1 - t0) * 1e3)
    bwd.add((t2 - t1) * 1e3)
    step.add((t3 - t0) * 1e3)
    peak = max(peak, rssKb())
  let allocs = bufferAllocCount()
  let f = median(fwd)
  let b = median(bwd)
  let s = median(step)
  let cfg = &"{label}_N{N}_{H}x{W}"
  let kn = $kernel
  echo &"{cfg},{kn},fwd,{f:.4f},{float64(N)/(f/1e3):.2f},{peak},{allocs}"
  echo &"{cfg},{kn},bwd,{b:.4f},{float64(N)/(b/1e3):.2f},{peak},{allocs}"
  echo &"{cfg},{kn},step,{s:.4f},{float64(N)/(s/1e3):.2f},{peak},{allocs}"

proc main() =
  let profile =
    when defined(avx2): "avx2-dispatch"
    else: "portable"
  echo &"nimML CNN bench profile={profile} isa={cpuIsaName(activeIsa())} nim={NimVersion} cpus={countProcessors()}"
  echo "config,kernel,phase,ms_median,imgs_per_s,rss_kb_peak,buffer_allocs"
  for k in [ckIm2col, ckDirect, ckFused, ckWinograd23, ckAuto]:
    benchOne("cnn_tiny", k, N = 8, H = 32, W = 32, warmup = 2, reps = 7)
  # Conv isolée plus large (mesure noyau seul)
  for k in [ckIm2col, ckDirect, ckFused, ckWinograd23]:
    let layer = conv2d(32, 64, 3, 3, 1, 1, 1, 1, "solo", kernel = k)
    var x = empty([4, 32, 28, 28]); x.randomUniformInPlace(-0.5, 0.5)
    for _ in 0..<2: discard forward(layer, x)
    var samples = newSeq[float64](9)
    var peak = rssKb()
    resetBufferAllocCount()
    for i in 0..<9:
      let t0 = epochTime()
      discard forward(layer, x)
      samples[i] = (epochTime() - t0) * 1e3
      peak = max(peak, rssKb())
    let ms = median(samples)
    echo &"conv_4x32x28x28,{$k},fwd,{ms:.4f},{4.0/(ms/1e3):.2f},{peak},{bufferAllocCount()}"

when isMainModule:
  main()
  shutdownPool()
