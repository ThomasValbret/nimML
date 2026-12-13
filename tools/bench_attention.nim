## Banc attention dense vs online + RSS (tokens/s, ms, mémoire, parité).
## Contexte long : T = 1k…16k (jusqu'où la mémoire / le temps le permettent).
## Usage : `nimble benchAttention`
##
## Colonnes CSV :
##   mode,kernel,T,tile,ms_mean,ms_std,tok_s,rss_kb_peak,parity_max_abs
##   decode_paged,T,page,steps,ms_mean,ms_std,tok_s,rss_kb_peak,kv_bytes
import std/[math, monotimes, times, strformat, strutils, cpuinfo]
import nimml

const
  BenchD = 64
  BenchHeads = 4
  BenchKv = 2
  BenchTile = 64
  ## Seuil RSS disponible (Ko) sous lequel on n'essaie pas le prochain T.
  MinAvailKb = 400_000
  ## Si un forward dense dépasse ce délai (ms), on arrête d'augmenter T.
  MaxDenseFwdMs = 120_000.0

proc meanStd(xs: seq[float64]): tuple[mean, std: float64] =
  if xs.len == 0: return (0.0, 0.0)
  var s = 0.0
  for x in xs: s += x
  let m = s / float64(xs.len)
  if xs.len == 1: return (m, 0.0)
  var v = 0.0
  for x in xs:
    let d = x - m
    v += d * d
  (m, sqrt(v / float64(xs.len - 1)))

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

proc availMemKb(): int =
  for line in lines("/proc/meminfo"):
    if line.startsWith("MemAvailable:"):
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

proc maxAbsDiff(a, b: Tensor): float64 =
  doAssert a.shape == b.shape
  let ac = a.contiguous
  let bc = b.contiguous
  result = 0.0
  for i in 0..<a.numel:
    result = max(result, abs(float64(ac.basePtr[i]) - float64(bc.basePtr[i])))

proc copyWeights(dst, src: AttentionLayer) =
  for i in 0..<src.params.len:
    dst.params[i].copyInto(src.params[i])

proc repsFor(t: int): tuple[warmup, reps: int] =
  ## Moins de répétitions aux grands T (coût O(T²)).
  if t <= 512: (3, 9)
  elif t <= 2048: (2, 5)
  elif t <= 4096: (1, 3)
  else: (1, 2)

proc benchForward(kernel: AttentionKernel; t, tile, warmup, reps: int):
                  tuple[msMean, msStd, tokS: float64; rss: int] =
  let a = attention(BenchD, BenchHeads, BenchKv, causal = true,
                    ropeBase = 10000.0, kernel = kernel, tileSize = tile)
  a.training = false
  var x = empty([1, t, BenchD])
  fillSin(x)
  for _ in 0..<warmup: discard forward(a, x)
  var samples = newSeq[float64](reps)
  var peak = rssKb()
  for i in 0..<reps:
    let t0 = getMonoTime()
    discard forward(a, x)
    samples[i] = float64((getMonoTime() - t0).inNanoseconds) / 1e6
    peak = max(peak, rssKb())
  let (m, s) = meanStd(samples)
  (m, s, float64(t) / (m / 1e3), peak)

proc benchTrain(kernel: AttentionKernel; t, tile, warmup, reps: int):
                tuple[msMean, msStd, tokS: float64; rss: int] =
  let a = attention(BenchD, BenchHeads, BenchKv, causal = true,
                    ropeBase = 10000.0, kernel = kernel, tileSize = tile)
  a.training = true
  var x = empty([1, t, BenchD])
  var g = empty([1, t, BenchD])
  fillSin(x, 0.1)
  fillSin(g, 0.07)
  for _ in 0..<warmup:
    discard forward(a, x)
    zeroLayerGrads(a)
    discard backward(a, g)
  var samples = newSeq[float64](reps)
  var peak = rssKb()
  for i in 0..<reps:
    let t0 = getMonoTime()
    discard forward(a, x)
    zeroLayerGrads(a)
    discard backward(a, g)
    samples[i] = float64((getMonoTime() - t0).inNanoseconds) / 1e6
    peak = max(peak, rssKb())
  let (m, s) = meanStd(samples)
  (m, s, float64(t) / (m / 1e3), peak)

proc parityForward(t, tile: int): float64 =
  let denseL = attention(BenchD, BenchHeads, BenchKv, causal = true,
                         ropeBase = 10000.0, kernel = akDense)
  let onlineL = attention(BenchD, BenchHeads, BenchKv, causal = true,
                          ropeBase = 10000.0, kernel = akOnline, tileSize = tile)
  copyWeights(onlineL, denseL)
  var x = empty([1, t, BenchD])
  fillSin(x, 0.08)
  denseL.training = false
  onlineL.training = false
  maxAbsDiff(forward(denseL, x), forward(onlineL, x))

proc parityTrain(t, tile: int): float64 =
  let denseL = attention(BenchD, BenchHeads, BenchKv, causal = true,
                         ropeBase = 10000.0, kernel = akDense)
  let onlineL = attention(BenchD, BenchHeads, BenchKv, causal = true,
                          ropeBase = 10000.0, kernel = akOnline, tileSize = tile)
  copyWeights(onlineL, denseL)
  var x = empty([1, t, BenchD])
  var g = empty([1, t, BenchD])
  fillSin(x, 0.09)
  fillSin(g, 0.06)
  denseL.training = true
  onlineL.training = true
  discard forward(denseL, x)
  discard forward(onlineL, x)
  zeroLayerGrads(denseL)
  zeroLayerGrads(onlineL)
  let gD = backward(denseL, g)
  let gO = backward(onlineL, g)
  var m = maxAbsDiff(gD, gO)
  for i in 0..<denseL.params.len:
    m = max(m, maxAbsDiff(denseL.grads[i], onlineL.grads[i]))
  m

proc benchPagedDecode(t, pageSize, decodeSteps, warmup, reps: int):
                      tuple[msMean, msStd, tokS: float64; kvBytes, rss: int] =
  ## Prefill jusqu'à T-decodeSteps, puis mesure `cachedStep` (décode 1 jeton).
  let steps = min(decodeSteps, t)
  let prefill = t - steps
  trCheck(prefill >= 1, "need prefill room")
  let a = attention(BenchD, BenchHeads, BenchKv, causal = true, ropeBase = 10000.0)
  a.training = false
  var xp = empty([1, prefill, BenchD])
  fillSin(xp)
  var xt = empty([1, 1, BenchD])
  fillSin(xt, 0.11)
  for _ in 0..<warmup:
    let c = newPagedKVCache(a, 1, t, pageSize = pageSize)
    discard cachedPrefill(a, xp, c, 0)
    for s in 0..<steps:
      discard cachedStep(a, xt, c, 0)
  var samples = newSeq[float64](reps)
  var lastBytes = 0
  var peak = rssKb()
  for i in 0..<reps:
    let c = newPagedKVCache(a, 1, t, pageSize = pageSize)
    discard cachedPrefill(a, xp, c, 0)
    let t0 = getMonoTime()
    for s in 0..<steps:
      discard cachedStep(a, xt, c, 0)
    samples[i] = float64((getMonoTime() - t0).inNanoseconds) / 1e6
    lastBytes = pagedKVStorageBytes(c)
    peak = max(peak, rssKb())
  let (m, s) = meanStd(samples)
  (m, s, float64(steps) / (m / 1e3), lastBytes, peak)

proc benchPagedPrefill(t, pageSize, warmup, reps: int):
                       tuple[msMean, msStd, tokS: float64; kvBytes, rss, mat: int] =
  let a = attention(BenchD, BenchHeads, BenchKv, causal = true, ropeBase = 10000.0)
  a.training = false
  var x = empty([1, t, BenchD])
  fillSin(x)
  for _ in 0..<warmup:
    let c = newPagedKVCache(a, 1, t, pageSize = pageSize)
    discard cachedPrefill(a, x, c, 0)
  var samples = newSeq[float64](reps)
  var lastBytes = 0
  var lastMat = 0
  var peak = rssKb()
  for i in 0..<reps:
    let c = newPagedKVCache(a, 1, t, pageSize = pageSize)
    let t0 = getMonoTime()
    discard cachedPrefill(a, x, c, 0)
    samples[i] = float64((getMonoTime() - t0).inNanoseconds) / 1e6
    lastBytes = pagedKVStorageBytes(c)
    lastMat = c.materializeCalls
    peak = max(peak, rssKb())
  let (m, s) = meanStd(samples)
  (m, s, float64(t) / (m / 1e3), lastBytes, peak, lastMat)

proc estimateFootprintKb(t: int; train: bool): int =
  ## Estimation grossière B=1, d=64, float32 (Q/K/V + x + sorties).
  let elem = 4
  let x = t * BenchD * elem
  let q = t * BenchD * elem
  let kv = 2 * t * BenchKv * (BenchD div BenchHeads) * elem
  let y = t * BenchD * elem
  var bytes = x + q + kv + y
  if train:
    bytes += q + kv + y  # cache train + grad approx
  bytes div 1024

proc main() =
  echo &"# nimML attention bench nim={NimVersion} cpus={countProcessors()}"
  echo &"# d={BenchD} heads={BenchHeads} kv={BenchKv} tile={BenchTile}"
  echo &"# MemAvailable_kb={availMemKb()} rss0_kb={rssKb()}"
  echo "mode,kernel,T,tile,ms_mean,ms_std,tok_s,rss_kb_peak,parity_max_abs"

  # Court : régression vs banc historique T∈{64,256,512}.
  for t in [64, 256, 512]:
    let (w, r) = repsFor(t)
    let (msD, sdD, tokD, rssD) = benchForward(akDense, t, 0, w, r)
    echo &"fwd,dense,{t},0,{msD:.4f},{sdD:.4f},{tokD:.1f},{rssD},"
    let (msO, sdO, tokO, rssO) = benchForward(akOnline, t, BenchTile, w, r)
    let par = parityForward(min(t, 256), BenchTile)  # parité complète aux petits T
    echo &"fwd,online,{t},{BenchTile},{msO:.4f},{sdO:.4f},{tokO:.1f},{rssO},{par:.3e}"
    let overhead = 100.0 * (msO - msD) / msD
    echo &"# overhead_online_vs_dense_T{t}_pct={overhead:.2f}"

  # Long contexte.
  var stopLong = false
  for t in [1024, 2048, 4096, 8192, 16384]:
    if stopLong: break
    let need = estimateFootprintKb(t, train = false)
    let avail = availMemKb()
    if avail > 0 and avail < max(MinAvailKb, need * 4):
      echo &"# skip T={t}: MemAvailable_kb={avail} need~{need}"
      stopLong = true
      break
    let (w, r) = repsFor(t)
    echo &"# measuring fwd T={t} warmup={w} reps={r} avail_kb={avail}"
    let (msD, sdD, tokD, rssD) = benchForward(akDense, t, 0, w, r)
    echo &"fwd,dense,{t},0,{msD:.4f},{sdD:.4f},{tokD:.1f},{rssD},"
    if msD > MaxDenseFwdMs:
      echo &"# stop long: dense fwd {msD:.0f} ms > {MaxDenseFwdMs:.0f}"
      stopLong = true
      break
    let (msO, sdO, tokO, rssO) = benchForward(akOnline, t, BenchTile, w, r)
    # Parité échantillonnée : T≤2048 pleine ; au-delà sous-séquence 512 pour budget.
    let parT = if t <= 2048: t else: 512
    let par = parityForward(parT, BenchTile)
    echo &"fwd,online,{t},{BenchTile},{msO:.4f},{sdO:.4f},{tokO:.1f},{rssO},{par:.3e}"
    let overhead = 100.0 * (msO - msD) / msD
    echo &"# overhead_online_vs_dense_T{t}_pct={overhead:.2f}"

  echo "mode,kernel,T,tile,ms_mean,ms_std,tok_s,rss_kb_peak,parity_max_abs"
  for t in [256, 512, 1024, 2048]:
    let need = estimateFootprintKb(t, train = true)
    let avail = availMemKb()
    if avail > 0 and avail < max(MinAvailKb, need * 4):
      echo &"# skip train T={t}: MemAvailable_kb={avail}"
      break
    let (w, r) = repsFor(t)
    echo &"# measuring train T={t}"
    let (msD, sdD, tokD, rssD) = benchTrain(akDense, t, 0, w, max(2, r - 2))
    echo &"fwd_bwd,dense,{t},0,{msD:.4f},{sdD:.4f},{tokD:.1f},{rssD},"
    let (msO, sdO, tokO, rssO) = benchTrain(akOnline, t, BenchTile, w, max(2, r - 2))
    let par = if t <= 512: parityTrain(t, BenchTile) else: parityTrain(256, BenchTile)
    echo &"fwd_bwd,online,{t},{BenchTile},{msO:.4f},{sdO:.4f},{tokO:.1f},{rssO},{par:.3e}"

  echo "mode,T,page,steps,ms_mean,ms_std,tok_s,rss_kb_peak,kv_bytes,materialize"
  for t in [512, 1024, 2048, 4096, 8192, 16384]:
    let avail = availMemKb()
    if avail > 0 and avail < MinAvailKb:
      echo &"# skip paged T={t}: MemAvailable_kb={avail}"
      break
    let (w, r) = if t <= 2048: (2, 5) else: (1, 3)
    let (ms, sd, tok, kv, rss, mat) = benchPagedPrefill(t, 16, w, r)
    echo &"paged_prefill,{t},16,0,{ms:.4f},{sd:.4f},{tok:.1f},{rss},{kv},{mat}"
    let steps = min(32, t div 4)
    let (dms, dsd, dtok, dkv, drss) = benchPagedDecode(t, 16, steps, w, r)
    echo &"paged_decode,{t},16,{steps},{dms:.4f},{dsd:.4f},{dtok:.1f},{drss},{dkv},0"

  # Tuiles : micro-balayage pour documenter le choix DefaultOnlineTile.
  echo "mode,kernel,T,tile,ms_mean,ms_std,tok_s,rss_kb_peak,parity_max_abs"
  let tSweep = 512
  for tile in [16, 32, 64, 128, 256]:
    let (ms, sd, tok, rss) = benchForward(akOnline, tSweep, tile, 2, 7)
    echo &"tile_sweep,online,{tSweep},{tile},{ms:.4f},{sd:.4f},{tok:.1f},{rss},"

when isMainModule:
  main()
