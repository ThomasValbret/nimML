## Audit M-ATTN — attention sur pages KV sans materialize dense + parité.
import std/[math, monotimes, strutils, times]
import nimml
import nimml/nn/architectures/transformer/kv_paged

proc close(a, b: float64, rtol = 1e-4, atol = 1e-5): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

proc maxAbsDiff(a, b: Tensor): float64 =
  doAssert a.shape == b.shape
  for i in 0..<a.numel:
    result = max(result, abs(float64(a.basePtr[i] - b.basePtr[i])))

proc tokenTensor(ids: openArray[int]): Tensor =
  result = empty([1, ids.len])
  for i, id in ids: result.basePtr[i] = Scalar(id)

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

proc tinyAttn(): AttentionLayer =
  attention(16, 4, 2, causal = true, ropeBase = 10000.0)

block direct_vs_materialize_oracle:
  let l = tinyAttn()
  l.training = false
  let ids = [1, 4, 9, 8, 6, 2, 3, 5]
  # Contiguous KV oracle.
  let contig = newKVCache(l, 1, 32, 0)
  var xStep = empty([1, 1, 16])
  var yContig = newSeq[Tensor](ids.len)
  for i, id in ids:
    for j in 0..<16: xStep.basePtr[j] = Scalar(0.05 * sin(float64(id * 17 + j)))
    yContig[i] = cachedStep(l, xStep, contig, 0)
  # Paged direct (no materialize on hot path).
  let paged = newPagedKVCache(l, 1, 32, pageSize = 4, revision = 0)
  var yPaged = newSeq[Tensor](ids.len)
  for i, id in ids:
    for j in 0..<16: xStep.basePtr[j] = Scalar(0.05 * sin(float64(id * 17 + j)))
    yPaged[i] = cachedStep(l, xStep, paged, 0)
  doAssert paged.materializeCalls == 0
  for i in 0..<ids.len:
    doAssert maxAbsDiff(yContig[i], yPaged[i]) < 1e-5
  # Oracle materialize path still matches.
  let pagedMat = newPagedKVCache(l, 1, 32, pageSize = 4, revision = 0)
  for i, id in ids:
    for j in 0..<16: xStep.basePtr[j] = Scalar(0.05 * sin(float64(id * 17 + j)))
    let y = cachedStepMaterialized(l, xStep, pagedMat, 0)
    doAssert maxAbsDiff(yContig[i], y) < 1e-5
  doAssert pagedMat.materializeCalls == ids.len
  echo "✔ direct paged ≡ contiguous ≡ materialize oracle; hot path materializeCalls=0"

block prefill_direct_parity:
  let l = tinyAttn()
  l.training = false
  var x = empty([1, 12, 16])
  for i in 0..<x.numel:
    x.basePtr[i] = Scalar(0.07 * sin(float64(i + 3) * 0.41))
  let c = newKVCache(l, 1, 24, 0)
  let p = newPagedKVCache(l, 1, 24, pageSize = 5, revision = 0)
  let a = cachedPrefill(l, x, c, 0)
  let b = cachedPrefill(l, x, p, 0)
  doAssert maxAbsDiff(a, b) < 1e-5
  doAssert p.materializeCalls == 0
  doAssert pagesAllocated(p) == 3  # 12 / 5 → 3 pages
  doAssert pagedKVStorageBytes(p) < kvCacheStorageBytes(c)
  echo "✔ prefill direct paged ≡ contiguous; fewer bytes; no materialize"

block lm_paged_no_materialize:
  var cfg = transformerConfig(16, 4, 32, true)
  cfg.kvHeads = 2
  cfg.ropeBase = 10000
  let m = languageModel(32, 64, 2, cfg, pkSinusoidal)
  m.training = false
  let ids = [1, 4, 9, 8, 6, 2]
  let c = newLanguageCache(m, 1, 24)
  let p = newPagedLanguageCache(m, 1, 24, pageSize = 4)
  let a = m.cachedPrefill(tokenTensor(ids), c)
  let b = m.cachedPrefill(tokenTensor(ids), p)
  doAssert maxAbsDiff(a, b) < 1e-5
  doAssert pagedLanguageMaterializeCalls(p) == 0
  echo "✔ LM paged prefill ≡ contiguous; materializeCalls=0"

block rss_and_speed_smoke:
  let l = tinyAttn()
  l.training = false
  let t = 128
  var x = empty([1, t, 16])
  for i in 0..<x.numel:
    x.basePtr[i] = Scalar(0.03 * sin(float64(i + 1) * 0.19))
  let rss0 = rssKb()
  let p = newPagedKVCache(l, 1, t, pageSize = 16, revision = 0)
  let t0 = getMonoTime()
  discard cachedPrefill(l, x, p, 0)
  let ms = float64((getMonoTime() - t0).inNanoseconds) / 1e6
  let rss1 = rssKb()
  doAssert p.materializeCalls == 0
  let tokS = float64(t) / (ms / 1e3)
  echo "BENCH paged_direct T=", t, " page=", p.pageSize,
       " ms=", formatFloat(ms, ffDecimal, 3),
       " tok_s=", formatFloat(tokS, ffDecimal, 1),
       " kv_bytes=", pagedKVStorageBytes(p),
       " rss_kb≈", rss1, " (baseline≈", rss0, ")"
  # Contiguous full capacity for comparison.
  let contig = newKVCache(l, 1, t, 0)
  discard cachedPrefill(l, x, contig, 0)
  echo "  kv_contig_bytes=", kvCacheStorageBytes(contig),
       " ratio=", formatFloat(
         float64(pagedKVStorageBytes(p)) / float64(kvCacheStorageBytes(contig)),
         ffDecimal, 3)
  echo "✔ RSS/speed smoke recorded"

echo "paged attention (M-ATTN) qualification: all tests passed"
