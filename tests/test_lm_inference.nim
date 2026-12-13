## Prefill, paged KV and QuantLinear-in-LM parity + reproducible micro-bench (P5/P6).
import std/[math, monotimes, strutils, times]
import nimml

proc close(a, b: float64, rtol = 1e-4, atol = 1e-5): bool =
  abs(a - b) <= atol + rtol * max(abs(a), abs(b))

proc tokenTensor(ids: openArray[int]): Tensor =
  result = empty([1, ids.len])
  for i, id in ids: result.basePtr[i] = Scalar(id)

proc maxAbsDiff(a, b: Tensor): float64 =
  doAssert a.shape == b.shape
  for i in 0..<a.numel:
    result = max(result, abs(float64(a.basePtr[i] - b.basePtr[i])))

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

proc tinyLm(): LanguageModelLayer =
  var cfg = transformerConfig(16, 4, 32, true)
  cfg.kvHeads = 2
  cfg.ropeBase = 10000
  cfg.norm = snRms
  cfg.ffn = ffSwiGlu
  result = languageModel(32, 64, 2, cfg, pkSinusoidal)
  result.training = false

block prefill_matches_step:
  let m = tinyLm()
  let ids = [3, 7, 11, 2, 5]
  let full = forward(m, tokenTensor(ids))
  let cStep = newLanguageCache(m, 1, 16)
  var stepOut = newSeq[Tensor](ids.len)
  for i, id in ids:
    stepOut[i] = m.cachedStep(tokenTensor([id]), cStep)
  let cPref = newLanguageCache(m, 1, 16)
  let pref = m.cachedPrefill(tokenTensor(ids), cPref)
  doAssert cStep.used == ids.len and cPref.used == ids.len
  doAssert pref.shape == @[1, ids.len, 32]
  for i in 0..<ids.len:
    for j in 0..<32:
      doAssert close(float64(full.basePtr[i*32+j]), float64(pref.basePtr[i*32+j]),
                     1e-4, 1e-4)
      doAssert close(float64(stepOut[i].basePtr[j]), float64(pref.basePtr[i*32+j]),
                     1e-4, 1e-4)
  echo "✔ prefill ≡ step-by-step ≡ full forward"

block paged_matches_contiguous:
  let m = tinyLm()
  let ids = [1, 4, 9, 8, 6, 2]
  let c = newLanguageCache(m, 1, 24)
  let p = newPagedLanguageCache(m, 1, 24, pageSize = 4)
  let a = m.cachedPrefill(tokenTensor(ids), c)
  let b = m.cachedPrefill(tokenTensor(ids), p)
  doAssert maxAbsDiff(a, b) < 1e-5
  doAssert pagesAllocated(p) == 2  # 6 tokens / page 4 → 2 pages
  doAssert pagedLanguageCacheStorageBytes(p) < languageCacheStorageBytes(c)
  var stepIds = tokenIds([1, 1], [10])
  let sa = m.cachedStep(stepIds, c)
  let sb = m.cachedStep(stepIds, p)
  doAssert maxAbsDiff(sa, sb) < 1e-5
  echo "✔ paged KV ≡ contiguous KV (prefill+step); fewer RSS pages"

block generate_uses_prefill_parity:
  let m = tinyLm()
  let g = generate(m, [1, 2, 3], 4, temperature = 0, seed = 7)
  doAssert g.len == 7
  let g2 = generate(m, [1, 2, 3], 4, temperature = 0, seed = 7)
  doAssert g == g2
  # Manual prefill + greedy argmax must match temperature=0 generate.
  let c = newLanguageCache(m, 1, 16)
  var z = m.cachedPrefill(tokenIds([1, 2, 3]), c)
  var seqOut = @[1, 2, 3]
  var logits = newSeq[Scalar](32)
  var step = tokenIds([1, 1], [0])
  let r = newRng(7)
  for n in 0..<4:
    let t = z.shape[1]
    for j in 0..<32: logits[j] = z.basePtr[(t - 1)*32 + j]
    let id = sampleToken(logits, r, temperature = 0)
    seqOut.add(id)
    if n + 1 == 4: break
    step.data[0] = TokenId(id)
    z = m.cachedStep(step, c)
  doAssert seqOut == g
  echo "✔ generate (prefill path) ≡ manual prefill+step at temperature=0"

block quant_lm_parity:
  let m = tinyLm()
  let x = tokenTensor([2, 5, 1, 7, 4])
  let before = forward(m, x)
  let floatBytes = languageModelFloatLinearStorageBytes(m)
  enableLanguageModelQuant(m, 8)
  doAssert languageModelUsesQuant(m)
  let after = forward(m, x)
  doAssert before.shape == after.shape
  var maxErr = 0.0
  for i in 0..<before.numel:
    maxErr = max(maxErr, abs(float64(before.basePtr[i] - after.basePtr[i])))
  # Soft bound: INT8 per-channel on stacked layers; keep finite and bounded.
  doAssert maxErr < 2.0
  let quantBytes = languageModelQuantStorageBytes(m)
  doAssert quantBytes > 0 and quantBytes < floatBytes
  let c = newLanguageCache(m, 1, 12)
  let pref = m.cachedPrefill(x, c)
  for i in 0..<after.numel:
    doAssert close(float64(after.basePtr[i]), float64(pref.basePtr[i]), 1e-4, 1e-4)
  disableLanguageModelQuant(m)
  let restored = forward(m, x)
  doAssert maxAbsDiff(before, restored) < 1e-6
  echo "✔ QuantLinear LM overlay: bounded err, smaller storage, prefill OK, disable restores"

block bench_prefill_vs_step:
  ## Reproducible wall-time / RSS micro-bench (not a CI gate on absolute speed).
  let m = tinyLm()
  let promptLen = 32
  var ids = newSeq[int](promptLen)
  for i in 0..<promptLen: ids[i] = (i * 3 + 1) mod 31 + 1
  let prompt = tokenTensor(ids)
  # Warmup
  block:
    let c = newLanguageCache(m, 1, promptLen + 8)
    discard m.cachedPrefill(prompt, c)
  let rss0 = rssKb()
  let t0 = getMonoTime()
  const reps = 20
  for _ in 0..<reps:
    let c = newLanguageCache(m, 1, promptLen + 8)
    for id in ids:
      discard m.cachedStep(tokenTensor([id]), c)
  let stepMs = float64((getMonoTime() - t0).inNanoseconds) / 1e6 / float64(reps)
  let rssStep = rssKb()
  let t1 = getMonoTime()
  for _ in 0..<reps:
    let c = newLanguageCache(m, 1, promptLen + 8)
    discard m.cachedPrefill(prompt, c)
  let prefMs = float64((getMonoTime() - t1).inNanoseconds) / 1e6 / float64(reps)
  let rssPref = rssKb()
  let stepToks = float64(promptLen) / (stepMs / 1e3)
  let prefToks = float64(promptLen) / (prefMs / 1e3)
  # Prefill must not be dramatically slower than step (same work, less overhead).
  doAssert prefMs <= stepMs * 1.5
  let cFull = newLanguageCache(m, 1, 64)
  let cPage = newPagedLanguageCache(m, 1, 64, pageSize = 8)
  discard m.cachedPrefill(prompt, cFull)
  discard m.cachedPrefill(prompt, cPage)
  let contigBytes = languageCacheStorageBytes(cFull)
  let pagedBytes = pagedLanguageCacheStorageBytes(cPage)
  echo "BENCH prefill_vs_step prompt=", promptLen, " reps=", reps
  echo "  step_ms=", formatFloat(stepMs, ffDecimal, 3),
       " tok_s=", formatFloat(stepToks, ffDecimal, 1),
       " rss_kb≈", rssStep
  echo "  pref_ms=", formatFloat(prefMs, ffDecimal, 3),
       " tok_s=", formatFloat(prefToks, ffDecimal, 1),
       " rss_kb≈", rssPref, " (baseline_rss_kb≈", rss0, ")"
  echo "  kv_contig_bytes=", contigBytes, " kv_paged_bytes=", pagedBytes,
       " ratio=", formatFloat(float64(pagedBytes)/float64(contigBytes), ffDecimal, 3)
  let floatB = languageModelFloatLinearStorageBytes(m)
  enableLanguageModelQuant(m, 8)
  let quantB = languageModelQuantStorageBytes(m)
  echo "  linear_f32_bytes=", floatB, " linear_int8_bytes=", quantB,
       " ratio=", formatFloat(float64(quantB)/float64(floatB), ffDecimal, 3)
  disableLanguageModelQuant(m)
  echo "✔ bench recorded (prefill vs step, paged KV, quant storage)"

echo "LM inference (prefill/paged/quant) qualification: all tests passed"
