## GenerationSession — parité contig/paged, progressif, reprise, mémoire.
import std/[monotimes, strutils, times]
import nimml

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

proc tinyLm(maxLen = 64): LanguageModelLayer =
  var cfg = transformerConfig(16, 4, 32, true)
  cfg.kvHeads = 2
  cfg.ropeBase = 10000
  cfg.norm = snRms
  cfg.ffn = ffSwiGlu
  result = languageModel(32, maxLen, 2, cfg, pkSinusoidal)
  result.training = false

block generate_default_matches_contig_session:
  let m = tinyLm()
  let g = generate(m, [1, 2, 3], 5, temperature = 0, seed = 11)
  let s = newGenerationSession(
    m, [1, 2, 3], 8, samplingConfig(temperature = 0),
    defaultCachePolicy(), seed = 11)
  discard s.generateN(5)
  doAssert g == s.tokens
  doAssert s.cacheKind == gckContiguous
  echo "✔ generate défaut ≡ session contig (greedy)"

block progressive_equals_block:
  let m = tinyLm()
  let blockOut = generate(m, [4, 5], 6, temperature = 0, seed = 3)
  let s = newGenerationSession(
    m, [4, 5], 8, samplingConfig(temperature = 0),
    defaultCachePolicy(), seed = 3)
  var prog = @[4, 5]
  for _ in 0..<6:
    let id = s.step()
    doAssert id >= 0
    prog.add(id)
  doAssert prog == blockOut
  doAssert prog == s.tokens
  echo "✔ step×N ≡ generate bloc"

block paged_parity_greedy:
  let m = tinyLm()
  let contig = generate(m, [1, 2, 3, 4], 4, temperature = 0, seed = 9,
                        policy = defaultCachePolicy())
  let paged = generate(m, [1, 2, 3, 4], 4, temperature = 0, seed = 9,
                       policy = pagedCachePolicy(pageSize = 4))
  doAssert contig == paged
  # capacity 16 > used 8 → contig paie tout le buffer ; paged seulement 2 pages.
  let s = newGenerationSession(
    m, [1, 2, 3, 4], 16, samplingConfig(temperature = 0),
    pagedCachePolicy(pageSize = 4), seed = 9)
  discard s.generateN(4)
  doAssert s.cacheKind == gckPaged
  doAssert s.materializeCalls == 0
  doAssert s.tokens == contig
  doAssert s.kvStorageBytes < estimateContiguousLanguageCacheBytes(m, 1, 16)
  echo "✔ paged generate ≡ contig (greedy); materializeCalls=0"

block session_resume:
  let m = tinyLm()
  let full = generate(m, [2, 8], 6, temperature = 0, seed = 21)
  let s = newGenerationSession(
    m, [2, 8], 8, samplingConfig(temperature = 0),
    defaultCachePolicy(), seed = 21)
  let first = s.generateN(3)
  doAssert first.len == 3
  doAssert not s.finished
  let second = s.generateN(3)
  doAssert second.len == 3
  doAssert s.tokens == full
  echo "✔ reprise session (3+3) ≡ generate(6)"

block reset_truncate_fork:
  let m = tinyLm()
  let s = newGenerationSession(
    m, [1, 7, 3], 12, samplingConfig(temperature = 0),
    pagedCachePolicy(pageSize = 4), seed = 5)
  discard s.generateN(4)
  let mid = s.tokens
  truncate(s, 3)
  doAssert s.tokens == @[1, 7, 3]
  discard s.generateN(4)
  doAssert s.tokens.len == 7
  let f = fork(s)
  doAssert f.tokens == s.tokens
  doAssert f.cacheKind == gckPaged
  let more = f.generateN(2)
  doAssert more.len == 2
  doAssert s.tokens.len == 7  # fork isolé
  reset(s, keepPrompt = true)
  doAssert s.tokens == @[1, 7, 3]
  discard s.generateN(2)
  doAssert s.tokens.len == 5
  echo "✔ truncate / fork / reset"

block auto_policy_long_context:
  let m = tinyLm(maxLen = 128)
  var prompt = newSeq[int](40)
  for i in 0..<40: prompt[i] = (i mod 30) + 1
  let s = newGenerationSession(
    m, prompt, 80, samplingConfig(temperature = 0),
    autoCachePolicy(pagedMinCapacity = 64, pageSize = 8), seed = 1)
  doAssert s.cacheKind == gckPaged
  discard s.generateN(8)
  doAssert s.tokens.len == 48
  doAssert s.materializeCalls == 0
  let byMem = resolveCacheKind(
    autoCachePolicy(pagedMinCapacity = 10_000, memoryBudgetBytes = 1),
    capacity = 16,
    estimatedContigBytes = 100)
  doAssert byMem == gckPaged
  let short = resolveCacheKind(
    autoCachePolicy(pagedMinCapacity = 64), 8, 100)
  doAssert short == gckContiguous
  echo "✔ auto policy (longueur + budget)"

block stream_callback:
  let m = tinyLm()
  let s = newGenerationSession(
    m, [9, 1], 8, samplingConfig(temperature = 0),
    defaultCachePolicy(), seed = 4)
  var got: seq[int]
  stream(s, 4) do (token: int; index: int):
    got.add(token)
    doAssert index == got.len - 1
  doAssert got.len == 4
  doAssert s.tokens == @[9, 1] & got
  echo "✔ stream callback"

block bench_paged_vs_contig_mem:
  let m = tinyLm(maxLen = 128)
  var prompt = newSeq[int](48)
  for i in 0..<48: prompt[i] = (i * 5 + 2) mod 31 + 1
  const reps = 8
  # Warmup
  discard generate(m, prompt, 8, temperature = 0, seed = 0)
  let rss0 = rssKb()
  let t0 = getMonoTime()
  var lastContig = 0
  for i in 0..<reps:
    let s = newGenerationSession(
      m, prompt, 64, samplingConfig(temperature = 0),
      defaultCachePolicy(), seed = uint64(i + 1))
    discard s.generateN(8)
    lastContig = s.kvStorageBytes
  let contigMs = float64((getMonoTime() - t0).inNanoseconds) / 1e6 / float64(reps)
  let rssC = rssKb()
  let t1 = getMonoTime()
  var lastPaged = 0
  for i in 0..<reps:
    let s = newGenerationSession(
      m, prompt, 64, samplingConfig(temperature = 0),
      pagedCachePolicy(pageSize = 8), seed = uint64(i + 1))
    discard s.generateN(8)
    lastPaged = s.kvStorageBytes
    doAssert s.materializeCalls == 0
  let pagedMs = float64((getMonoTime() - t1).inNanoseconds) / 1e6 / float64(reps)
  let rssP = rssKb()
  doAssert lastPaged < lastContig
  # Pas de régression grossière vs contig (même ordre de grandeur).
  doAssert pagedMs <= contigMs * 2.5
  echo "BENCH generation_session prompt=48 new=8 reps=", reps
  echo "  contig_ms=", formatFloat(contigMs, ffDecimal, 3),
       " kv_bytes=", lastContig, " rss_kb≈", rssC
  echo "  paged_ms=", formatFloat(pagedMs, ffDecimal, 3),
       " kv_bytes=", lastPaged, " rss_kb≈", rssP,
       " (baseline_rss_kb≈", rss0, ")"
  echo "✔ bench paged KV footprint < contig; vitesse dans 2.5×"

echo "GenerationSession qualification: all tests passed"
