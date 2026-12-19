## Advanced LM sampling: temperature, top-k/p, min-p, penalties, typical-p, beam.
## Stdlib only. `generate` / `sampleToken` in transformer models delegate here.
import std/[math, algorithm, tables]
import ../core/alloc
import ../data/rng
import ../nn/layers/sequence_common

type
  SamplingConfig* = object
    temperature*: float64      ## 0 → greedy argmax; >0 softens the distribution
    topK*: int                 ## 0 → disabled
    topP*: float64             ## nucleus; 1 → disabled
    minP*: float64             ## keep tokens with p ≥ minP·p_max; 0 → disabled
    repetitionPenalty*: float64 ## multiplicative on seen tokens; 1 → off
    frequencyPenalty*: float64 ## subtract count·penalty from logit
    presencePenalty*: float64  ## subtract penalty once if token was seen
    typicalP*: float64         ## local typical sampling mass; 1 → off

  BeamHypothesis* = object
    tokens*: seq[int]
    logProb*: float64

proc samplingConfig*(temperature = 1.0, topK = 0, topP = 1.0, minP = 0.0,
                     repetitionPenalty = 1.0, frequencyPenalty = 0.0,
                     presencePenalty = 0.0, typicalP = 1.0): SamplingConfig =
  trCheck(temperature >= 0 and temperature < Inf and topK >= 0 and
          topP > 0 and topP <= 1 and minP >= 0 and minP <= 1 and
          repetitionPenalty > 0 and repetitionPenalty < Inf and
          frequencyPenalty >= 0 and frequencyPenalty < Inf and
          presencePenalty >= 0 and presencePenalty < Inf and
          typicalP > 0 and typicalP <= 1, "sampling config")
  SamplingConfig(
    temperature: temperature, topK: topK, topP: topP, minP: minP,
    repetitionPenalty: repetitionPenalty, frequencyPenalty: frequencyPenalty,
    presencePenalty: presencePenalty, typicalP: typicalP)

proc applyPenalties*(values: var openArray[float64], prevTokens: openArray[int],
                     repetitionPenalty = 1.0, frequencyPenalty = 0.0,
                     presencePenalty = 0.0) =
  ## Multiplicative repetition + additive frequency/presence (OpenAI-style).
  if prevTokens.len == 0: return
  if repetitionPenalty == 1.0 and frequencyPenalty == 0.0 and presencePenalty == 0.0:
    return
  trCheck(repetitionPenalty > 0 and frequencyPenalty >= 0 and presencePenalty >= 0,
          "penalty config")
  var counts = initTable[int, int]()
  for t in prevTokens:
    if t >= 0 and t < values.len:
      counts.mgetOrPut(t, 0) += 1
  for id, c in counts:
    var v = values[id]
    if repetitionPenalty != 1.0:
      # HuggingFace-style: scale down positives / up negatives so argmax shifts away.
      if v > 0: v = v / repetitionPenalty
      else: v = v * repetitionPenalty
    v -= frequencyPenalty * float64(c)
    v -= presencePenalty
    values[id] = v

proc sampleToken*(logits: openArray[Scalar], r: Rng, cfg: SamplingConfig,
                  prevTokens: openArray[int] = []): int =
  ## Ranked filtering: penalties → sort → temperature → min-p → top-k → top-p → typical-p → draw.
  trCheck(logits.len > 0, "empty logits")
  # Greedy without history penalties needs neither rankings nor workspace.
  # Strict > retains the lowest index on ties, exactly as the stable
  # value-descending/index-ascending comparator below. Validate *all* logits,
  # including those after the maximum, and never consume RNG state.
  if cfg.temperature == 0 and (prevTokens.len == 0 or
      (cfg.repetitionPenalty == 1.0 and cfg.frequencyPenalty == 0.0 and
       cfg.presencePenalty == 0.0)):
    var best = -Inf
    for i,x in logits:
      let v = float64(x)
      trCheck(v > -Inf and v < Inf,"non-finite sampling logit")
      if v > best:
        best = v
        result = i
    return
  var ids = newSeq[int](logits.len)
  var values = newSeq[float64](logits.len)
  for i, x in logits:
    trCheck(float64(x) > -Inf and float64(x) < Inf, "non-finite sampling logit")
    ids[i] = i
    values[i] = float64(x)
  applyPenalties(values, prevTokens, cfg.repetitionPenalty, cfg.frequencyPenalty,
                 cfg.presencePenalty)
  ids.sort(proc(a, b: int): int =
    let c = cmp(values[b], values[a])
    if c == 0: cmp(a, b) else: c)
  if cfg.temperature == 0: return ids[0]

  let mx = values[ids[0]]
  var weights = newSeq[float64](ids.len)
  var sum = 0.0
  for i, id in ids:
    weights[i] = exp((values[id] - mx) / cfg.temperature)
    sum += weights[i]
  trCheck(sum > 0 and sum < Inf, "degenerate sampling weights")

  # min-p: drop candidates whose probability is below minP · p_max (p_max = weights[0]/sum).
  if cfg.minP > 0:
    let thresh = cfg.minP * weights[0]
    var n = 0
    var newSum = 0.0
    for i in 0..<ids.len:
      if weights[i] >= thresh:
        if n != i:
          ids[n] = ids[i]
          weights[n] = weights[i]
        newSum += weights[i]
        inc n
      else:
        break  # sorted by logit ⇒ weights nonincreasing under shared temp
    trCheck(n > 0, "min-p emptied vocabulary")
    ids.setLen(n)
    weights.setLen(n)
    sum = newSum

  if cfg.topK > 0 and ids.len > cfg.topK:
    var cut = 0.0
    for i in 0..<cfg.topK: cut += weights[i]
    ids.setLen(cfg.topK)
    weights.setLen(cfg.topK)
    sum = cut

  # Nucleus (top-p): keep shortest prefix whose cumulative mass ≥ topP · sum.
  var n = ids.len
  if cfg.topP < 1.0:
    var cum = 0.0
    n = ids.len
    for i, w in weights:
      cum += w
      if cum >= cfg.topP * sum:
        n = i + 1
        break
    sum = 0.0
    for i in 0..<n: sum += weights[i]

  # Typical sampling (Meister et al.): keep tokens closest to -H in surprise space
  # until cumulative probability reaches typicalP, then sample from that set.
  if cfg.typicalP < 1.0 and n > 1:
    var probs = newSeq[float64](n)
    var ent = 0.0
    for i in 0..<n:
      probs[i] = weights[i] / sum
      if probs[i] > 0: ent -= probs[i] * ln(probs[i])
    var order = newSeq[int](n)
    for i in 0..<n: order[i] = i
    order.sort(proc(a, b: int): int =
      let da = abs(-ln(probs[a]) - ent)
      let db = abs(-ln(probs[b]) - ent)
      let c = cmp(da, db)
      if c == 0: cmp(a, b) else: c)
    var keep = newSeq[int]()
    var mass = 0.0
    for i in order:
      keep.add(i)
      mass += probs[i]
      if mass >= cfg.typicalP: break
    keep.sort(cmp)  # restore descending-prob order for stable draws
    var newIds = newSeq[int](keep.len)
    var newW = newSeq[float64](keep.len)
    var newSum = 0.0
    for j, i in keep:
      newIds[j] = ids[i]
      newW[j] = weights[i]
      newSum += weights[i]
    ids = newIds
    weights = newW
    sum = newSum
    n = ids.len

  let u = (float64(r.nextU32()) / 4294967296.0) * sum
  var s = 0.0
  for i in 0..<n:
    s += weights[i]
    if u < s: return ids[i]
  ids[n - 1]

proc sampleToken*(logits: openArray[Scalar], r: Rng,
                  temperature = 1.0, topK = 0, topP = 1.0): int =
  ## Compatibility overload matching the historical LM API.
  sampleToken(logits, r, samplingConfig(temperature = temperature, topK = topK,
                                        topP = topP))

proc beamSearchStep*(hyps: openArray[BeamHypothesis],
                     nextLogits: openArray[seq[float64]],
                     beamWidth: int): seq[BeamHypothesis] =
  ## Expand each hypothesis with its next-token logit row; keep top `beamWidth`.
  trCheck(beamWidth > 0 and hyps.len > 0 and hyps.len == nextLogits.len,
          "beam step config")
  var cands: seq[BeamHypothesis]
  for h, hyp in hyps:
    let row = nextLogits[h]
    trCheck(row.len > 0, "empty beam logits")
    var mx = -Inf
    for x in row:
      trCheck(x > -Inf and x < Inf, "non-finite beam logit")
      mx = max(mx, x)
    var sum = 0.0
    var logps = newSeq[float64](row.len)
    for i, x in row:
      let e = exp(x - mx)
      logps[i] = e
      sum += e
    trCheck(sum > 0, "degenerate beam distribution")
    let logSum = ln(sum)
    for i, e in logps:
      var tokens = hyp.tokens
      tokens.add(i)
      cands.add(BeamHypothesis(tokens: tokens,
                               logProb: hyp.logProb + (ln(e) - logSum)))
  cands.sort(proc(a, b: BeamHypothesis): int =
    let c = cmp(b.logProb, a.logProb)
    if c == 0: cmp(a.tokens[^1], b.tokens[^1]) else: c)
  let n = min(beamWidth, cands.len)
  result = cands[0..<n]

proc beamSearch*(prompt: openArray[int], maxNew, beamWidth: int,
                 scoreFn: proc(tokens: openArray[int]): seq[float64] {.closure.},
                 eos = -1): seq[int] =
  ## Beam decode: `scoreFn` returns raw logits for the next token given the prefix.
  trCheck(prompt.len > 0 and maxNew >= 0 and beamWidth > 0, "beam search config")
  if maxNew == 0: return @prompt
  var beams = @[BeamHypothesis(tokens: @prompt, logProb: 0.0)]
  for _ in 0..<maxNew:
    var active: seq[BeamHypothesis]
    var finished: seq[BeamHypothesis]
    for b in beams:
      if eos >= 0 and b.tokens.len > prompt.len and b.tokens[^1] == eos:
        finished.add(b)
      else:
        active.add(b)
    if active.len == 0:
      beams = finished
      break
    var rows = newSeq[seq[float64]](active.len)
    for i, b in active:
      rows[i] = scoreFn(b.tokens)
    var nxt = beamSearchStep(active, rows, beamWidth)
    for f in finished: nxt.add(f)
    nxt.sort(proc(a, b: BeamHypothesis): int = cmp(b.logProb, a.logProb))
    beams = nxt[0..<min(beamWidth, nxt.len)]
    var allDone = true
    for b in beams:
      if not (eos >= 0 and b.tokens.len > prompt.len and b.tokens[^1] == eos):
        allDone = false
        break
    if allDone: break
  result = beams[0].tokens
