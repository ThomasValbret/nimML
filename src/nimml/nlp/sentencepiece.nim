## SentencePiece-compatible Unigram (+ optional BPE merges) tokenizer.
## Stdlib only. Metaspace pre-tok via `pre_tokenizer`; Viterbi encode; text save/load.
import std/[tables, strutils, math, algorithm, unicode]
import ../nn/layers/sequence_common
import ./pre_tokenizer

type
  SpAlgo* = enum
    spUnigram
    spBpe

  SentencePieceModel* = ref object
    pieces*: seq[string]
    scores*: seq[float64]          ## log-prob (unigram) or merge rank proxy (BPE)
    lookup: Table[string, int]
    algo*: SpAlgo
    unkId*: int
    bosId*: int
    eosId*: int
    padId*: int
    meta*: string                  ## metaspace marker (default ▁)
    ## BPE pair ranks: only populated for spBpe
    ranks: Table[tuple[a, b: int], int]

const
  SpMagic* = "nimml_spm_v1"
  DefaultUnk* = "<unk>"
  DefaultBos* = "<s>"
  DefaultEos* = "</s>"
  DefaultPad* = "<pad>"

proc rebuildLookup(m: SentencePieceModel) =
  m.lookup = initTable[string, int]()
  for i, p in m.pieces:
    trCheck(p.len > 0 and not m.lookup.hasKey(p), "duplicate/empty SP piece")
    m.lookup[p] = i

proc pieceId*(m: SentencePieceModel, piece: string): int =
  if m.lookup.hasKey(piece): m.lookup[piece] else: m.unkId

proc maxPieceBytes(m: SentencePieceModel): int =
  for p in m.pieces: result = max(result, p.len)

proc runeStarts(s: string): seq[int] =
  ## Byte offsets of each Unicode code point start, plus s.len.
  result = @[0]
  var i = 0
  while i < s.len:
    let n = runeLenAt(s, i)
    i += n
    result.add(i)

proc viterbiEncode(m: SentencePieceModel, text: string): seq[int] =
  ## Maximum-score Unigram segmentation (SentencePiece default).
  let starts = runeStarts(text)
  let n = starts.len - 1
  if n == 0: return
  var best = newSeq[float64](n + 1)
  var prev = newSeq[int](n + 1)
  var prevPiece = newSeq[int](n + 1)
  best[0] = 0.0
  for i in 1..n: best[i] = -Inf
  let lim = max(1, maxPieceBytes(m))
  for i in 0..<n:
    if best[i] == -Inf: continue
    var matched = false
    for j in (i + 1)..n:
      let piece = text[starts[i]..<starts[j]]
      if piece.len > lim: break
      if m.lookup.hasKey(piece):
        let id = m.lookup[piece]
        let sc = best[i] + m.scores[id]
        if sc > best[j]:
          best[j] = sc
          prev[j] = i
          prevPiece[j] = id
        matched = true
    if not matched:
      # Single-rune fallback → unk if that rune is absent from the vocab.
      let j = i + 1
      let piece = text[starts[i]..<starts[j]]
      let id = if m.lookup.hasKey(piece): m.lookup[piece] else: m.unkId
      let sc = best[i] + (if id == m.unkId: -1e3 else: m.scores[id])
      if sc > best[j]:
        best[j] = sc
        prev[j] = i
        prevPiece[j] = id
  if best[n] == -Inf:
    for i in 0..<n: result.add(m.unkId)
    return
  var path: seq[int]
  var cur = n
  while cur > 0:
    path.add(prevPiece[cur])
    cur = prev[cur]
  for i in countdown(path.high, 0): result.add(path[i])

proc bpeEncode(m: SentencePieceModel, text: string): seq[int] =
  ## Greedy BPE merges on rune-level seed tokens (metaspace already applied).
  let starts = runeStarts(text)
  let n = starts.len - 1
  if n == 0: return
  result = newSeq[int](n)
  for i in 0..<n:
    let piece = text[starts[i]..<starts[i + 1]]
    result[i] = if m.lookup.hasKey(piece): m.lookup[piece] else: m.unkId
  while result.len > 1:
    var best: tuple[a, b: int] = (-1, -1)
    var rank = high(int)
    var pos = -1
    for i in 0..<result.len - 1:
      let p = (result[i], result[i + 1])
      if m.ranks.hasKey(p) and m.ranks[p] < rank:
        best = p
        rank = m.ranks[p]
        pos = i
    if pos < 0: break
    let newId = m.ranks[best]
    var nxt: seq[int]
    var i = 0
    while i < result.len:
      if i == pos:
        nxt.add(newId)
        i += 2
      else:
        nxt.add(result[i])
        inc i
    result = nxt

proc encode*(m: SentencePieceModel, text: string, maxBytes = 1_000_000,
             addBos = false, addEos = false): seq[int] =
  trCheck(m != nil and m.pieces.len > 0 and maxBytes >= 0 and
          text.len <= maxBytes and validateUtf8(text) == -1, "SP encode")
  let norm = preTokenizeMetaspace(text, m.meta, addPrefixSpace = true, maxBytes = maxBytes)
  if addBos: result.add(m.bosId)
  case m.algo
  of spUnigram: result.add(viterbiEncode(m, norm))
  of spBpe: result.add(bpeEncode(m, norm))
  if addEos: result.add(m.eosId)

proc decode*(m: SentencePieceModel, ids: openArray[int],
             maxBytes = 1_000_000): string =
  trCheck(m != nil and maxBytes >= 0, "SP decode budget")
  var raw = ""
  for id in ids:
    trCheck(id >= 0 and id < m.pieces.len, "SP id")
    if id == m.bosId or id == m.eosId or id == m.padId: continue
    if id == m.unkId:
      raw.add("�")
      continue
    let p = m.pieces[id]
    trCheck(p.len <= maxBytes - raw.len, "SP decode budget")
    raw.add(p)
  # Metaspace → spaces; strip the leading marker if present.
  result = raw.replace(m.meta, " ")
  if result.startsWith(" "): result = result[1..^1]

proc trainUnigram*(corpus: openArray[string], vocabSize: int,
                   maxPieceBytes = 16, minCount = 2,
                   maxCorpusBytes = 1_000_000,
                   unk = DefaultUnk, bos = DefaultBos,
                   eos = DefaultEos, pad = DefaultPad,
                   meta = MetaSpace): SentencePieceModel =
  ## Seed characters + frequent substrings; scores = log relative frequency.
  trCheck(vocabSize >= 16 and vocabSize <= 16_777_216 and maxPieceBytes >= 1 and
          minCount >= 1 and maxCorpusBytes > 0 and corpus.len > 0, "SP unigram config")
  var docs: seq[string]
  var budget = 0
  for s in corpus:
    trCheck(validateUtf8(s) == -1, "invalid UTF-8 corpus")
    let n = preTokenizeMetaspace(s, meta, true, maxCorpusBytes)
    trCheck(n.len <= maxCorpusBytes - budget, "corpus budget")
    budget += n.len
    docs.add(n)

  var counts = initTable[string, int]()
  for doc in docs:
    let starts = runeStarts(doc)
    let n = starts.len - 1
    for i in 0..<n:
      # Characters always counted.
      let ch = doc[starts[i]..<starts[i + 1]]
      counts.mgetOrPut(ch, 0) += 1
      # Bounded substrings as candidate pieces.
      var bytes = 0
      for j in (i + 1)..n:
        bytes = starts[j] - starts[i]
        if bytes > maxPieceBytes: break
        if j == i + 1: continue  # already counted as char
        let piece = doc[starts[i]..<starts[j]]
        counts.mgetOrPut(piece, 0) += 1

  # Force specials reserved; collect candidates sorted by count then piece.
  type Cand = tuple[count: int, piece: string]
  var cands: seq[Cand]
  for p, c in counts:
    if p in [unk, bos, eos, pad]: continue
    if p.len == runeLenAt(p, 0) or c >= minCount:  # always keep single runes
      cands.add((c, p))
  cands.sort(proc(a, b: Cand): int =
    let c = cmp(b.count, a.count)
    if c == 0: cmp(a.piece, b.piece) else: c)

  var pieces = @[unk, bos, eos, pad]
  var scores = @[-1e4, -1e4, -1e4, -1e4]
  var total = 0.0
  let room = vocabSize - pieces.len
  for i, cand in cands:
    if i >= room: break
    pieces.add(cand.piece)
    total += float64(cand.count)

  trCheck(pieces.len > 4, "empty SP vocabulary after specials")
  # Log-prob scores for non-specials; specials keep sentinel.
  var seen = 0.0
  for i in 4..<pieces.len:
    let c = float64(counts[pieces[i]])
    seen += c
    scores.add(ln(c / total))

  result = SentencePieceModel(
    pieces: pieces, scores: scores, algo: spUnigram,
    unkId: 0, bosId: 1, eosId: 2, padId: 3, meta: meta,
    ranks: initTable[tuple[a, b: int], int]())
  result.rebuildLookup()

proc trainBpe*(corpus: openArray[string], vocabSize: int,
               minCount = 2, maxCorpusBytes = 1_000_000,
               unk = DefaultUnk, bos = DefaultBos,
               eos = DefaultEos, pad = DefaultPad,
               meta = MetaSpace): SentencePieceModel =
  ## Metaspace + rune seeds, then BPE merges (SentencePiece BPE-compatible).
  trCheck(vocabSize >= 16 and vocabSize <= 16_777_216 and minCount >= 1 and
          maxCorpusBytes > 0 and corpus.len > 0, "SP BPE config")
  var docs: seq[seq[int]]
  var pieces = @[unk, bos, eos, pad]
  var lookup = initTable[string, int]()
  for i, p in pieces: lookup[p] = i
  var budget = 0

  proc idOf(s: string): int =
    if lookup.hasKey(s): return lookup[s]
    result = pieces.len
    pieces.add(s)
    lookup[s] = result

  for s in corpus:
    trCheck(validateUtf8(s) == -1, "invalid UTF-8 corpus")
    let n = preTokenizeMetaspace(s, meta, true, maxCorpusBytes)
    trCheck(n.len <= maxCorpusBytes - budget, "corpus budget")
    budget += n.len
    let starts = runeStarts(n)
    var ids: seq[int]
    for i in 0..<starts.len - 1:
      ids.add(idOf(n[starts[i]..<starts[i + 1]]))
    docs.add(ids)

  var ranks = initTable[tuple[a, b: int], int]()
  while pieces.len < vocabSize:
    var pairCounts = initTable[tuple[a, b: int], int]()
    for ids in docs:
      for i in 0..<max(0, ids.len - 1):
        let p = (ids[i], ids[i + 1])
        if not ranks.hasKey(p):
          pairCounts.mgetOrPut(p, 0) += 1
    var best: tuple[a, b: int] = (-1, -1)
    var bestC = minCount - 1
    for p, c in pairCounts:
      if c > bestC or (c == bestC and best.a >= 0 and
          (p.a < best.a or (p.a == best.a and p.b < best.b))):
        best = p
        bestC = c
    if best.a < 0: break
    let newId = pieces.len
    pieces.add(pieces[best.a] & pieces[best.b])
    ranks[best] = newId
    for i in 0..<docs.len:
      var nxt: seq[int]
      var j = 0
      let ids = docs[i]
      while j < ids.len:
        if j + 1 < ids.len and ids[j] == best.a and ids[j + 1] == best.b:
          nxt.add(newId)
          j += 2
        else:
          nxt.add(ids[j])
          inc j
      docs[i] = nxt

  var scores = newSeq[float64](pieces.len)
  for i in 0..<pieces.len:
    scores[i] = if i < 4: -1e4 else: -float64(i)  # lower id / earlier merge preferred via ranks

  result = SentencePieceModel(
    pieces: pieces, scores: scores, algo: spBpe,
    unkId: 0, bosId: 1, eosId: 2, padId: 3, meta: meta, ranks: ranks)
  result.rebuildLookup()

proc save*(m: SentencePieceModel, path: string) =
  trCheck(m != nil and path.len > 0, "SP save")
  var lines: seq[string]
  lines.add(SpMagic)
  lines.add("algo=" & $m.algo)
  lines.add("meta=" & m.meta.toHex)
  lines.add("unk=" & $m.unkId & " bos=" & $m.bosId & " eos=" & $m.eosId &
            " pad=" & $m.padId)
  lines.add("vocab=" & $m.pieces.len)
  for i, p in m.pieces:
    lines.add(p.toHex & "\t" & $m.scores[i])
  if m.algo == spBpe:
    lines.add("merges=" & $m.ranks.len)
    for p, id in m.ranks:
      lines.add($p.a & " " & $p.b & " " & $id)
  writeFile(path, lines.join("\n") & "\n")

proc loadSentencePiece*(path: string): SentencePieceModel =
  trCheck(path.len > 0, "SP load path")
  let raw = readFile(path)
  let lines = raw.splitLines()
  trCheck(lines.len >= 5 and lines[0] == SpMagic, "bad SP magic")
  result = SentencePieceModel(ranks: initTable[tuple[a, b: int], int]())
  # algo=
  trCheck(lines[1].startsWith("algo="), "missing algo")
  let algoName = lines[1][5..^1]
  if algoName == "spUnigram": result.algo = spUnigram
  elif algoName == "spBpe": result.algo = spBpe
  else: trCheck(false, "unknown SP algo")
  trCheck(lines[2].startsWith("meta="), "missing meta")
  result.meta = parseHexStr(lines[2][5..^1])
  var parts = strutils.splitWhitespace(lines[3])
  trCheck(parts.len == 4, "special ids line")
  result.unkId = parseInt(parts[0].split('=')[1])
  result.bosId = parseInt(parts[1].split('=')[1])
  result.eosId = parseInt(parts[2].split('=')[1])
  result.padId = parseInt(parts[3].split('=')[1])
  trCheck(lines[4].startsWith("vocab="), "missing vocab")
  let n = parseInt(lines[4][6..^1])
  trCheck(n > 0 and lines.len >= 5 + n, "vocab truncated")
  result.pieces = newSeq[string](n)
  result.scores = newSeq[float64](n)
  for i in 0..<n:
    let cols = lines[5 + i].split('\t')
    trCheck(cols.len == 2, "piece line")
    result.pieces[i] = parseHexStr(cols[0])
    result.scores[i] = parseFloat(cols[1])
  var idx = 5 + n
  if result.algo == spBpe:
    trCheck(idx < lines.len and lines[idx].startsWith("merges="), "missing merges")
    let mc = parseInt(lines[idx][7..^1])
    inc idx
    for k in 0..<mc:
      trCheck(idx + k < lines.len, "merges truncated")
      let cols = strutils.splitWhitespace(lines[idx + k])
      trCheck(cols.len == 3, "merge line")
      result.ranks[(parseInt(cols[0]), parseInt(cols[1]))] = parseInt(cols[2])
  result.rebuildLookup()
