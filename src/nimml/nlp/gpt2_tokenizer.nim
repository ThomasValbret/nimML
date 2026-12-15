## GPT-2 byte-level BPE (HuggingFace / OpenAI): vocab.json + merges.txt + regex pré-tok.
## Stdlib only. Parité ciblée vs `transformers.GPT2Tokenizer`.
import std/[tables, strutils, unicode, json, os, sets]
import ../nn/layers/sequence_common
import ./gpt2_unicode_num

type
  Gpt2Tokenizer* = ref object
    encoder*: Table[string, int]
    decoder*: Table[int, string]
    bpeRanks: Table[tuple[a, b: string], int]
    byteEncoder: array[256, string]
    byteDecoder: Table[string, int]
    unkId*: int
    eosId*: int
    bosId*: int
    cache: Table[string, seq[string]]

proc bytesToUnicode(): tuple[enc: array[256, string], dec: Table[string, int]] =
  ## Identique à `transformers.models.gpt2.tokenization_gpt2.bytes_to_unicode`.
  var bs: seq[int]
  for i in ord('!') .. ord('~'): bs.add(i)
  for i in 0xA1 .. 0xAC: bs.add(i)
  for i in 0xAE .. 0xFF: bs.add(i)
  var cs = bs
  var n = 0
  for b in 0 .. 255:
    if b notin bs:
      bs.add(b)
      cs.add(256 + n)
      inc n
  result.dec = initTable[string, int]()
  for i in 0 .. 255:
    let ch = $Rune(cs[i])
    result.enc[bs[i]] = ch
    result.dec[ch] = bs[i]

proc isGpt2Number*(r: Rune): bool =
  let o = int(r)
  var lo = 0
  var hi = Gpt2NumberRanges.len - 1
  while lo <= hi:
    let mid = (lo + hi) div 2
    let rg = Gpt2NumberRanges[mid]
    if o < rg.lo: hi = mid - 1
    elif o > rg.hi: lo = mid + 1
    else: return true
  false

proc isGpt2Letter*(r: Rune): bool {.inline.} = isAlpha(r)
proc isGpt2Space*(r: Rune): bool {.inline.} = isWhiteSpace(r)

proc gpt2PreTokenize*(text: string): seq[string] =
  ## Pattern HF (module `regex`) :
  ## `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
  result = @[]
  var i = 0
  let n = text.len
  while i < n:
    block step:
      const lits = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
      for lit in lits:
        if i + lit.len <= n and text.continuesWith(lit, i):
          result.add(lit)
          i += lit.len
          break step
      block letters:
        var j = i
        if j < n and text[j] == ' ': inc j
        if j < n and isGpt2Letter(text.runeAt(j)):
          while j < n and isGpt2Letter(text.runeAt(j)):
            j += runeLenAt(text, j)
          result.add(text[i ..< j]); i = j
          break step
      block numbers:
        var j = i
        if j < n and text[j] == ' ': inc j
        if j < n and isGpt2Number(text.runeAt(j)):
          while j < n and isGpt2Number(text.runeAt(j)):
            j += runeLenAt(text, j)
          result.add(text[i ..< j]); i = j
          break step
      block others:
        var j = i
        if j < n and text[j] == ' ': inc j
        if j < n:
          let rj = text.runeAt(j)
          if not isGpt2Space(rj) and not isGpt2Letter(rj) and not isGpt2Number(rj):
            while j < n:
              let r = text.runeAt(j)
              if isGpt2Space(r) or isGpt2Letter(r) or isGpt2Number(r): break
              j += runeLenAt(text, j)
            result.add(text[i ..< j]); i = j
            break step
      block wsLookahead:
        ## `\s+(?!\S)` : run d'espaces dont la fin n'est pas suivie d'un non-espace.
        if i < n and isGpt2Space(text.runeAt(i)):
          var j = i
          var lastGood = -1
          while j < n and isGpt2Space(text.runeAt(j)):
            let nxt = j + runeLenAt(text, j)
            if nxt >= n or isGpt2Space(text.runeAt(nxt)):
              lastGood = nxt
            j = nxt
          if lastGood > i:
            result.add(text[i ..< lastGood]); i = lastGood
            break step
      block wsAny:
        if i < n and isGpt2Space(text.runeAt(i)):
          var j = i
          while j < n and isGpt2Space(text.runeAt(j)):
            j += runeLenAt(text, j)
          result.add(text[i ..< j]); i = j
          break step
      trCheck(false, "gpt2 pre-tokenize stuck at byte " & $i)

proc getPairs(word: openArray[string]): seq[tuple[a, b: string]] =
  result = @[]
  if word.len < 2: return
  var seen = initHashSet[tuple[a, b: string]]()
  for i in 0 ..< word.len - 1:
    let p = (word[i], word[i+1])
    if not seen.contains(p):
      seen.incl(p)
      result.add(p)

proc bpe(tok: Gpt2Tokenizer; token: string): seq[string] =
  if tok.cache.hasKey(token):
    return tok.cache[token]
  var word: seq[string]
  for r in token.runes:
    word.add($r)
  if word.len <= 1:
    tok.cache[token] = word
    return word
  var pairs = getPairs(word)
  while pairs.len > 0:
    var best: tuple[a, b: string] = ("", "")
    var bestRank = high(int)
    var found = false
    for p in pairs:
      if tok.bpeRanks.hasKey(p) and tok.bpeRanks[p] < bestRank:
        best = p
        bestRank = tok.bpeRanks[p]
        found = true
    if not found: break
    var newWord: seq[string]
    var i = 0
    while i < word.len:
      if i + 1 < word.len and word[i] == best.a and word[i+1] == best.b:
        newWord.add(best.a & best.b)
        i += 2
      else:
        newWord.add(word[i])
        inc i
    word = newWord
    if word.len == 1: break
    pairs = getPairs(word)
  tok.cache[token] = word
  word

proc loadGpt2Tokenizer*(vocabPath, mergesPath: string): Gpt2Tokenizer =
  ## Charge `vocab.json` + `merges.txt` (format HF GPT-2).
  trCheck(fileExists(vocabPath) and fileExists(mergesPath), "gpt2 tokenizer files")
  let map = bytesToUnicode()
  result = Gpt2Tokenizer(
    encoder: initTable[string, int](),
    decoder: initTable[int, string](),
    bpeRanks: initTable[tuple[a, b: string], int](),
    byteEncoder: map.enc,
    byteDecoder: map.dec,
    unkId: -1,
    eosId: -1,
    bosId: -1,
    cache: initTable[string, seq[string]]())
  let vocabJson = parseJson(readFile(vocabPath))
  trCheck(vocabJson.kind == JObject, "vocab.json object")
  for k, v in vocabJson.pairs:
    trCheck(v.kind == JInt, "vocab id")
    let id = int(v.getBiggestInt())
    result.encoder[k] = id
    result.decoder[id] = k
  if result.encoder.hasKey("<|endoftext|>"):
    result.eosId = result.encoder["<|endoftext|>"]
    result.bosId = result.eosId
  let mergesRaw = readFile(mergesPath)
  var rank = 0
  for line in mergesRaw.splitLines():
    if line.len == 0 or line.startsWith("#"): continue
    let parts = line.split(' ')
    trCheck(parts.len == 2, "merge line: " & line)
    result.bpeRanks[(parts[0], parts[1])] = rank
    inc rank
  trCheck(result.encoder.len > 0 and result.bpeRanks.len > 0, "empty gpt2 vocab/merges")

proc loadGpt2TokenizerDir*(dir: string): Gpt2Tokenizer =
  loadGpt2Tokenizer(dir / "vocab.json", dir / "merges.txt")

proc encode*(tok: Gpt2Tokenizer; text: string; maxBytes = 1_000_000): seq[int] =
  ## Encode sans tokens spéciaux (comme `encode(..., add_special_tokens=False)`).
  trCheck(maxBytes >= 0 and text.len <= maxBytes, "gpt2 encode budget")
  for piece in gpt2PreTokenize(text):
    var mapped = ""
    for b in piece:
      mapped.add(tok.byteEncoder[ord(b)])
    for sym in bpe(tok, mapped):
      trCheck(tok.encoder.hasKey(sym), "gpt2 vocab miss: " & sym)
      result.add(tok.encoder[sym])

proc decodeUtf8Replace(raw: string): string =
  ## UTF-8 avec remplacement U+FFFD (équivalent `errors='replace'` CPython).
  if validateUtf8(raw) == -1: return raw
  result = ""
  var p = 0
  while p < raw.len:
    let rlen = runeLenAt(raw, p)
    if rlen > 0 and p + rlen <= raw.len and validateUtf8(raw[p ..< p + rlen]) == -1:
      result.add(raw[p ..< p + rlen])
      p += rlen
    else:
      result.add($(Rune(0xFFFD)))
      inc p

proc decode*(tok: Gpt2Tokenizer; ids: openArray[int]; maxBytes = 1_000_000): string =
  ## Décode en UTF-8 (`errors=replace`), comme `GPT2Tokenizer.decode`.
  trCheck(maxBytes >= 0, "gpt2 decode budget")
  var text = ""
  for id in ids:
    trCheck(tok.decoder.hasKey(id), "gpt2 unknown id: " & $id)
    text.add(tok.decoder[id])
  var s = newStringOfCap(text.len)
  var i = 0
  while i < text.len:
    let n = runeLenAt(text, i)
    let ch = text[i ..< i + n]
    trCheck(tok.byteDecoder.hasKey(ch), "gpt2 byte decode miss")
    s.add(char(tok.byteDecoder[ch]))
    i += n
  result = decodeUtf8Replace(s)
  trCheck(result.len <= maxBytes, "gpt2 decode budget")
