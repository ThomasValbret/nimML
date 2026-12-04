## Byte-level BPE + WordPiece (greedy longest-prefix). Stdlib only.
import std/[tables, strutils, unicode]
import ../nn/transformer_ops

type Pair = tuple[a, b: int]
type ByteBpe* = ref object
  pieces*: seq[string]
  ranks: Table[Pair, int]

proc byteBpe*(): ByteBpe =
  result = ByteBpe(ranks: initTable[Pair, int]())
  for i in 0..255: result.pieces.add($char(i))

proc byteIds(s: string): seq[int] =
  for c in s: result.add(ord(c))

proc replacePair(ids: openArray[int], p: Pair, newId: int): seq[int] =
  var i = 0
  while i < ids.len:
    if i+1 < ids.len and ids[i] == p.a and ids[i+1] == p.b:
      result.add(newId); i += 2
    else:
      result.add(ids[i]); inc i

proc trainByteBpe*(corpus: openArray[string], vocabSize: int,
                   minCount = 2, maxCorpusBytes = 1_000_000): ByteBpe =
  trCheck(vocabSize >= 256 and vocabSize <= 16777216 and minCount >= 2 and
          maxCorpusBytes > 0, "BPE config")
  result = byteBpe()
  var docs: seq[seq[int]]
  var size = 0
  for s in corpus:
    trCheck(s.len <= maxCorpusBytes-size, "corpus budget")
    size += s.len
    docs.add(byteIds(s))
  while result.pieces.len < vocabSize:
    var counts = initTable[Pair, int]()
    for ids in docs:
      for i in 0..<max(0, ids.len-1):
        let p = (ids[i], ids[i+1])
        if not result.ranks.hasKey(p): counts.mgetOrPut(p, 0) += 1
    var best: Pair = (-1, -1)
    var n = minCount-1
    for p, c in counts:
      if c > n or (c == n and best.a >= 0 and
          (p.a < best.a or (p.a == best.a and p.b < best.b))):
        best = p; n = c
    if best.a < 0: break
    let id = result.pieces.len
    result.ranks[best] = id
    result.pieces.add(result.pieces[best.a] & result.pieces[best.b])
    for i in 0..<docs.len: docs[i] = replacePair(docs[i], best, id)

proc encode*(b: ByteBpe, text: string, maxBytes = 1_000_000): seq[int] =
  trCheck(maxBytes >= 0 and text.len <= maxBytes, "input budget")
  result = byteIds(text)
  while result.len > 1:
    var best: Pair = (-1, -1)
    var rank = high(int)
    for i in 0..<result.len-1:
      let p = (result[i], result[i+1])
      if b.ranks.hasKey(p) and b.ranks[p] < rank:
        best = p; rank = b.ranks[p]
    if best.a < 0: break
    result = replacePair(result, best, rank)

proc decode*(b: ByteBpe, ids: openArray[int], maxBytes = 1_000_000): string =
  trCheck(maxBytes >= 0, "decode budget")
  for id in ids:
    trCheck(id >= 0 and id < b.pieces.len, "BPE id")
    let p = b.pieces[id]
    trCheck(p.len <= maxBytes-result.len, "decode budget")
    result.add(p)

type WordPiece* = ref object
  vocab*: seq[string]
  lookup: Table[string, int]
  unk*: int
  maxWordBytes*: int

proc wordPiece*(vocab: openArray[string], unknown = "[UNK]",
                maxWordBytes = 256): WordPiece =
  trCheck(vocab.len > 0 and vocab.len <= 16777216 and maxWordBytes > 0, "WordPiece config")
  result = WordPiece(vocab: @vocab, lookup: initTable[string, int](), maxWordBytes: maxWordBytes)
  for i, s in vocab:
    trCheck(s.len > 0 and validateUtf8(s) == -1 and not result.lookup.hasKey(s),
            "invalid/duplicate vocabulary entry")
    result.lookup[s] = i
  trCheck(result.lookup.hasKey(unknown), "missing unknown token")
  result.unk = result.lookup[unknown]

proc encode*(w: WordPiece, text: string, maxBytes = 1_000_000): seq[int] =
  trCheck(maxBytes >= 0 and text.len <= maxBytes and validateUtf8(text) == -1,
          "invalid UTF-8 or input budget")
  for word in strutils.splitWhitespace(text):
    if word.len > w.maxWordBytes:
      result.add(w.unk)
      continue
    var start = 0
    var temp: seq[int]
    var ok = true
    while start < word.len:
      var finish = word.len
      var found = -1
      while finish > start:
        # Never split inside a UTF-8 code point.
        if finish == word.len or (ord(word[finish]) and 0xC0) != 0x80:
          let piece = (if start == 0: "" else: "##") & word[start..<finish]
          if w.lookup.hasKey(piece):
            found = w.lookup[piece]
            break
        dec finish
      if found < 0:
        ok = false
        break
      temp.add(found)
      start = finish
    if ok: result.add(temp)
    else: result.add(w.unk)

proc decode*(w: WordPiece, ids: openArray[int], maxBytes = 1_000_000): string =
  trCheck(maxBytes >= 0, "decode budget")
  for id in ids:
    trCheck(id >= 0 and id < w.vocab.len, "WordPiece id")
    let piece = w.vocab[id]
    let text = if piece.startsWith("##"): piece[2..^1]
               elif result.len == 0: piece
               else: " " & piece
    trCheck(text.len <= maxBytes-result.len, "decode budget")
    result.add(text)
