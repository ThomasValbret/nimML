## Qualification: SentencePiece Unigram/BPE + pre-tokenizer.
import std/[os, tempfiles]
import nimml

block pretok_metaspace:
  doAssert preTokenizeMetaspace("bonjour monde") == "▁bonjour▁monde"
  doAssert preTokenizeMetaspacePieces("a b") == @["▁a", "▁b"]
  doAssert preTokenizeWhitespace("  bonjour   café  ") == @["bonjour", "café"]
  doAssert normalizeBasic("  Foo   BAR  ", lower = true) == "foo bar"
  doAssert bytesFallback("ab").len == 2

block unigram_roundtrip:
  let corpus = [
    "bonjour monde",
    "bonjour café",
    "monde café",
    "bonjour bonjour monde",
    "café café monde"
  ]
  let m = trainUnigram(corpus, vocabSize = 64, maxPieceBytes = 12, minCount = 1)
  doAssert m.algo == spUnigram
  doAssert m.pieces.len <= 64
  let text = "bonjour monde"
  let ids = m.encode(text)
  doAssert ids.len > 0
  doAssert m.decode(ids) == text
  let withSpecials = m.encode(text, addBos = true, addEos = true)
  doAssert withSpecials[0] == m.bosId and withSpecials[^1] == m.eosId
  doAssert m.decode(withSpecials) == text

block bpe_roundtrip:
  let corpus = [
    "bonjour monde",
    "bonjour café",
    "monde café",
    "bonjour bonjour"
  ]
  let m = trainBpe(corpus, vocabSize = 80, minCount = 1)
  doAssert m.algo == spBpe
  let text = "bonjour café"
  doAssert m.decode(m.encode(text)) == text

block save_load:
  let dir = createTempDir("nimml-spm-", "")
  let path = dir / "model.spm"
  try:
    let m = trainUnigram(["alpha beta", "beta gamma", "alpha gamma alpha"], 48,
                         minCount = 1)
    m.save(path)
    let loaded = loadSentencePiece(path)
    doAssert loaded.algo == m.algo
    doAssert loaded.pieces == m.pieces
    doAssert loaded.encode("alpha beta") == m.encode("alpha beta")
    let bpe = trainBpe(["alpha beta", "beta gamma", "alpha alpha"], 60, minCount = 1)
    let bpath = dir / "bpe.spm"
    bpe.save(bpath)
    let b2 = loadSentencePiece(bpath)
    doAssert b2.algo == spBpe
    doAssert b2.encode("alpha beta") == bpe.encode("alpha beta")
  finally:
    if fileExists(path): removeFile(path)
    let bpath = dir / "bpe.spm"
    if fileExists(bpath): removeFile(bpath)
    removeDir(dir)

block unicode_cafe:
  let m = trainUnigram(["café crème", "crème brûlée", "café café"], 64, minCount = 1)
  let t = "café crème"
  doAssert m.decode(m.encode(t)) == t

echo "SentencePiece qualification: all tests passed"
