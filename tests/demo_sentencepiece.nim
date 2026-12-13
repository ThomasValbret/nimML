## Court exemple — SentencePiece Unigram + pré-tokenisation metaspace.
import std/strformat
import nimml

let pieces = preTokenizeMetaspacePieces("bonjour monde")
echo &"demo_sentencepiece: pretok={pieces}"

let corpus = ["bonjour monde", "bonjour café", "monde entier", "café monde"]
let sp = trainUnigram(corpus, vocabSize = 48, minCount = 1)
let ids = sp.encode("bonjour café")
echo &"demo_sentencepiece: ids={ids} decode={sp.decode(ids)} vocab={sp.pieces.len}"
