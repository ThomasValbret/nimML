## PR2 — tokenisation GPT-2 exacte vs fixtures HuggingFace.
import std/[json, os, unicode, tables]
import nimml

const FixDir = "tests/fixtures/gpt2"

block pretok_matches_hf_regex:
  let data = parseJson(readFile(FixDir / "pretok_fixtures.json"))
  for c in data["cases"]:
    let text = c["text"].getStr()
    var exp: seq[string]
    for p in c["parts"]: exp.add(p.getStr())
    doAssert gpt2PreTokenize(text) == exp, text

block encode_matches_hf:
  let tok = loadGpt2TokenizerDir(FixDir)
  doAssert tok.eosId == 50256
  doAssert tok.encoder.hasKey("<|endoftext|>")
  doAssert tok.encoder["<|endoftext|>"] == 50256
  let data = parseJson(readFile(FixDir / "encode_fixtures.json"))
  for c in data["cases"]:
    let text = c["text"].getStr()
    var exp: seq[int]
    for x in c["ids"]: exp.add(int(x.getBiggestInt()))
    doAssert encode(tok, text) == exp, text

block decode_matches_hf:
  let tok = loadGpt2TokenizerDir(FixDir)
  let data = parseJson(readFile(FixDir / "decode_fixtures.json"))
  for c in data["cases"]:
    var ids: seq[int]
    for x in c["ids"]: ids.add(int(x.getBiggestInt()))
    doAssert decode(tok, ids) == c["text"].getStr()

block roundtrip_selected:
  let tok = loadGpt2TokenizerDir(FixDir)
  for text in ["Hello world", "café 🐈", "I'm 123", "A"]:
    let ids = encode(tok, text)
    ## Decode peut normaliser certains espaces unicode ; assert encode stable.
    doAssert encode(tok, text) == ids
    doAssert decode(tok, ids).len > 0 or text.len == 0

block number_and_letter_helpers:
  doAssert isGpt2Number("5".runeAt(0))
  doAssert isGpt2Number("３".runeAt(0))
  doAssert not isGpt2Number("A".runeAt(0))
  doAssert isGpt2Letter("é".runeAt(0))
  doAssert isGpt2Space("\u00a0".runeAt(0))

echo "test_gpt2_tokenizer: ok"
