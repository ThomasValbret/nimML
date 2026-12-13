## Pre-tokenization helpers for SentencePiece-style pipelines (stdlib only).
## Metaspace (▁), whitespace split, light UTF-8 normalization.
import std/[strutils, unicode]
import ../nn/layers/sequence_common

const
  MetaSpace* = "▁"  ## U+2581 — SentencePiece word-boundary marker

proc collapseWhitespace*(text: string): string =
  ## Trim and collapse runs of Unicode whitespace to a single ASCII space.
  result = ""
  var prevSpace = true
  for r in text.runes:
    if isWhiteSpace(r):
      if not prevSpace:
        result.add(' ')
        prevSpace = true
    else:
      result.add($r)
      prevSpace = false
  result = strip(result)

proc normalizeBasic*(text: string, lower = false): string =
  ## Validate UTF-8, optionally lowercase, collapse whitespace.
  trCheck(validateUtf8(text) == -1, "invalid UTF-8")
  var s = text
  if lower: s = s.toLower()
  collapseWhitespace(s)

proc preTokenizeWhitespace*(text: string, maxBytes = 1_000_000): seq[string] =
  ## Split on Unicode whitespace; empty / all-space input → empty seq.
  trCheck(maxBytes >= 0 and text.len <= maxBytes and validateUtf8(text) == -1,
          "pre-tokenize input")
  for word in unicode.splitWhitespace(text):
    if word.len > 0: result.add(word)

proc preTokenizeMetaspace*(text: string, replacement = MetaSpace,
                           addPrefixSpace = true, maxBytes = 1_000_000): string =
  ## SentencePiece metaspace: ASCII spaces → `replacement`; optional leading marker.
  trCheck(maxBytes >= 0 and text.len <= maxBytes and validateUtf8(text) == -1 and
          replacement.len > 0, "metaspace config")
  var body = text.replace(" ", replacement)
  if addPrefixSpace and (body.len == 0 or not body.startsWith(replacement)):
    result = replacement & body
  else:
    result = body

proc preTokenizeMetaspacePieces*(text: string, replacement = MetaSpace,
                                 addPrefixSpace = true,
                                 maxBytes = 1_000_000): seq[string] =
  ## Metaspace then split so each piece starts with the marker when present.
  let s = preTokenizeMetaspace(text, replacement, addPrefixSpace, maxBytes)
  if s.len == 0: return
  var cur = ""
  for r in s.runes:
    let ch = $r
    if ch == replacement:
      if cur.len > 0: result.add(cur)
      cur = replacement
    else:
      cur.add(ch)
  if cur.len > 0: result.add(cur)

proc bytesFallback*(text: string, maxBytes = 1_000_000): seq[string] =
  ## One UTF-8 byte → one piece (coverage for rare bytes).
  trCheck(maxBytes >= 0 and text.len <= maxBytes, "bytes fallback budget")
  for c in text:
    result.add($c)
