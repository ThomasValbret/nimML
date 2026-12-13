## Objectifs de pré-entraînement sur `TokenIds` : MLM (style BERT) et
## corruption de spans (style T5). À côté de `maskedTokenLoss`.
import std/math
import ../../../core/[alloc, tensor, token_ids]
import ../../../data/rng
import ../../layers/sequence_common

type
  MlmBatch* = object
    input*: TokenIds       ## Séquence avec substitutions de masque.
    labels*: TokenIds      ## Id d'origine aux positions masquées, sinon ignoreId.
    lengths*: seq[int]     ## Longueurs utiles (padding à droite).
    maskCount*: int        ## Nombre de positions supervisées.

  SpanCorruptBatch* = object
    input*: TokenIds       ## Encodeur : spans remplacés par des sentinelles.
    labels*: TokenIds      ## Cible décodeur : sentinelle + tokens + … + eos.
    lengths*: seq[int]     ## Longueurs encodeur.
    labelLengths*: seq[int] ## Longueurs cibles (hors padding ignoreId).
    spanCount*: int        ## Spans corrompus (toutes séquences).

proc copyTokenIds(ids: TokenIds): TokenIds =
  TokenIds(shape: ids.shape, data: ids.data)

proc rowLengths(ids: TokenIds; padId: int): seq[int] =
  trCheck(ids.shape.len == 2, "objectifs : tenseur [B,T]")
  let bsz = ids.shape[0]
  let t = ids.shape[1]
  result = newSeq[int](bsz)
  for b in 0..<bsz:
    var n = t
    if padId >= 0:
      n = 0
      var seenPad = false
      for i in 0..<t:
        let id = int(ids.data[b * t + i])
        if id == padId:
          seenPad = true
          break
        else:
          if seenPad:
            raise newException(ValueError, "padding à droite uniquement")
          inc n
      if not seenPad: n = t
    result[b] = n

proc isSpecial(id, padId: int; special: openArray[int]): bool =
  if padId >= 0 and id == padId: return true
  for s in special:
    if id == s: return true
  false

proc maskLanguageModeling*(tokens: TokenIds; vocab, maskId: int; rng: Rng;
                           maskProb = 0.15; replaceMaskProb = 0.8;
                           replaceRandomProb = 0.1; padId = -1;
                           ignoreId = -100;
                           specialIds: openArray[int] = []): MlmBatch =
  ## MLM : sélection Bernoulli(`maskProb`), puis 80 % MASK / 10 % aléatoire / 10 % inchangé.
  trCheck(tokens.shape.len == 2 and tokens.numel > 0, "MLM forme")
  trCheck(vocab > 0 and vocab <= MaxTokenVocab, "vocab MLM")
  trCheck(maskId >= 0 and maskId < vocab, "maskId")
  trCheck(ignoreId < 0 or ignoreId >= vocab, "ignoreId")
  trCheck(padId < 0 or padId < vocab, "padId")
  trCheck(maskProb > 0.0 and maskProb < 1.0, "maskProb")
  trCheck(replaceMaskProb >= 0.0 and replaceRandomProb >= 0.0 and
          replaceMaskProb + replaceRandomProb <= 1.0 + 1e-12, "ratios MLM")
  trCheck(rng != nil, "rng MLM")
  let bsz = tokens.shape[0]
  let t = tokens.shape[1]
  result.input = copyTokenIds(tokens)
  result.labels = TokenIds(shape: tokens.shape, data: newSeq[TokenId](tokens.numel))
  result.lengths = rowLengths(tokens, padId)
  for i in 0..<result.labels.numel:
    result.labels.data[i] = TokenId(ignoreId)
  for b in 0..<bsz:
    let n = result.lengths[b]
    for i in 0..<n:
      let idx = b * t + i
      let id = int(tokens.data[idx])
      if isSpecial(id, padId, specialIds): continue
      if float64(nextF32(rng)) >= maskProb: continue
      result.labels.data[idx] = TokenId(id)
      inc result.maskCount
      let u = float64(nextF32(rng))
      if u < replaceMaskProb:
        result.input.data[idx] = TokenId(maskId)
      elif u < replaceMaskProb + replaceRandomProb:
        var r = int(nextBounded(rng, uint32(vocab)))
        ## Évite de retomber sur le même id si le vocab le permet.
        if vocab > 1 and r == id:
          r = (r + 1) mod vocab
        result.input.data[idx] = TokenId(r)
      ## sinon : 10 % garder le token (label toujours supervisé).
  trCheck(result.maskCount > 0, "MLM : aucun token masqué (tirage trop pauvre)")

proc geometricSpanLen(rng: Rng; meanLen: float64; maxLen: int): int =
  trCheck(meanLen >= 1.0 and maxLen >= 1, "longueur de span")
  let p = 1.0 / meanLen
  result = 1
  while result < maxLen and float64(nextF32(rng)) > p:
    inc result

proc spanCorruption*(tokens: TokenIds; vocab, sentinelStart, eosId: int;
                     rng: Rng; noiseDensity = 0.15; meanSpanLen = 3.0;
                     padId = -1; ignoreId = -100;
                     maxSentinels = 64): SpanCorruptBatch =
  ## Corruption de spans : chaque span contigu est remplacé par une sentinelle
  ## croissante ; les cibles sont `extra_id_i` + tokens du span, puis `eos`.
  trCheck(tokens.shape.len == 2 and tokens.numel > 0, "span forme")
  trCheck(vocab > 0 and vocab <= MaxTokenVocab, "vocab span")
  trCheck(sentinelStart >= 0 and sentinelStart < vocab, "sentinelStart")
  trCheck(eosId >= 0 and eosId < vocab, "eosId")
  trCheck(ignoreId < 0 or ignoreId >= vocab, "ignoreId")
  trCheck(padId < 0 or padId < vocab, "padId")
  trCheck(noiseDensity > 0.0 and noiseDensity < 1.0, "noiseDensity")
  trCheck(meanSpanLen >= 1.0, "meanSpanLen")
  trCheck(maxSentinels > 0, "maxSentinels")
  let sentinelBudget = min(maxSentinels, vocab - sentinelStart)
  trCheck(sentinelBudget > 0, "budget sentinelles")
  trCheck(rng != nil, "rng span")
  let bsz = tokens.shape[0]
  let t = tokens.shape[1]
  let srcLens = rowLengths(tokens, padId)
  var encRows = newSeq[seq[TokenId]](bsz)
  var labRows = newSeq[seq[TokenId]](bsz)
  result.lengths = newSeq[int](bsz)
  result.labelLengths = newSeq[int](bsz)
  for b in 0..<bsz:
    let n = srcLens[b]
    var enc: seq[TokenId]
    var lab: seq[TokenId]
    var i = 0
    var sent = 0
    while i < n:
      ## Décider si un span commence ici (densité ≈ noiseDensity).
      if float64(nextF32(rng)) >= noiseDensity:
        enc.add(tokens.data[b * t + i])
        inc i
        continue
      let spanLen = geometricSpanLen(rng, meanSpanLen, n - i)
      trCheck(sent < sentinelBudget, "trop de sentinelles")
      let sid = TokenId(sentinelStart + sent)
      enc.add(sid)
      lab.add(sid)
      for k in 0..<spanLen:
        lab.add(tokens.data[b * t + i + k])
      i += spanLen
      inc sent
      inc result.spanCount
    lab.add(TokenId(eosId))
    if enc.len == 0:
      ## Garde au moins un token (pad ou premier) pour éviter un encodeur vide.
      if padId >= 0: enc.add(TokenId(padId))
      else: enc.add(tokens.data[b * t])
    encRows[b] = enc
    labRows[b] = lab
    result.lengths[b] = enc.len
    result.labelLengths[b] = lab.len
  trCheck(result.spanCount > 0, "span : aucune corruption (tirage trop pauvre)")
  var maxEnc = 0
  var maxLab = 0
  for b in 0..<bsz:
    maxEnc = max(maxEnc, encRows[b].len)
    maxLab = max(maxLab, labRows[b].len)
  var encFlat = newSeq[TokenId](bsz * maxEnc)
  var labFlat = newSeq[TokenId](bsz * maxLab)
  let padTok = if padId >= 0: TokenId(padId) else: TokenId(0)
  let ignTok = TokenId(ignoreId)
  for b in 0..<bsz:
    for i in 0..<maxEnc:
      encFlat[b * maxEnc + i] =
        if i < encRows[b].len: encRows[b][i] else: padTok
    for i in 0..<maxLab:
      labFlat[b * maxLab + i] =
        if i < labRows[b].len: labRows[b][i] else: ignTok
  result.input = TokenIds(shape: @[bsz, maxEnc], data: encFlat)
  result.labels = TokenIds(shape: @[bsz, maxLab], data: labFlat)

proc mlmLabelsTensor*(batch: MlmBatch): Tensor =
  ## Pont vers `maskedTokenLoss` (labels en Scalar exacts).
  toTensor(batch.labels)

proc spanLabelsTensor*(batch: SpanCorruptBatch): Tensor =
  toTensor(batch.labels)
